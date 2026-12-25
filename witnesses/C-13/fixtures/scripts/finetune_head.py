"""Fine-tune a linear classification head on mean-pooled patch features.

Freezes the backbone and trains `nn.Linear(embed_dim, num_classes)` on
mean-pooled patch tokens (matching CLT pipeline pooling).

Usage:
    python -m scripts.finetune_head --dataset stl10 --model-type vit --output-path assets/heads/stl10/stl10_head.pt
    python -m scripts.finetune_head --dataset imagenet100 --model-type dino --output-path assets/heads/imagenet100/dino_head.pt
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from uc.backbones import DinoV1, SigLIP, ViT
from uc.data.datasets import get_dataset_config, load_dataset
from uc.paths import data_root


def extract_features(vision_model, dataloader, device='cuda'):
    """Extract mean-pooled patch features from frozen ViT backbone."""
    all_features = []
    all_labels = []

    num_prefix = vision_model.model.num_prefix_tokens
    vision_model.model.eval()
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Extracting features"):
            images = images.to(device)
            features = vision_model.forward_features(images)
            pooled = features[:, num_prefix:, :].mean(dim=1)
            all_features.append(pooled.cpu())
            all_labels.append(labels)

    return torch.cat(all_features), torch.cat(all_labels)


def train_head(features, labels, val_features, val_labels,
               in_features=768, num_classes=10,
               epochs=20, lr=1e-3, weight_decay=1e-4, device='cuda'):
    """Train a linear head on extracted features."""
    head = nn.Linear(in_features, num_classes).to(device)
    optimizer = optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    train_loader = DataLoader(
        TensorDataset(features, labels),
        batch_size=256, shuffle=True,
    )

    best_val_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        head.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for feat_batch, label_batch in train_loader:
            feat_batch = feat_batch.to(device)
            label_batch = label_batch.to(device)

            logits = head(feat_batch)
            loss = F.cross_entropy(logits, label_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * feat_batch.size(0)
            correct += (logits.argmax(dim=-1) == label_batch).sum().item()
            total += feat_batch.size(0)

        scheduler.step()
        train_acc = correct / total

        # Validate
        head.eval()
        with torch.no_grad():
            val_logits = head(val_features.to(device))
            val_preds = val_logits.argmax(dim=-1)
            val_acc = (val_preds == val_labels.to(device)).float().mean().item()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in head.state_dict().items()}

        print(f"  Epoch {epoch+1}/{epochs}: loss={total_loss/total:.4f}, "
              f"train={train_acc:.1%}, val={val_acc:.1%} "
              f"(best={best_val_acc:.1%}), lr={scheduler.get_last_lr()[0]:.2e}")

    head.load_state_dict(best_state)
    return head, best_val_acc


def main():
    parser = argparse.ArgumentParser(
        description='Fine-tune a linear classification head on mean-pooled patch features.'
    )
    parser.add_argument('--dataset', type=str, default='stl10',
                        help='Dataset name (default: stl10)')
    parser.add_argument('--dataset-path', type=str, default=str(data_root()))
    parser.add_argument('--output-path', type=str,
                        default='outputs/heads/stl10_head.pt')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size for feature extraction (default: 64)')
    parser.add_argument('--model-name', type=str, default='vit_base_patch16_224',
                        help='Timm model name (default: vit_base_patch16_224)')
    parser.add_argument('--model-type', type=str, default='vit',
                        choices=['vit', 'siglip', 'dino'])
    args = parser.parse_args()

    ds_config = get_dataset_config(args.dataset)
    class_names = ds_config['class_names']
    num_classes = ds_config['num_classes']

    device = args.device

    if args.model_type == 'dino':
        print("Loading DinoV1...")
        vision_model = DinoV1().to(device)
    elif args.model_type == 'siglip':
        print("Loading SigLIP...")
        vision_model = SigLIP().to(device)
    else:
        print(f"Loading ViT ({args.model_name})...")
        vision_model = ViT(model_name=args.model_name).to(device)

    print(f"Loading {args.dataset}...")
    train_dataset = load_dataset(args.dataset, root=args.dataset_path,
                                 split='train', download=True,
                                 transform=vision_model.preprocess)
    test_dataset = load_dataset(args.dataset, root=args.dataset_path,
                                split='test', download=True,
                                transform=vision_model.preprocess)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=4)

    print("Extracting training features...")
    train_features, train_labels = extract_features(vision_model, train_loader, device)
    print(f"  Train: {train_features.shape}")

    print("Extracting test features...")
    test_features, test_labels = extract_features(vision_model, test_loader, device)
    print(f"  Test: {test_features.shape}")

    in_features = vision_model.model.embed_dim
    print(f"\nTraining head ({args.epochs} epochs, lr={args.lr}, in_features={in_features})...")
    head, best_acc = train_head(
        train_features, train_labels,
        test_features, test_labels,
        in_features=in_features,
        num_classes=num_classes,
        epochs=args.epochs, lr=args.lr,
        weight_decay=args.weight_decay, device=device,
    )

    # Final per-class breakdown
    head.eval()
    with torch.no_grad():
        test_logits = head(test_features.to(device))
        test_preds = test_logits.argmax(dim=-1).cpu()

    print(f"\nFinal test accuracy: {best_acc:.1%}")
    print(f"\nPer-class accuracy:")
    for cls in range(num_classes):
        mask = test_labels == cls
        cls_correct = (test_preds[mask] == cls).sum().item()
        cls_total = mask.sum().item()
        print(f"  {cls} ({class_names[cls]:<10}): "
              f"{cls_correct/cls_total:.1%} ({cls_correct}/{cls_total})")

    # Save
    out_dir = os.path.dirname(args.output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    save_dict = {
        'weight': head.weight.data.cpu(),
        'bias': head.bias.data.cpu(),
        'num_classes': num_classes,
        'dataset': args.dataset,
        'class_names': class_names,
        'test_accuracy': best_acc,
        'in_features': in_features,
        'pooling': 'mean_patches',
    }
    torch.save(save_dict, args.output_path)
    print(f"\nSaved fine-tuned head to {args.output_path}")


if __name__ == "__main__":
    main()
