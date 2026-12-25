"""
Train the dense Hamiltonian RNN (Fig 1, Table 1) with HEL or a baseline.
"""

import os
import time
import argparse
import numpy as np
from tqdm import tqdm

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

from common.experiment import setup_experiment
from common.schedule import create_warmup_cosine_schedule
from hel.models.hopfield import RNN
from hel.train_utils import (
    _calculate_copy_accuracy,
    calc_output,
    classification_loss,
    regression_loss,
    make_step,
    save_model
)

print(f"JAX backend: {jax.default_backend()}")
print(f"JAX devices: {jax.devices()}")


def evaluate_dataset(model, dataloader, dataset_name):
    """Evaluate model on a dataset and return (metric, average loss).

    Heidelberg Digits: accuracy and cross-entropy.
    Copy-Paste: fraction of correctly recalled bits and mean squared error.
    """
    from optax.losses import softmax_cross_entropy_with_integer_labels as softmax_cross_entropy_with_int

    inference_model = eqx.tree_inference(model, value=True)
    if dataset_name == "hd-mel":
        # For classification: compute accuracy and loss incrementally
        total_correct = 0
        total_samples = 0
        total_loss = 0.0

        for input, target in dataloader:
            input_jax, target_jax = jnp.array(input), jnp.array(target)
            output = calc_output(inference_model, input_jax)

            # Compute accuracy for this batch
            batch_correct = jnp.sum(jnp.argmax(output, axis=1) == target_jax)
            total_correct += batch_correct
            total_samples += target_jax.shape[0]

            # Compute loss for this batch
            batch_loss = jnp.mean(softmax_cross_entropy_with_int(output, target_jax))
            total_loss += batch_loss * target_jax.shape[0]  # Weight by batch size

        metric = total_correct / total_samples
        avg_loss = total_loss / total_samples

    elif dataset_name == "copy":
        # For copy task: need to accumulate to compute overall accuracy and loss
        # But store as numpy arrays to keep them on CPU
        predictions = []
        labels = []
        inputs = []
        total_loss = 0.0
        total_samples = 0

        for input, target, _mask in dataloader:
            input_jax, target_jax = jnp.array(input), jnp.array(target)
            output = calc_output(inference_model, input_jax)

            # Compute loss for this batch (MSE for copy task)
            batch_loss = jnp.mean((output - target_jax) ** 2)
            total_loss += batch_loss * target_jax.shape[0]
            total_samples += target_jax.shape[0]

            # Convert to numpy immediately to free GPU memory
            predictions.append(np.array(output))
            labels.append(np.array(target_jax))
            inputs.append(np.array(input_jax))

        # Concatenate on CPU, then move to GPU for final calculation
        prediction = jnp.array(np.vstack(predictions))
        label = jnp.array(np.concatenate(labels))
        input_batch = jnp.array(np.vstack(inputs))

        metric = _calculate_copy_accuracy(input_batch, prediction, label)
        avg_loss = total_loss / total_samples
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return metric, avg_loss


def run_one_experiment(id, config_path, dataset_name, overrides=None, save=False):

    cfg, data_cfg, train_dl, val_dl, test_dl, key, results_dir, log_freq = setup_experiment(config_path, id, dataset_name, overrides)  
    modelkey, batchkey, key = jr.split(key, 3)

    # Set JAX precision based on config
    if cfg.model.precision == "float64":
        jax.config.update("jax_enable_x64", True)
    else:
        jax.config.update("jax_enable_x64", False)
    
    if cfg.model.discretization != "leapfrog":
        raise ValueError(f"Only leapfrog discretization is supported, got {cfg.model.discretization}")
    model = RNN(
        N_input=data_cfg.input_dim,
        hidden_size=cfg.model.hidden_dim,
        output_dim=data_cfg.output_dim,
        classification=data_cfg.classification,
        output_step=cfg.model.output_step,
        precision=cfg.model.precision,
        beta_value=cfg.model.beta_value,
        dt=cfg.model.dt,
        w_init_type=cfg.model.w_init_type,
        w_init_max=cfg.model.w_init_max,
        w_init_min=cfg.model.w_init_min,
        training_algo=cfg.training.algorithm,
        truncated_len=cfg.training.truncated_steps,
        epsilon=cfg.training.epsilon,
        key=modelkey
    )
    filter_spec = jax.tree_util.tree_map(lambda _: True, model)
    
    # Calculate total training steps for scheduler
    steps_per_epoch = len(train_dl)
    total_steps = steps_per_epoch * cfg.training.num_epochs
    
    # Optimizer setup with warmup + cosine scheduler
    scheduler = create_warmup_cosine_schedule(
        max_lr=cfg.training.lr,
        total_steps=total_steps,
        warmup_fraction=cfg.training.warmup_fraction,
        min_lr=cfg.training.lr * cfg.training.min_lr_coeff
    )
    opt = optax.adam(learning_rate=scheduler, b2=0.99)
    opt_state = opt.init(eqx.filter(model, eqx.is_array))

    total_params = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)) if hasattr(x, 'size'))
    print(f"Total parameters: {total_params:,}")

    # Loss function
    train_loss = 0.0
    train_losses = []  # Store epoch training losses
    step_count = 0  # Track steps for proper loss averaging
    if data_cfg.classification:
        loss_fn = classification_loss
    elif data_cfg.regression:
        loss_fn = regression_loss
    else:
        raise ValueError("Task must be either classification or regression.")


    for epoch in tqdm(range(cfg.training.num_epochs), desc=f"Epochs (0/{cfg.training.num_epochs})"):
        
        if save:
            if epoch == 0 or epoch == int(cfg.training.num_epochs/2) or epoch == cfg.training.num_epochs - 1:
                # Save model at start, middle, and end of training
                save_model_dir = os.path.join(results_dir, f"model_epoch_{epoch}.pt")
                save_model(model, save_model_dir)

        #training loop
        nan_encountered = False
        for step, data in enumerate(tqdm(train_dl, desc=f"Epoch {epoch+1}/{cfg.training.num_epochs}", leave=False)):
            if len(data) == 3: # copy-task with mask
                input, target, mask = data
                mask_jax = jnp.array(mask)
            else:
                input, target = data
                mask_jax = None
            input_jax = jnp.array(input)
            target_jax = jnp.array(target)
            model, opt_state, value =  make_step(
                model, 
                filter_spec, 
                input_jax, 
                target_jax, 
                loss_fn,
                opt, 
                opt_state,
                mask_jax,
            )
            train_loss += value
            step_count += 1
            
            if jnp.isnan(value).item():
                print(f"NaN encountered at epoch {epoch}, step {step}. Stopping training.")
                nan_encountered = True
                break
        
        if nan_encountered:
            break
        
        # Store epoch loss and reset for next epoch
        avg_train_loss = train_loss / step_count if step_count > 0 else 0.0
        train_losses.append(float(avg_train_loss))

        if epoch % log_freq == 0:
            val_metric, val_loss = evaluate_dataset(model, val_dl, dataset_name)
            print(f'Epoch {epoch}: train_loss={avg_train_loss}, val_metric={val_metric}')

        train_loss = 0.0
        step_count = 0

    train_metric, train_loss = evaluate_dataset(model, train_dl, dataset_name)
    val_metric, val_loss = evaluate_dataset(model, val_dl, dataset_name)
    test_metric, test_loss = evaluate_dataset(model, test_dl, dataset_name)
    print(f"Test metric: {test_metric}")
    
    if save:
        test_path = os.path.join(results_dir, "test_metrics.npy")
        np.save(test_path, np.array([test_metric]))
        losses_path = os.path.join(results_dir, "training_losses.npy")
        np.save(losses_path, np.array(train_losses))
        print(f"Training losses saved to: {losses_path}")

    # Print final beta value
    print(f"Final beta value: {model.rnn.beta}")
    
    
def parse_arguments():
    """Parse command line arguments for dataset, learning algorithm and discretization function."""
    parser = argparse.ArgumentParser(description='Train the dense Hamiltonian RNN (Fig 1, Table 1)')
    
    parser.add_argument(
        '--dataset',
        type=str,
        choices=['hd-mel', 'copy'],
        default='copy',
        help='Dataset to use for the experiment'
    )

    parser.add_argument(
        '--algorithm', '-a',
        type=str,
        choices=['hel', 'bptt', 'truncated-bptt', 'eprop'],
        default='bptt',
        help='Learning algorithm to use (default: bptt)'
    )
    
    parser.add_argument(
        '--learning-rate', '--lr',
        type=float,
        help='Override learning rate from config'
    )
    
    parser.add_argument(
        '--dt',
        type=float,
        help='Override dt (time step) from config'
    )
    
    parser.add_argument(
        '--epsilon',
        type=float,
        help='Override epsilon from config'
    )

    parser.add_argument(
        '--log_freq',
        type=int,
        default=1,
        help='Logging frequency (every N epochs, default: 10)'
    )
    
    
    parser.add_argument(
        '--hidden-size', '--hidden-dim',
        type=int,
        help='Override hidden size/dimension of the network from config'
    )
    
    parser.add_argument(
        '--epochs', '--num_epochs',
        type=int,
        help='Override number of training epochs from config'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        help='Override random seed from config'
    )
    
    parser.add_argument(
        '--precision',
        type=str,
        choices=['float32', 'float64'],
        help='Set numerical precision (float32 or float64)'
    )

    args = parser.parse_args()
    dataset = args.dataset
    algorithm = args.algorithm

    config_path =  f"configs/fig1/{algorithm}-RNN-{dataset}.yaml"
    print(f"Using config path: {config_path}")
    
    # Collect overrides
    overrides = {}
    if args.learning_rate is not None:
        overrides['lr'] = args.learning_rate
    if args.dt is not None:
        overrides['dt'] = args.dt
    if args.log_freq is not None:
        overrides['log_freq'] = args.log_freq
    if args.hidden_size is not None:
        overrides['hidden_dim'] = args.hidden_size
    if args.epochs is not None:
        overrides['num_epochs'] = args.epochs
    if args.seed is not None:
        overrides['seed'] = args.seed
    if args.precision is not None:
        overrides['precision'] = args.precision
    if args.epsilon is not None:
        overrides['epsilon'] = args.epsilon

    return config_path, overrides, args.log_freq, dataset


if __name__ == "__main__":
    config_path, overrides, _, dataset_name = parse_arguments()
    experiment_id = str(time.time_ns())  # Unique ID based on nanosecond timestamp

    run_one_experiment(
        id=experiment_id,
        dataset_name=dataset_name,
        config_path=config_path,
        overrides=overrides,
        save=True  # Set to True to save models and losses
    )
