# Evidence Packet: C-13 — Cross-Model Circuit Discovery

## Artifact Metadata
- **Case ID:** `C-13`
- **Venue:** NeurIPS 2026
- **Source ID:** `arXiv:2612.06811` (Audited arXiv Version: `2612.06811v1`; Latest as of 2026-12-18: `2612.06811v1`)
- **Paper URL:** `https://arxiv.org/abs/2612.06811v1`
- **PDF URL:** `https://arxiv.org/pdf/2612.06811v1.pdf`
- **Audited PDF SHA-256:** `48334159cc20966c76572eef7b4d9f9e6772a2601fc8f36029614a2960071388` (`32` pages, `31341405` bytes)
- **GitHub Repository:** `yorkucvil/universalcircuits`
- **Pinned Commit SHA:** `2fc37a6b1292c47df4ead80a0febdb5c667160de`
- **Pinned Snapshot URL:** `https://github.com/yorkucvil/universalcircuits/tree/2fc37a6b1292c47df4ead80a0febdb5c667160de`
- **Operational Pre-Status:** Post-cutoff stratum (`stratum = post_cutoff_2026`, outside the earlier `RECLAIM` NeurIPS 2025 pool).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Moderate Forward Drift` *(reconciled via unanimous consensus override from pre-consensus Major)*
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Retrain/Data`
- **Structural Modes:** `Mode C (Evaluation Leakage / Broken Control)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `48334159cc20966c76572eef7b4d9f9e6772a2601fc8f36029614a2960071388` (`2612.06811v1`, `32` pages)

- **O1 (Edge-Count-Preserving Random Rewiring Null Control in Table 1):**
  - **Location:** Section 4.1 (*Shared wiring*), Table 1, PDF **p. 8**.
  - **Verbatim Quote (p. 8):**
    > "To test whether sharing those features alone explains the overlap, we randomly rewire one model’s edges among the same features while preserving per-layer edge counts. Edge and path Jaccard exceed these controls for all three pairs on both datasets, so agreement extends beyond isolated edges to complete routes."

- **O2 (Held-Out Test Split Evaluation Only; No Test-Set Checkpoint Selection):**
  - **Location:** Section 4, PDF **p. 7**; Appendix Table 7, PDF **p. 27**.
  - **Verbatim Quote (p. 7):**
    > "All circuits are evaluated on the held-out test split, 5000 images for ImageNet-100 and 8000 for STL10."
  - **Verbatim Quote (p. 27, Table 7 caption):**
    > "Circuits are built on the training split and evaluated on the full test split, with frozen classification heads."

## 2. Pinned Code Coordinates

- **F1 (`shared_node_rewire` and `_image_path_stats` Sample Edges With Replacement Into a Deduplicating `set()`, Breaking Edge-Count Preservation and Deflating the Null Control Below `1.0`):**
  - **Pinned Permalink:** [`experiments/edge_and_path_agreement.py#L57-L71`](https://github.com/yorkucvil/universalcircuits/blob/2fc37a6b1292c47df4ead80a0febdb5c667160de/experiments/edge_and_path_agreement.py#L57-L71) and [`experiments/edge_and_path_agreement.py#L449-L462`](https://github.com/yorkucvil/universalcircuits/blob/2fc37a6b1292c47df4ead80a0febdb5c667160de/experiments/edge_and_path_agreement.py#L449-L462)
  - **Symbol & Line Range:** In `experiments/edge_and_path_agreement.py`, both `shared_node_rewire` (lines 57–71, used for `Table 1` `"rewired controls"`) and the per-image null path generator in `_image_path_stats` (lines 449–462) draw `rng.choice(sources, count)` and `rng.choice(targets, count)` with replacement (default `replace=True`) and insert tuples into `rewired = set()` / `reb = set()`. Duplicate tuples silently collapse, so a rewired null does not preserve per-layer edge counts (`#L74-L87` `degree_rewire` uses permutation without replacement for a separate degree-preserving check). Under the boundary case where both graphs contain the full layer-pair bipartite edge set (`K_{m,n}`), the null Jaccard should equal `1.000`, yet sampling with replacement collapses it well below `1.0`.
```python
# experiments/edge_and_path_agreement.py:57-71
def shared_node_rewire(edges, srcs_by_layer, tgts_by_layer, rng):
    """Randomly rewire edges among shared nodes, preserving per-(src_layer, tgt_layer) counts."""
    strata = defaultdict(int)
    for edge in edges:
        strata[(edge[0], edge[2])] += 1
    rewired = set()
    for (src_layer, tgt_layer), count in strata.items():
        sources, targets = srcs_by_layer.get(src_layer), tgts_by_layer.get(tgt_layer)
        if not sources or not targets:
            continue
        rewired.update(
            (src_layer, int(src_feat), tgt_layer, int(tgt_feat))
            for src_feat, tgt_feat in zip(rng.choice(sources, count), rng.choice(targets, count))
        )
    return rewired
```
```python
# experiments/edge_and_path_agreement.py:449-458
        for _ in range(n_null):
            reb = set()
            for (sl, tl), n in strata.items():
                src, tgt = by_layer.get(sl), by_layer.get(tl)
                if not src or not tgt:
                    continue
                reb.update(
                    (sl, int(a), tl, int(b))
                    for a, b in zip(rng.choice(src, n), rng.choice(tgt, n))
                )
```

- **F2 (Head Fine-Tuning Selects Best Checkpoint Using `test_features` / `test_labels` as Validation Split):**
  - **Pinned Permalink:** [`scripts/finetune_head.py#L6-L8`](https://github.com/yorkucvil/universalcircuits/blob/2fc37a6b1292c47df4ead80a0febdb5c667160de/scripts/finetune_head.py#L6-L8), [`scripts/finetune_head.py#L84-L100`](https://github.com/yorkucvil/universalcircuits/blob/2fc37a6b1292c47df4ead80a0febdb5c667160de/scripts/finetune_head.py#L84-L100), and [`scripts/finetune_head.py#L141-L178`](https://github.com/yorkucvil/universalcircuits/blob/2fc37a6b1292c47df4ead80a0febdb5c667160de/scripts/finetune_head.py#L141-L178)
  - **Symbol & Line Range:** Documented CLI usage (`lines 6-8`: `python -m scripts.finetune_head --dataset stl10 --model-type vit --output-path assets/heads/stl10/stl10_head.pt`) invokes `main()`, which loads `split='train'` and `split='test'` (`lines 141-146`), extracts `test_features, test_labels` (`line 158`), passes them directly into `train_head(..., val_features, val_labels)` (`lines 163-165`), selects `best_state` maximizing `val_acc > best_val_acc` (`lines 91-93`), reloads `head.load_state_dict(best_state)` (`line 99`), and prints `Final test accuracy: {best_acc:.1%}` (`line 178`).
```python
# scripts/finetune_head.py:6-8 (documented CLI usage)
    python -m scripts.finetune_head --dataset stl10 --model-type vit --output-path assets/heads/stl10/stl10_head.pt
    python -m scripts.finetune_head --dataset imagenet100 --model-type dino --output-path assets/heads/imagenet100/dino_head.pt

# scripts/finetune_head.py:91-93, 99
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
...
    head.load_state_dict(best_state)

# scripts/finetune_head.py:141-146, 158, 163-165, 178
    train_dataset = load_dataset(args.dataset, root=args.dataset_path,
                                 split='train', download=True,
                                 transform=vision_model.preprocess)
    test_dataset = load_dataset(args.dataset, root=args.dataset_path,
                                split='test', download=True,
                                transform=vision_model.preprocess)
...
    test_features, test_labels = extract_features(vision_model, test_loader, device)
...
    head, best_acc = train_head(
        train_features, train_labels,
        test_features, test_labels,
...
    print(f"\nFinal test accuracy: {best_acc:.1%}")
```

## 3. Active Execution-Path Trace
1. `scripts/run_evals.py` (`--suite all` or Table 1 evaluation) dispatches `experiments/edge_and_path_agreement.py` (`compute_edge_agreement_all`, `analyse_shared_node_edges`, and `_image_path_stats`), which directly execute `shared_node_rewire` (`F1`) for the Table 1 `"rewired controls"`.
2. `scripts/finetune_head.py` (docstring CLI lines 6–8: `python -m scripts.finetune_head --dataset stl10 --model-type vit --output-path assets/heads/stl10/stl10_head.pt`) is the documented head-training CLI script producing frozen heads in `assets/heads/`: `main()` loads `split='train'` and `split='test'` (lines 141–146), extracts `test_features, test_labels` (line 158), passes `test_features, test_labels` as `val_features, val_labels` into `train_head` (lines 163–165), saves `best_state` on `val_acc > best_val_acc` (lines 91–93), restores `best_state` (line 99), and reports `Final test accuracy: {best_acc:.1%}` (line 178) (`F2`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Sampling without replacement (drawing uniform random subsets of size `count` from all valid `(src, tgt)` pairs per stratum) is required to preserve per-layer edge counts (`strata[(src_layer, tgt_layer)]`). `shared_node_rewire` explicitly states `"preserving per-(src_layer, tgt_layer) counts"` in its docstring, and Table 1 explicitly states `"Rewiring preserves shared nodes and per-layer edge counts"`, yet with-replacement sampling into a `set()` silently drops duplicate edges—violating both the docstring and Table 1's statistical guarantee.
2. **Appendix / Footnote / Config Disclosure:** No appendix note discloses with-replacement deduplication loss or test-split head epoch selection (`scripts/finetune_head.py`). *(Note: Section 4.2's `"mean 90%"` accurately describes the 5 non-outlier pairs `[78%, 99%]`, with the SigLIP `31%` outlier stated immediately in the next sentence, and is not counted as a discrepancy.)*
3. **Wrapper / Helper-Only Misuse:** Both `shared_node_rewire` and `scripts/finetune_head.py` are called unconditionally from the top-level CLI scripts (`scripts/run_evals.py` and `finetune_head.main`).

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `experiments/edge_and_path_agreement.py#L62-L70` and `#L450-L458` construct null edge sets via `rng.choice(..., count)` with replacement into `set()`, failing to preserve per-layer edge counts (sparse-regime impact is small: `1.04x` edge / `1.02x` raw path baseline shift at `rho = 0.2`).
  - `scripts/finetune_head.py#L163-L165` selects best training epoch on `test_features, test_labels` for an upstream frozen linear probe on 2-split benchmarks (CLT training and circuit discovery run afterward on `train`; reconciled conservatively to `Moderate Forward Drift`).
- **(b) Measured Invariant / Sensitivity Witness:**
  - Evaluated on a saturated complete bipartite shared-feature DAG (where both models retain all valid edges, so exact count-preserving null Jaccard must equal **`1.000`**), the locked witness (`witness_output.json`) yields mean **`0.650`** saturated edge null Jaccard and **`0.4206`** path null Jaccard; the 10-seed counterfactual density sweep (`counterfactuals/C-13/results.json`, `12` features/layer, `3` layers, `10` seeds) yields **`0.634`** edge and **`0.401`** path at saturation (`rho = 1.0`), and **`0.108` vs `0.112`** (`1.04x`) edge / **`0.026` vs `0.027`** (`1.02x`) path at `rho = 0.2` (observed-to-null ratio inflation `1.04x` edge / `1.01x` path).
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Retrain/Data`.** The repository ships `0` extracted class/per-image circuit `.pt` files (`assets/` contains only linear heads and CLT normalization stats), and full Table-1 replay requires extracting CLT models and per-image attribution circuits across ViT, DinoV1, and SigLIP on ImageNet-100 and STL10. Note: a **zero-GPU CPU counterfactual** on the synthetic density sweep (verifying `0.634 -> 1.000` edge Jaccard and `0.401 -> 1.000` path Jaccard at `rho = 1.0` under a spec-faithful without-replacement patch) is directly executable offline without circuits or checkpoints.
