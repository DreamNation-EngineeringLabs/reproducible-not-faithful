# Evidence Packet: C-17 — A Simple Linear Patch Revives Layer-Pruned Large Language Models

## Artifact Metadata
- **Case ID:** `C-17`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2505.24680` (Audited arXiv Version: `2505.24680v2`; Latest as of 2026-12-21: `2505.24680v2`)
- **Paper URL:** `https://arxiv.org/abs/2505.24680v2`
- **PDF URL:** `https://arxiv.org/pdf/2505.24680v2.pdf`
- **Audited PDF SHA-256:** `8fc6867601ade74905bf497067837febdea1f3d43573940f43f8c7ac5ff846a6` (`26` pages, `1937073` bytes)
- **GitHub Repository:** `chenxinrui-tsinghua/LinearPatch`
- **Pinned Commit SHA:** `d1274e8782676d13f1f006cae4405db5d0f96721`
- **Pinned Snapshot URL:** `https://github.com/chenxinrui-tsinghua/LinearPatch/tree/d1274e8782676d13f1f006cae4405db5d0f96721`
- **Operational Pre-Status:** RECLAIM public benchmark pool member (`3/4` autonomous RECLAIM runs graded `reproduced`, best verdict `reproduced`, `retrain` tier, `8.1437` actual H100-h [`3.7696` reproduced], `10.1406` wall-clock h, `27,086,235` tokens).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Major Forward Violation` (Criterion M1)
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Script Crash`
- **Structural Modes:** `Mode B (Broken Active Mechanism/Control)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `8fc6867601ade74905bf497067837febdea1f3d43573940f43f8c7ac5ff846a6` (`2505.24680v2`, `26` pages)

- **O1 (Cosine-Similarity Pruning Layer Selection, Eq. (2)):**
  - **Location:** Section 3.1 (*Preliminaries on LLM Layer Pruning*), Eq. (2), PDF **p. 3**.
  - **Verbatim Quote (p. 3):**
    > "$\ell^* = \arg\max_{\ell}\; \mathbb{E}_{(\mathbf{X}_i^{(\ell)}, \mathbf{X}_i^{(\ell+n)}) \in \mathcal{D}} \frac{\mathbf{X}_i^{(\ell)} \cdot \mathbf{X}_i^{(\ell+n)}}{\|\mathbf{X}_i^{(\ell)}\|\|\mathbf{X}_i^{(\ell+n)}\|}$, (2) where $\mathcal{D}$ denotes the calibration set used to compute layer activations, and $\mathbf{X}^{(\ell)} \in \mathbb{R}^{B \times L \times C}$ is the input of the $\ell$-th layer, with batch size $B$, sequence length $L$, and hidden dimension $C$."

- **O2 (Channel-Wise Scaling Factor, Eq. (4)):**
  - **Location:** Section 3.2 (*Channel Magnitude Alignment*), Eq. (4), PDF **p. 3**.
  - **Verbatim Quote (p. 3):**
    > "$d_k(\ell^*, \ell^* + n) = \|\mathbf{X}_{:,k}^{(\ell^* + n)}\|_1 / \|\mathbf{X}_{:,k}^{(\ell^*)}\|_1$. (4)"

- **O3 (Orthogonal Symmetric LinearPatch Operator, Eq. (9)):**
  - **Location:** Section 3.4 (*LINEARPATCH: the Ultimate Recipe*), Eq. (9), PDF **p. 5**.
  - **Verbatim Quote (p. 5):**
    > "$\mathbf{X}_{\text{new}}^{(\ell^*)} = \mathbf{X}^{(\ell^*)}\mathbf{H}\mathbf{D}\mathbf{H}^\top = \mathbf{X}^{(\ell^*)}\mathbf{P}$, (9)"

- **O4 (Offline Distillation Top-K Cache $K = 100$):**
  - **Location:** Section 3.4 (*Memory-Efficient Offline Knowledge Distillation*), PDF **p. 5**.
  - **Verbatim Quote (p. 5):**
    > "We set $K = 100$ in practice, which reduces memory usage by $320\times$ compared to storing the full 32K vocabulary."

## 2. Pinned Code Coordinates

- **F1 (Axis-Misaligned Cosine Similarity in Layer Selection — Criterion M1):**
  - **Pinned Permalink:** [`layer_select.py#L69-L95`](https://github.com/chenxinrui-tsinghua/LinearPatch/blob/d1274e8782676d13f1f006cae4405db5d0f96721/layer_select.py#L69-L95)
  - **Symbol & Line Range:** `get_pruned_layer_with_cosine` (`layer_select.py:81`) calls `torch.cosine_similarity(act[i], act[i+num_to_prune]).mean()` on 3D activations `[B, L, C]` **without** specifying `dim=-1`. PyTorch's default argument is **`dim=1` (sequence/token axis `L`)**, computing the cosine similarity of each channel's trajectory across tokens rather than the cosine similarity between token vectors along the hidden dimension `C`.
```python
# layer_select.py:80-81
        for i in range(1, max_start):
            cosine_sim[i] += torch.cosine_similarity(act[i], act[i+num_to_prune]).mean()
```

- **F2 (Out-of-the-Box `UnboundLocalError` Across Shipped Launch Scripts — Dimension 3 `Script Crash`):**
  - **Pinned Permalink:** [`main_distill.py#L132-L218`](https://github.com/chenxinrui-tsinghua/LinearPatch/blob/d1274e8782676d13f1f006cae4405db5d0f96721/main_distill.py#L132-L218), [`scripts/run_llama2-7b.sh#L1-L10`](https://github.com/chenxinrui-tsinghua/LinearPatch/blob/d1274e8782676d13f1f006cae4405db5d0f96721/scripts/run_llama2-7b.sh#L1-L10)
  - **Symbol & Line Range:** `scripts/run_llama2-7b.sh:4`, `scripts/run_llama2-13b.sh:4`, and `scripts/run_llama3-8b.sh:6` all pass `--net Llama-2`, yet `main_distill.py:132` guards model loading, calibration, pruning, LinearPatch insertion, and distillation (`lines 133-215`) inside `if args.net is None:`. When `--net Llama-2` is passed, `pmodel` is never defined, causing `main_distill.py:218` (`pmodel = pmodel.cpu().half()`) to crash with `UnboundLocalError`. Additionally, `main_distill.py:240` hardcodes `"/path-to/datasets/mmlu_no_train/data/"` and `layer_select.py:38` divides `scale_params/num` at `num=0` (yielding `+inf` on step 0).
```python
# main_distill.py:132-135, 218
    if args.net is None:
        args.net = args.model.split('/')[-1]
        ...
    torch.cuda.empty_cache()
    pmodel = pmodel.cpu().half()
```

- **F3 (Positive Conformance of Eq. (9) + Secondary Scaling-Ratio Note):**
  - **Pinned Permalink:** [`block_scaling.py#L6-L25`](https://github.com/chenxinrui-tsinghua/LinearPatch/blob/d1274e8782676d13f1f006cae4405db5d0f96721/block_scaling.py#L6-L25), [`layer_select.py#L33-L35`](https://github.com/chenxinrui-tsinghua/LinearPatch/blob/d1274e8782676d13f1f006cae4405db5d0f96721/layer_select.py#L33-L35)
  - **Symbol & Line Range:** `generate_symmetric_matrix` (`block_scaling.py:6-10`) constructs exact orthogonal symmetric `orth @ diag(diag) @ orth.T` matching Eq. (9). Separately, `get_scale_params` (`layer_select.py:33-35`) averages per-sample mean-magnitude ratios rather than computing Eq. (4)'s global L1 norm ratio across the entire calibration corpus.

- **F4 (Offline Distillation Top-K Cache Hardcodes `K = 50` vs. Stated `K = 100`):**
  - **Pinned Permalink:** [`datautils_block.py#L270-L276`](https://github.com/chenxinrui-tsinghua/LinearPatch/blob/d1274e8782676d13f1f006cae4405db5d0f96721/datautils_block.py#L270-L276)
  - **Symbol & Line Range:** `get_offline_dataset` (`datautils_block.py:273`) calls `torch.topk(t_outputs, 50, dim=-1)`, storing only the top `50` vocabulary logits/indices despite Section 3.4 stating `K = 100` and line `274`'s own inline comment `# [1, 2048, 100]`.
```python
# datautils_block.py:272-275
            t_outputs = model(batch[0].to(dev))[0]
            topk_logits, topk_indices = torch.topk(t_outputs, 50, dim=-1)
            t_probs = torch.softmax(topk_logits, dim=-1)  # [1, 2048, 100]
            data = (batch[0].cpu(), t_probs.half().cpu(), topk_indices[0].cpu())
```

## 3. Active Execution-Path Trace
1. Shipped launcher `scripts/run_llama2-7b.sh:1-18` (and `run_llama2-13b.sh`, `run_llama3-8b.sh`) executes `python main_distill.py ... --net Llama-2 --insert_type "rotate" --distill_type 'train_free'`.
2. Because `--net Llama-2` is non-null, `main_distill.py:132` skips lines `133-215` and crashes at `main_distill.py:218` with `UnboundLocalError` (`F2`).
3. If `--net` is omitted so `main_distill.py:168` executes, `select_layer` (`layer_select.py:104`) calls `get_pruned_layer_with_cosine`, executing `torch.cosine_similarity(act[i], act[i+num_to_prune]).mean()` (`layer_select.py:81`) along PyTorch's default `dim=1` (sequence axis `L`) instead of hidden dimension `C` (`dim=-1`) (`F1`). For offline distillation (`distill_type != 'train_free'`), `main_distill.py:176-178` calls `get_offline_dataset` (`datautils_block.py:273`), caching `K = 50` logits instead of stated `K = 100` (`F4`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** For 3D tensors `[B, L, C]`, `torch.cosine_similarity(a, b)` defaults to `dim=1`, which is strictly non-equivalent to `dim=-1` (`dim=2`) and produces arbitrary inverted layer rankings whenever channel-wise and sequence-axis correlations disagree. Hardcoding `K = 50` in `datautils_block.py:273` contradicts both Section 3.4 (`K = 100`) and the line's own inline comment `# [1, 2048, 100]`.
2. **Appendix / Footnote / Config Disclosure:** Section 3.1 Eq. (2) (p. 3) defines token activation cosine similarity over hidden dimension `C`; neither `dim=1` nor per-token-trajectory correlation is disclosed.
3. **Wrapper / Helper-Only Misuse:** Both `get_pruned_layer_with_cosine` and the `--net Llama-2` guard lie directly on the primary `main_distill.py` / `scripts/run_llama*.sh` execution path.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `layer_select.py:81` invokes `torch.cosine_similarity(act[i], act[i+num_to_prune])` without `dim=-1`, defaulting to `dim=1` (sequence length axis `L`) rather than hidden dimension `C`.
  - `main_distill.py:132` guards pipeline execution under `if args.net is None:`, leaving `pmodel` unbound at line `218` when all three shipped launcher scripts pass `--net Llama-2`.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Running unmodified `get_pruned_layer_with_cosine` on a 6-layer `[1, 16, 32]` CPU mock where window `(1, 3)` has high channel cosine (`dim=-1`) and window `(2, 4)` has high sequence-axis cosine (`dim=1`) selects `start_l = 2` instead of the Eq. (2) optimum `start_l = 1`.
  - Running unmodified `block_scaling.generate_symmetric_matrix` on `C=32` confirms exact symmetric operator construction (`||H H^T - I||_max < 1e-5`).
  - Static AST + launcher check confirms `run_llama2-7b.sh:4` and `run_llama3-8b.sh:6` pass `--net Llama-2` into the `if args.net is None:` guard, leaving `pmodel` unbound at `main_distill.py:218`.
  - Running unmodified `datautils_block.get_offline_dataset` on a `(1, 4, 128)` mock teacher outputs `cached_topk_probs_dim = 50` and `cached_topk_indices_dim = 50` (vs. stated `K = 100`).
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Script Crash`.** All shipped launcher scripts (`scripts/run_llama*.sh`) crash out-of-the-box with `UnboundLocalError` on `pmodel` at `main_distill.py:218` (and dependency installation fails on `aarch64` due to `triton==3.1.0` having `x86_64`-only wheels). Full Table-1 $\Delta$ replay additionally requires LLM weights (`LLaMA-2-7B/13B`, `LLaMA-3-8B`).
