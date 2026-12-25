# Evidence Packet: C-19 — SharpZO: Hybrid Sharpness-Aware Vision Language Model Prompt Tuning via Forward-Only Passes

## Artifact Metadata
- **Case ID:** `C-19`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2506.20990` (Audited arXiv Version: `2506.20990v2`; Latest as of 2026-12-21: `2506.20990v2`)
- **Paper URL:** `https://arxiv.org/abs/2506.20990v2`
- **PDF URL:** `https://arxiv.org/pdf/2506.20990v2.pdf`
- **Audited PDF SHA-256:** `4767c12a40ebbb2be773c3e5bf225bd67e55d45534466606705c80a41a06222b` (`20` pages, `1397472` bytes)
- **GitHub Repository:** `yifanycc/sharpzo`
- **Pinned Commit SHA:** `2f4c57115d4ca1116ac5abfc8f22e18c7f02705f`
- **Pinned Snapshot URL:** `https://github.com/yifanycc/sharpzo/tree/2f4c57115d4ca1116ac5abfc8f22e18c7f02705f`
- **Operational Pre-Status:** RECLAIM public benchmark pool member (`2/4` autonomous RECLAIM runs graded `reproduced`, best verdict `reproduced`, `run` tier, `17.1421` actual H100-h [`10.4981` reproduced], `20.4125` wall-clock h, `36,768,489` tokens).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Major Forward Violation` (Criterion M1)
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Retrain/Data`
- **Structural Modes:** `Mode B (Broken Active Mechanism/Control); Mode A (Unstated Objectives/Config)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `4767c12a40ebbb2be773c3e5bf225bd67e55d45534466606705c80a41a06222b` (`2506.20990v2`, `20` pages)

- **O1 (Stage-1 Sharpness-Aware Perturbation $\boldsymbol{\epsilon}^*_t$, Eq. (3)):**
  - **Location:** Section 3.1 (*Stage 1: Sharpness-Aware CMA-ES Method*), Eq. (3), PDF **p. 5**.
  - **Verbatim Quote (p. 5):**
    > "$\mathbf{w}_i \sim \boldsymbol{\epsilon}_t^* + \boldsymbol{\theta}_t + \delta_t \mathcal{N}(0, \mathbf{C}_t), \; i \in [1, S], \qquad \boldsymbol{\epsilon}_t^* = \rho \frac{\nabla L(\boldsymbol{\theta}_t)}{\|\nabla L(\boldsymbol{\theta}_t)\|_2}$. (3)"

- **O2 (Stage-2 Sparse ZO Optimization & Z-Pruning Metric, Eqs. (4)–(5)):**
  - **Location:** Section 3.2, Eqs. (4)–(5), PDF **p. 6**; Algorithm 1 lines 6–11, PDF **p. 6**.
  - **Verbatim Quote (p. 6):**
    > "$\hat{\nabla}_{\mathbf{w}} L(\mathbf{w}) = \frac{L(\mathbf{w} + \mu \cdot \boldsymbol{\Omega}\mathbf{u}) - L(\mathbf{w} - \mu \cdot \boldsymbol{\Omega}\mathbf{u})}{2\mu}\mathbf{u}$ (4)"
    > "$\boldsymbol{\Omega} = |\mathbf{w}|^2 \cdot z(\mathbb{E}_{x \sim \mathcal{D}}[\hat{\nabla} L(\mathbf{w}, x)^2])$ ... (5) where $z(g^2) = (g^2 - \mu_g)/\sigma_g$ denote the Z-score normalization"
    > "Algorithm 1 line 11: $\mathbf{w}_{t+1} \leftarrow \mathbf{w}_t - \eta \cdot \hat{\nabla} L(\mathbf{w}_t)$"

## 2. Pinned Code Coordinates

- **F1 (Active Launcher Bypasses Sparse ZO; Direct CLI Default `zo-pruned` Has Inverted Sort + `z(|G|)` — Criterion M1):**
  - **Pinned Permalink:** [`run_all_final_exps.sh#L4`](https://github.com/yifanycc/sharpzo/blob/2f4c57115d4ca1116ac5abfc8f22e18c7f02705f/run_all_final_exps.sh#L4), [`main_sharpzo.py#L63-L70`](https://github.com/yifanycc/sharpzo/blob/2f4c57115d4ca1116ac5abfc8f22e18c7f02705f/main_sharpzo.py#L63-L70), [`main_sharpzo.py#L209-L234`](https://github.com/yifanycc/sharpzo/blob/2f4c57115d4ca1116ac5abfc8f22e18c7f02705f/main_sharpzo.py#L209-L234)
  - **Symbol & Line Range:** **Active launcher path:** `run_all_final_exps.sh:4` passes `--prompt_trainer zo`, completely bypassing Sparse ZO pruning (so the ascending-sort bug does **not** execute via the shell launcher). **Direct CLI default path:** running `python main_sharpzo.py` directly uses `--prompt_trainer zo-pruned` (`main_sharpzo.py:542`), where both `zo_perturb_parameters` (`lines 66-69`) and `zo_update` (`lines 230-233`) sort Z-pruning scores in **ascending** order (`torch.sort(score, dim=-1, stable=True)`) and select the first `prune_ratio` slice (`[:int(len(score) * self.args.prune_ratio)]`), keeping the **lowest/most-negative** sensitivity scores active and zeroing out the top scores. Moreover, `_pruner_zero_score` (`lines 209-219`) uses `z(|G|)` instead of Eq. (5)'s `z(G^2)`.
```python
# main_sharpzo.py:211-219, 230-233
        abs_w = torch.abs(param)
        abs_g = torch.abs(param_grad)
        scaled_g = self._z_score_scale(abs_g)
        score = abs_w * abs_w * scaled_g
        return score
...
                sort_res = torch.sort(score, dim=-1, stable=True)
                indices = sort_res[1][:int(len(score) * self.args.prune_ratio)]
                mask.scatter_(0, indices, True)
```

- **F2 (Unzeroed Infinite Gradient Accumulation in `ZOTrainer.zo_step` — Criterion M1):**
  - **Pinned Permalink:** [`main_sharpzo.py#L194-L202`](https://github.com/yifanycc/sharpzo/blob/2f4c57115d4ca1116ac5abfc8f22e18c7f02705f/main_sharpzo.py#L194-L202)
  - **Symbol & Line Range:** `ZOTrainer.zo_step` accumulates `self.grad_tmp[name] += self.projected_grad[i] * z / self.num_pertub` without ever resetting `self.grad_tmp[name]` before or after `zo_update()`, summing all prior steps' gradients (and any residual Stage-1 CGE gradient) indefinitely.
```python
# main_sharpzo.py:194-201
        for i in range(self.num_pertub):
            torch.manual_seed(self.zo_random_seed[i])

            for name, param in self.named_parameters_to_optim:
                z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device,
                                 dtype=param.data.dtype)
                self.grad_tmp[name] += self.projected_grad[i] * z / self.num_pertub
```

- **F3 (Stage-1 Sharpness Perturbation $\boldsymbol{\epsilon}^*_t$ Norm Shrunk by $1/\sqrt{40}$ — Criterion M1):**
  - **Pinned Permalink:** [`main_sharpzo.py#L126-L138`](https://github.com/yifanycc/sharpzo/blob/2f4c57115d4ca1116ac5abfc8f22e18c7f02705f/main_sharpzo.py#L126-L138), [`main_sharpzo.py#L473-L475`](https://github.com/yifanycc/sharpzo/blob/2f4c57115d4ca1116ac5abfc8f22e18c7f02705f/main_sharpzo.py#L473-L475), [`utils.py#L109-L111`](https://github.com/yifanycc/sharpzo/blob/2f4c57115d4ca1116ac5abfc8f22e18c7f02705f/utils.py#L109-L111)
  - **Symbol & Line Range:** `zo_step_cge` populates all `popsize = 40` rows (`dataset_configs/eurosat.yaml:15`) of `grad` identically (`grad[:, i] = ...`). `compute_eps` divides by the Frobenius norm of the `(40, D)` matrix ($\sqrt{40}\|\nabla \bar{\mathbf{w}}\|_2$), and `main_sharpzo.py:475` averages rows via `eps = eps.mean(dim=0)`, shrinking $\|\boldsymbol{\epsilon}\|_2$ to $\rho / \sqrt{40} \approx 0.1581\,\rho$ (an `84.19%` norm reduction relative to Eq. (3)).

- **F4 (Unused `val_loader` & In-Loop `test_features` Evaluation — Protocol Observation):**
  - **Pinned Permalink:** [`main_sharpzo.py#L406-L411`](https://github.com/yifanycc/sharpzo/blob/2f4c57115d4ca1116ac5abfc8f22e18c7f02705f/main_sharpzo.py#L406-L411), [`main_sharpzo.py#L503-L506`](https://github.com/yifanycc/sharpzo/blob/2f4c57115d4ca1116ac5abfc8f22e18c7f02705f/main_sharpzo.py#L503-L506)
  - **Symbol & Line Range:** `run()` accepts `val_loader` (`line 406`) and passes it to `PromptLearner` (`line 411`, which never reads it), never pre-loads `"val"` features (despite comment `# Pre-load val features` at `line 408`), pre-loads `"test"` features at `line 410`, and polls `evaluate_model(args, bb_clip, prompt_learner, test_features, test_labels)` inside the training loop (`line 504`, logged to `wandb`). Criterion M1 remains anchored on `F1–F3` because `best_acc` is never wired to checkpoint selection.

## 3. Active Execution-Path Trace
1. `run_all_final_exps.sh:4` launches `python main_sharpzo.py ... --prompt_trainer zo --smoothness_estimator zo --rho 0.1 --change_point 100 --total_steps 200000`.
2. In Stage 1 (`step < 100`, `main_sharpzo.py:470-482`), `compute_eps` (`utils.py:103-111`) calls `zo_step_cge` on `(40, 512)` `input_param`, divides by the full Frobenius norm, and `main_sharpzo.py:475` takes `.mean(dim=0)` (`F3`).
3. In Stage 2 (`step >= 100`, `main_sharpzo.py:484-502`), the **active launcher path** (`run_all_final_exps.sh:4`, `--prompt_trainer zo`) skips Sparse ZO masking entirely while executing `F2` (unzeroed `self.grad_tmp` every step) and `F3` ($1/\sqrt{40}$ norm shrink). Separately, the **direct CLI default path** (`main_sharpzo.py:542`, `--prompt_trainer zo-pruned`) hits the inverted ascending `torch.sort` and `z(|G|)` score (`F1`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Inverting top-sensitivity selection to bottom-sensitivity selection (`mask == 1` on lowest/negative scores), accumulating unzeroed gradients across all prior steps, and shrinking the SAM radius $\rho$ by $1/\sqrt{40}$ are strictly non-equivalent to Algorithm 1 and Eqs. (3)–(5).
2. **Appendix / Footnote / Config Disclosure:** Neither ascending bottom-k masking, unzeroed gradient accumulation, nor $1/\sqrt{S}$ SAM scaling is disclosed in the manuscript.
3. **Wrapper / Helper-Only Misuse:** All three defects execute directly inside `main_sharpzo.py` and `utils.py` from `run_all_final_exps.sh`. *(Separately, `requirements.txt` contains conflicting pins `pyyaml==6.0.2` and `pyyaml==6.0.3`.)*

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `run_all_final_exps.sh:4` disables Sparse ZO (`--prompt_trainer zo`); under `zo-pruned`, `main_sharpzo.py:67-68` and `231-232` sort ascending and keep the bottom `prune_ratio` scores, while `_pruner_zero_score:215-218` computes `|W|^2 * z(|G|)` instead of `|W|^2 * z(G^2)`.
  - `main_sharpzo.py:201` appends to `self.grad_tmp[name]` with `+=` without ever zeroing it across steps.
  - `main_sharpzo.py:138, 475` + `utils.py:110-111` shrink Stage-1 $\|\boldsymbol{\epsilon}\|_2$ to $\rho / \sqrt{40}$.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Active launcher path (`run_all_final_exps.sh:4`): passes `--prompt_trainer zo` (bypassing Sparse ZO), executes unzeroed `self.grad_tmp` (`F2`), and shrinks Stage-1 $\|\boldsymbol{\epsilon}\|_2$ by $1/\sqrt{40}$ (`F3`).
  - Direct CLI default path (`main_sharpzo.py:542`, `--prompt_trainer zo-pruned`): unmodified `ZOTrainer._pruner_zero_score` + `zo_update` (`D=20`, `prune_ratio=0.1`) updates indices `[0, 1]` (lowest scores) rather than top-2 indices `[18, 19]` (`zo_pruned_top2_overlap = 0`) and produces negative scores (`z_pruning_has_negative_scores = true`).
  - Two consecutive unmodified `ZOTrainer.zo_step` calls yield `grad_tmp_step2 == grad_step1 + grad_step2` (`grad_tmp_exact_accumulation_err = 0.0`) with `grad_tmp_residual_vs_fresh_step2 = grad_step1_norm = 21.382774`.
  - Unmodified `compute_eps` followed by `.mean(dim=0)` on `(40, 8)` `input_param` (`rho = 0.1`) yields `||eps||_2 / rho = 0.158114` (`1 / sqrt(40)`), an `84.1886%` norm shrinkage.
  - Static check of `main_sharpzo.py` confirms `pre_load_features(cfg, "val", ...)` is absent (`val_split_never_preloaded = true`) while `evaluate_model(..., test_features, test_labels)` is polled inside `run()`'s training loop (`test_split_polled_in_train_loop = true`).
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Retrain/Data`.** End-to-end Table-1 counterfactual replay requires external vision datasets (EuroSAT / ImageNet / 9 additional datasets per `DATASET.md`), CLIP checkpoints, and multi-hour `200,000`-step runs (RECLAIM burned `17.1421` actual H100-h / `20.4125` wall-clock h across `4` runs, with only `2/4` reproduced).
