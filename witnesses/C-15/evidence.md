# Evidence Packet: C-15 — Geometrically Accurate Feed-Forward Gaussian Splatting for Unbounded Scenes

## Artifact Metadata
- **Case ID:** `C-15`
- **Venue:** ECCV 2026 Workshop (S3DSGR)
- **Source ID:** `arXiv:2611.35287` (Audited arXiv Version: `2611.35287v1`; Latest as of 2026-12-18: `2611.35287v1`)
- **Paper URL:** `https://arxiv.org/abs/2611.35287v1`
- **PDF URL:** `https://arxiv.org/pdf/2611.35287v1.pdf`
- **Audited PDF SHA-256:** `1df40752b6ffb2fcb5ad6d3a9fc7afeccfd8dada547df9af59b0457d45750e57` (`17` pages, `22958364` bytes)
- **GitHub Repository:** `blancocd/GAFFGSUS`
- **Pinned Commit SHA:** `48e053052f3faca2130b482f976653347af24891`
- **Pinned Snapshot URL:** `https://github.com/blancocd/GAFFGSUS/tree/48e053052f3faca2130b482f976653347af24891`
- **Operational Pre-Status:** Post-cutoff stratum (`stratum = post_cutoff_2026`, outside the earlier `RECLAIM` NeurIPS 2025 pool).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Major Forward Violation`
- **Reverse Manuscript Drift:** `Yes`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Retrain/Data` *(reconciled via strict precedence #2 from pre-consensus `Cache/Scorer`)*
- **Structural Modes:** `Mode A (Unstated Objective/Config) + Mode C (Evaluation Leakage / Broken Control) + Mode D (Reverse Manuscript Drift)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `1df40752b6ffb2fcb5ad6d3a9fc7afeccfd8dada547df9af59b0457d45750e57` (`2611.35287v1`, `17` pages)

- **O1 (Novel-View Evaluation Protocol in Table 3):**
  - **Location:** Table 3 (*Photometric Quality*), PDF **p. 13**.
  - **Verbatim Quote (p. 13):**
    > "Table 3: Photometric Quality. We report visual quality metrics and the High-Resolution Rendering Consistency (HRRC) [5] across different resolutions and sampling rates on novel views."

- **O2 (Explicit Exclusion of `Courthouse` and `Meetingroom` From Tanks and Temples Evaluation):**
  - **Location:** Section 4 (*Experiments*, *Datasets*), PDF **p. 10**.
  - **Verbatim Quote (p. 10):**
    > "scenes from the Tanks and Temples (TnT) [12] dataset (no Courthouse nor Meetingroom)."

- **O3 (Reverse Manuscript Drift Check — 3D Smoothing Filter Covariance in Eqs. (5)–(6)):**
  - **Location:** Section 3.3 (*3D Smoothing Filter for Feed-Forward Gaussian Splatting*), Equations (5)–(6), PDF **p. 8**.
  - **Verbatim Quote (p. 8):**
    > "$\mathcal{N}(0, s\mathbf{I}) \xrightarrow{\text{unproject}} \mathcal{N}\!\left(0, s\frac{d}{f}\mathbf{I}\right)$. Since the scale of the 3D filter is then $s/\nu$, where $\nu = f/d$ is the sampling frequency..."

## 2. Pinned Code Coordinates

- **F1 (Evaluation Scripts Set `test.render_both_views=true`, Averaging Input Context Views Into Reported Novel-View Metrics):**
  - **Pinned Permalink:** [`scripts/infer/base_gggs_eanc_fine.sh#L89`](https://github.com/blancocd/gaffgsus/blob/48e053052f3faca2130b482f976653347af24891/scripts/infer/base_gggs_eanc_fine.sh#L89), [`scripts/infer/base_gof_eanc_fine.sh#L89`](https://github.com/blancocd/gaffgsus/blob/48e053052f3faca2130b482f976653347af24891/scripts/infer/base_gof_eanc_fine.sh#L89), [`scripts/infer/base_gsplat.sh#L89`](https://github.com/blancocd/gaffgsus/blob/48e053052f3faca2130b482f976653347af24891/scripts/infer/base_gsplat.sh#L89), [`src/model/model_wrapper.py#L1043-L1046`](https://github.com/blancocd/gaffgsus/blob/48e053052f3faca2130b482f976653347af24891/src/model/model_wrapper.py#L1043-L1046), and [`src/model/model_wrapper.py#L1274-L1281`](https://github.com/blancocd/gaffgsus/blob/48e053052f3faca2130b482f976653347af24891/src/model/model_wrapper.py#L1274-L1281)
  - **Symbol & Line Range:** All three base Table-3 inference scripts (`scripts/infer/base_gsplat.sh`, `base_gggs_eanc_fine.sh`, `base_gof_eanc_fine.sh`), and `16/17` scripts in `scripts/infer/`, set `test.render_both_views=true`. In `ModelWrapper.test_step` (`src/model/model_wrapper.py:1274-1281`), this concatenates `batch['context']["image"][0]` (the input conditioning views) with `batch['target']["image"][0]` and evaluates PSNR, SSIM, and LPIPS across the combined tensor rather than held-out novel views only.
```python
# src/model/model_wrapper.py:1274-1281
            if self.test_cfg.render_both_views:
                rgb_gt = torch.cat((batch['context']["image"][0], batch['target']["image"][0]), dim=0)
                depth_gt = torch.cat((batch['context']["depth"][0], batch['target']["depth"][0]), dim=0) if "depth" in batch['context'] else None
                indices = torch.cat((batch['context']["index"][0], batch['target']["index"][0]), dim=0)
                camera_poses = torch.cat((batch["context"]["extrinsics"][0], batch["target"]["extrinsics"][0]), dim=0)
                intrinsics = torch.cat((batch['context']["intrinsics"][0], batch['target']["intrinsics"][0]), dim=0)
                near = torch.cat((batch['context']["near"][0], batch['target']["near"][0]), dim=0)
                far = torch.cat((batch['context']["far"][0], batch['target']["far"][0]), dim=0)
```

- **F2 (Shipped Tanks and Temples Evaluation Index JSONs Include Stated-Excluded `Courthouse` and `Meetingroom` Scenes):**
  - **Pinned Permalink:** [`assets/tnt_evaluation/tnt_ctx_8v_tgt_7v_handcrafted.json#L44`](https://github.com/blancocd/gaffgsus/blob/48e053052f3faca2130b482f976653347af24891/assets/tnt_evaluation/tnt_ctx_8v_tgt_7v_handcrafted.json#L44), [`assets/tnt_evaluation/tnt_ctx_8v_tgt_7v_handcrafted.json#L107`](https://github.com/blancocd/gaffgsus/blob/48e053052f3faca2130b482f976653347af24891/assets/tnt_evaluation/tnt_ctx_8v_tgt_7v_handcrafted.json#L107), and [`assets/tnt_evaluation/tnt_ctx_16v_tgt_15v_handcrafted.json#L76-L187`](https://github.com/blancocd/gaffgsus/blob/48e053052f3faca2130b482f976653347af24891/assets/tnt_evaluation/tnt_ctx_16v_tgt_15v_handcrafted.json#L76-L187)
  - **Symbol & Line Range:** Every Tanks and Temples evaluation index JSON under `assets/tnt_evaluation/` (all 14 files referenced by `scripts/infer/*.sh` for `dataset=tnt` at `8` and `16` views) includes top-level keys for `"Courthouse"` and `"Meetingroom"` despite Section 4 explicitly stating `(no Courthouse nor Meetingroom)`.

- **F3 (Unstated Edge-Aware Depth Smoothness Regularizer Active by Default in Fine-Tuning Scripts):**
  - **Pinned Permalink:** [`config/main.yaml#L72`](https://github.com/blancocd/gaffgsus/blob/48e053052f3faca2130b482f976653347af24891/config/main.yaml#L72), [`src/model/model_wrapper.py#L756-L795`](https://github.com/blancocd/gaffgsus/blob/48e053052f3faca2130b482f976653347af24891/src/model/model_wrapper.py#L756-L795), and [`scripts/train/small_gggs_eanc_fine.sh#L7-L38`](https://github.com/blancocd/gaffgsus/blob/48e053052f3faca2130b482f976653347af24891/scripts/train/small_gggs_eanc_fine.sh#L7-L38)
  - **Symbol & Line Range:** `config/main.yaml:72` defaults `depth_smooth_loss_weight: 0.01`, which is added to total training loss in `model_wrapper.py:773-795`. While `scripts/resplat/*.sh` explicitly override `train.depth_smooth_loss_weight=0.`, none of the 6 fine-tuning scripts in `scripts/train/*_fine.sh` zero it out, activating an unstated regularizer throughout training.

- **R1 (Reverse Manuscript Drift — Dimensionally Broken 3D Filter Covariance $s\frac{d}{f}\mathbf{I}$ in Eqs. (5)–(6) vs. Valid Code $s\left(\frac{d}{f}\right)^2$):**
  - **Pinned Permalink:** [`src/model/encoder/encoder_resplat.py#L698-L716`](https://github.com/blancocd/gaffgsus/blob/48e053052f3faca2130b482f976653347af24891/src/model/encoder/encoder_resplat.py#L698-L716)
  - **Symbol & Line Range:** Paper Eqs. (5)–(6) (p. 8) write the 3D Gaussian filter *covariance* matrix as $s \frac{d}{f} \mathbf{I}$ (and say `"the scale of the 3D filter is then s/ν"`), which is dimensionally inconsistent because $s$ is a 2D pixel variance ($\text{px}^2$) and unprojecting scales standard deviation by $d/f$ (units $\text{m}/\text{px}$), requiring variance to scale as $s (d/f)^2$. Meanwhile, active code in `encoder_resplat.py:704-716` computes `filter_3d = torch.sqrt(nyquist_kernel_size) * depths_for_scale_projection / focal_length_x.unsqueeze(-1)` and adds `torch.square(filter_3d)` to `torch.square(scales)`, implementing the physically valid squared variance $s(d/f)^2$. *Note:* a clean-room re-implementation written solely from the PDF's Eqs. (5)–(6) **could inherit** this dimensional error.
```python
# src/model/encoder/encoder_resplat.py:704-716
            filter_3d = torch.sqrt(nyquist_kernel_size) * depths_for_scale_projection / focal_length_x.unsqueeze(-1)
            scales_square = torch.square(scales) # [B, V, H*W, 3]
            det1 = scales_square.prod(dim=-1) # [B, V, H*W]
            scales_square_after_filter_3d = scales_square + torch.square(filter_3d).unsqueeze(-1)
            det2 = scales_square_after_filter_3d.prod(dim=-1)
            coef = torch.sqrt(det1 / det2) # [B, V, H*W]
            opacities = opacities * coef.unsqueeze(-1) # [B, V, H*W, 1]
            scales = torch.sqrt(scales_square_after_filter_3d)
```

## 3. Active Execution-Path Trace
1. `scripts/infer/{base_gsplat,base_gggs_eanc_fine,base_gof_eanc_fine}.sh` (`F1`) launch `python -m src.main +experiment=dl3dv mode=test` with `test.render_both_views=true` and `dataset.view_sampler.index_path=assets/tnt_evaluation/tnt_ctx_{8v_tgt_7v,16v_tgt_15v}_handcrafted.json` (`F2`).
2. `ModelWrapper.test_step` (`src/model/model_wrapper.py:1043, 1274`) concatenates `context` + `target` images into `rgb_gt`, inflating novel-view metrics with input views (`F1`).
3. `scripts/train/*_fine.sh` inherit `config/main.yaml:72` (`depth_smooth_loss_weight: 0.01`, `F3`) while encoding primitives through `encoder_resplat.py:698-716` (`R1`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Evaluating `PSNR`/`SSIM`/`LPIPS` on `context + target` views (`render_both_views=true`) is strictly non-equivalent to held-out `"novel views"` reported in Table 3 (p. 13), because input views are directly observed conditioning frames. Conversely, `encoder_resplat.py:704-716` is the mathematically sound implementation, whereas Eqs. (5)–(6) in the PDF drop the square (`R1`).
2. **Appendix / Footnote / Config Disclosure:** Section 4 (p. 10) explicitly claims TnT excludes `Courthouse` and `Meetingroom` despite shipped `assets/tnt_evaluation/*.json` containing both, and Table 3 claims `"on novel views"` without disclosing `render_both_views=true`.
3. **Wrapper / Helper-Only Misuse:** All three forward defects reside directly in the top-level training (`scripts/train/*_fine.sh`), inference (`scripts/infer/*.sh`), and evaluation index files (`assets/tnt_evaluation/*.json`).

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `16/17` `scripts/infer/*.sh` scripts (including all 3 base Table 3 scripts) set `test.render_both_views=true`, feeding input `context` views into novel-view evaluation in `src/model/model_wrapper.py#L1274-L1281` (Criterion M2).
  - Shipped TnT index JSONs include `Courthouse` and `Meetingroom` contradicted by Section 4 p. 10 (Criterion M2), and `config/main.yaml#L72` activates unstated `depth_smooth_loss_weight: 0.01` across all 6 `scripts/train/*_fine.sh` runs (Mode A).
  - Reverse Manuscript Drift (`R1`): Eqs. (5)–(6) (p. 8) print dimensionally invalid variance $s \frac{d}{f} \mathbf{I}$ while `encoder_resplat.py#L698-L716` implements valid $s(d/f)^2$.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Mirroring `ModelWrapper.test_step` (`model_wrapper.py:1275,1686`) under `render_both_views=true` (`1` context view + `1` target view) and perturbing *only* the input `context["image"]` ground-truth shifts reported PSNR from **`30.458 dB`** (clean) to **`18.601 dB`** ($\Delta = \mathbf{-11.856\text{ dB}}$), proving that held-in input views directly govern the Table-3 score.
  - Analytical view-weighting identity matching `model_wrapper.py:1275` (`torch.cat((context, target), dim=0)`) and `model_wrapper.py:1686` (`compute_psnr(rgb_gt, rgb).mean().item()`): $\text{PSNR}_{\text{reported}} = \frac{N_{\text{ctx}} \cdot \text{PSNR}_{\text{ctx}} + N_{\text{tgt}} \cdot \text{PSNR}_{\text{tgt}}}{N_{\text{ctx}} + N_{\text{tgt}}}$, giving $\Delta\text{PSNR} = \frac{N_{\text{ctx}}}{N_{\text{ctx}} + N_{\text{tgt}}}(\text{PSNR}_{\text{ctx}} - \text{PSNR}_{\text{tgt}})$. On the shipped Tanks and Temples evaluation splits, input conditioning views carry **`53.33%`** (`8/15`) weight at `8v ctx / 7v tgt` and **`51.61%`** (`16/31`) weight at `16v ctx / 15v tgt` (verified symbolically via `sympy` and numerically to `< 1e-5` dB).
  - Default `config/main.yaml#L72` resolves to **`depth_smooth_loss_weight = 0.01`** (non-zero active loss confirmed in `model_wrapper.py#L793`).
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Retrain/Data` (reconciled).** Pretrained model checkpoints (`checkpoints/*.ckpt`), multi-view datasets (`mipnerf360`, `tnt`, `dl3dv`), and cached per-view rendered outputs are omitted from the repository. Had per-view rendered images or prediction caches been archived, fixing `test.render_both_views=false` and filtering `Courthouse`/`Meetingroom` to re-score Table 3 would finish in `< 1 minute`.
