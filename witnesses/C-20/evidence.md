# Evidence Packet: C-20 — Asymmetric Dual Self-Distillation for 3D Self-Supervised Representation Learning

## Artifact Metadata
- **Case ID:** `C-20`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2506.21724` (Audited arXiv Version: `2506.21724v1`; Latest as of 2026-12-21: `2506.21724v1`)
- **Paper URL:** `https://arxiv.org/abs/2506.21724v1`
- **PDF URL:** `https://arxiv.org/pdf/2506.21724v1.pdf`
- **Audited PDF SHA-256:** `defe994a07f7304f454e3f7e37dc3f06dcb7f222bd10a8ef3b958df68c52a90e` (`32` pages, `3626614` bytes)
- **GitHub Repository:** `remcofl/AsymDSD` *(formerly `RFLeijenaar/AsymDSD`)*
- **Pinned Commit SHA:** `a3974451d2b2bc49ac0ff1efab628de3f6415742`
- **Pinned Snapshot URL:** `https://github.com/remcofl/AsymDSD/tree/a3974451d2b2bc49ac0ff1efab628de3f6415742`
- **Operational Pre-Status:** RECLAIM public benchmark pool member (`2/4` autonomous RECLAIM runs graded `reproduced`, best verdict `reproduced`, `run` tier, `5.7017` actual H100-h [`4.1083` reproduced], `18.1594` wall-clock h, `46,874,814` tokens).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Moderate Forward Drift`
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Retrain/Data`
- **Structural Modes:** `Mode A (Unstated Objectives/Config)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `defe994a07f7304f454e3f7e37dc3f06dcb7f222bd10a8ef3b958df68c52a90e` (`2506.21724v1`, `32` pages)

- **O1 (Multi-Crop Cross-Entropy Loss Excluding Same-View Pairs, Eq. (2)–(3)):**
  - **Location:** Section 3.1 (*Multi-Crop*), Eq. (2)–(3), PDF **p. 4**.
  - **Verbatim Quote (p. 4):**
    > "$\mathcal{L}^{\text{MC}}(V) = \frac{1}{2|V|}\sum_{u \in \{x_1^g, x_2^g\}} \sum_{v \in V \setminus \{u\}} \mathcal{L}^{\text{CLS}}(u, v)$, (2) $\mathcal{L}^{\text{CLS}}(u, v) = -P_{\theta'}^t(u)^\top \log P_\theta^s(v)$, (3)"

- **O2 (AsymDSD-B Architecture Specification, Table 9):**
  - **Location:** Appendix C.2, Table 9, PDF **p. 20–21** (encoder heads `6`, drop path `0.1`, patch embedding hidden dims `[[128, 256, 512], [1024]]`).

- **O3 (Objaverse-LVIS Few-Shot Evaluation Split):**
  - **Location:** Appendix C.3 (*Evaluation on Objaverse-LVIS*), PDF **p. 20** (categories with `> 10` instances, disjoint 10-shot train/test folds).

## 2. Pinned Code Coordinates

- **F1 (Same-View Diagonal Included in `ClsLoss.forward`):**
  - **Pinned Permalink:** [`asymdsd/loss/cls_loss.py#L12-L28`](https://github.com/RFLeijenaar/AsymDSD/blob/a3974451d2b2bc49ac0ff1efab628de3f6415742/asymdsd/loss/cls_loss.py#L12-L28)
  - **Symbol & Line Range:** `ClsLoss.forward` (`asymdsd/loss/cls_loss.py:24-27`) averages all `(i, j)` pairs including diagonal same-view pairs `(x_1^g, x_1^g)` and `(x_2^g, x_2^g)` (`50%` of the `2x2` global-global crop matrix), directly acknowledged by the author's inline `# TODO`. Called on global crops from `asymdsd/models/asymdsd.py:985, 1048, 1062`.
```python
# asymdsd/loss/cls_loss.py:24-27
        loss = -torch.einsum("bik,bjk->bij", target_probs, pred_logprobs).mean()
        # TODO: Consider multiplying by inverse eye matrix to ignore the diagonal
        # Now it doesn't ignore 'the diagonal' See KoLeo loss for how to do this.
```

- **F2 (AsymDSD-B Config Drift vs. Appendix C Table 9):**
  - **Pinned Permalink:** [`configs/ssrl/variants/model/ssrl_model_base.yaml#L1-L40`](https://github.com/RFLeijenaar/AsymDSD/blob/a3974451d2b2bc49ac0ff1efab628de3f6415742/configs/ssrl/variants/model/ssrl_model_base.yaml#L1-L40)
  - **Symbol & Line Range:** `ssrl_model_base.yaml` specifies `encoder_config.num_heads: 12` (vs. Table 9 `6`), `drop_path_p: 0.2` (vs. Table 9 `0.1`), and `point_embedding.init_args.hidden_dims: [[256, 512, 1024], [2048]]` (with `[[128, 256, 512], [1024]]` commented out right below it).

- **F3 (Auxiliary Objaverse-LVIS Split Name Mismatch):**
  - **Pinned Permalink:** [`asymdsd/data/datasets_/Objaverse_v2/objaverse_.py#L337-L379`](https://github.com/RFLeijenaar/AsymDSD/blob/a3974451d2b2bc49ac0ff1efab628de3f6415742/asymdsd/data/datasets_/Objaverse_v2/objaverse_.py#L337-L379), [`shell_scripts/py/Objaverse_fewshot_evals.py#L45-L46`](https://github.com/RFLeijenaar/AsymDSD/blob/a3974451d2b2bc49ac0ff1efab628de3f6415742/shell_scripts/py/Objaverse_fewshot_evals.py#L45-L46), [`configs/data/ObjaVerse_LVIS-S.yaml#L15-L17`](https://github.com/RFLeijenaar/AsymDSD/blob/a3974451d2b2bc49ac0ff1efab628de3f6415742/configs/data/ObjaVerse_LVIS-S.yaml#L15-L17)
  - **Symbol & Line Range:** `ObjaverseV2Builder` writes Zarr group `lvis_test_s{n}f{seed}` (line `373`) and keeps categories with `len(paths) >= self.lvis_few_shot` (line `337`), whereas both `Objaverse_fewshot_evals.py:46` and `ObjaVerse_LVIS-S.yaml:17` request `lvis_val_s10f{fold}`.

## 3. Active Execution-Path Trace
1. Pre-training via `shell_scripts/sh/train_ssrl.sh` runs `AsymDSD.training_step` (`asymdsd/models/asymdsd.py:740-1070`), passing global crop teacher probabilities and student logits to `self.cls_loss(...)` (`asymdsd/loss/cls_loss.py:12-28`, `F1`).
2. Selecting the ViT-B model variant loads `configs/ssrl/variants/model/ssrl_model_base.yaml` (`F2`).
3. Running `shell_scripts/py/Objaverse_fewshot_evals.py` loads `configs/data/ObjaVerse_LVIS-S.yaml` and overrides `split_map.test` to `lvis_val_s10f{fold}` (`F3`), mismatching `ObjaverseV2Builder`'s `lvis_test_s10f{fold}`.

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Including same-view diagonal pairs `(x_1^g, x_1^g)` and `(x_2^g, x_2^g)` in `ClsLoss.forward` contradicts the explicit set exclusion $v \in V \setminus \{u\}$ in Eq. (2) and alters both the loss value and gradient direction relative to cross-view-only distillation (`50%` of global-global pairs are same-view).
2. **Appendix / Footnote / Config Disclosure:** Eq. (2) explicitly excludes same-view pairs; the `TODO` comment in `cls_loss.py:25-26` confirms the omission was an unimplemented fix, not an intentional disclosed variant. *(Note: Section 3.3 describes applying `multi-mask` to the two global crops for implicit denoising, similar to MSN, so masked-global vs. unmasked-global pairs at `asymdsd.py:985, 1048` partially reflect that intent; however, the unmasked global-global branch at `asymdsd.py:1062` also executes `ClsLoss.forward` without diagonal masking.)*
3. **Wrapper / Helper-Only Misuse:** `self.cls_loss(...)` is called directly inside `AsymDSD.training_step` on the primary SSRL pre-training path.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `asymdsd/loss/cls_loss.py:24` averages the full `einsum("bik,bjk->bij", ...)` matrix including diagonal same-view pairs, contradicting Eq. (2)'s $v \in V \setminus \{u\}$.
  - `configs/ssrl/variants/model/ssrl_model_base.yaml` diverges from Appendix C Table 9 on `num_heads` (`12` vs. `6`), `drop_path_p` (`0.2` vs. `0.1`), and `hidden_dims` (`[[256, 512, 1024], [2048]]` vs. `[[128, 256, 512], [1024]]`).
  - `Objaverse_fewshot_evals.py:46` and `ObjaVerse_LVIS-S.yaml:17` request `lvis_val_s10f*`, while `objaverse_.py:373` writes `lvis_test_s*f*`.
- **(b) Measured Invariant / Sensitivity Witness:**
  - On a deterministic `(B=1, C=2, K=4)` 2-view global-crop pair (`p_logits_a` aligned on the diagonal, `diag_ce_mean_2view = 0.020012`), unmodified `ClsLoss.forward` evaluates to `2.520012` vs. literal Eq. (2) off-diagonal-only loss `5.020012` (`abs_gap_code_vs_eq2 = 2.5`).
  - YAML and source checks verify all three `ssrl_model_base.yaml` mismatches and the `lvis_val_s10f*` vs. `lvis_test_s*f*` split-name mismatch.
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Retrain/Data`.** Pre-training AsymDSD-S* / AsymDSD-B* from scratch takes `100–175` A100 GPU-hours (per Appendix C.2, p. 20) on the 930k-shape *Mixture* dataset, far exceeding the 1-GPU / 2-h budget. (RECLAIM evaluated the released ShapeNet checkpoint in `5.7017` actual H100-h / `18.1594` wall-clock h across `4` runs, with `2/4` reproduced.)
