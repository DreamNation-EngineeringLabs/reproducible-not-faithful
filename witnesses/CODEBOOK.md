# Independent Adjudication Codebook (`N = 20`, `C-01`–`C-20`)

## 1. Purpose and Scope
This codebook defines the grading rules for independent human adjudication of the `20` accepted machine learning repositories (`C-01`–`C-20`) in this study. Each blinded evidence packet contains verbatim manuscript obligations (with section, equation/algorithm/table number, PDF page number, and audited PDF SHA-256), pinned 40-character git commit coordinates with verbatim source snippets, an active execution-path trace from documented entrypoints, an innocent-explanation check, and deterministic behavioral witness outputs.

**Scope boundaries:**
- Only the `20` primary cases (`C-01`–`C-20`) are graded under this codebook.
- Adjudicators must grade strictly from the verified evidence packet (and, if desired, the pinned public repository snapshot and audited PDF) rather than reputation, venue prestige, or prior operational replay status.

---

## 2. Active Execution-Path Rule & Pre-Grading Fairness Gate

Before any discrepancy is scored as a forward code divergence, three preconditions must hold:

1. **Active Execution-Path Reachability:** The target code must lie on an active execution path reachable from the repository's documented `README.md`, launcher scripts (`scripts/*.sh`), CLI entrypoints, or shipped default configuration files (`*.yaml`, `*.ini`, `*.json`). Dead scratch files, unused helper classes, and legacy modules unreachable from documented entrypoints are **excluded** from forward-violation grading.
2. **Innocent-Explanation Exclusions:** A discrepancy is **not** a violation if any of the following holds:
   - *(a) Mathematical / Framework Equivalence:* The implementation is algebraically equivalent up to constant scaling absorbed by downstream layers, standard log-space identities, framework defaults (e.g., PyTorch/JAX default parameter conventions matching the paper's notation), or benign constant-factor conventions that preserve all reported comparisons and rankings (e.g., $\frac{1}{2}$ in squared Hellinger divergence when ratios or rankings are evaluated).
   - *(b) Explicit Disclosure:* The parameter, approximation, or deviation is explicitly disclosed in the main text, appendix, table footnote, or documented experiment config.
   - *(c) Helper-Only Misuse:* The apparent discrepancy only arises when calling an internal helper outside its documented top-level wrapper or default configuration.
   - *(d) Deterministic Numerical / Metadata Tolerance:* Outputs of deterministic closed-form or analytical formula checks match reported values within `< 1%` relative deviation attributable to benign rounding or runtime struct/metadata header offsets. *(This `< 1%` threshold applies strictly to deterministic analytical checks and never to stochastic training variance.)*
3. **Orthogonality to Operational Runnability:** Out-of-the-box runtime crashes and dependency bit-rot (e.g., `AttributeError`, `KeyError`, `ImportError`, or SciPy API `TypeError`) belong strictly in **Dimension 3 (`Script Crash`)**, not Dimension 1—unless the crash itself proves an unimplemented or broken claimed mechanism (e.g., raising `NotImplementedError` when a claimed core feature is enabled, which falls under Criterion M1).

---

## 3. Dimension 1 — Forward Code Fidelity (`Major` / `Moderate` / `Minor` / `Conforming`)

Dimension 1 grades whether the **active, documented code** faithfully implements the peer-reviewed manuscript's methodological, theoretical, and experimental specification.

### `Major Forward Violation` (`Major`)
Assign **`Major`** when an active, documented execution path unequivocally violates at least one of the following three primary-path criteria (**M1–M3**):

- **Criterion M1 (Core Mechanism or Theoretical Constraint Breach):** Active code disables, bypasses, inverts, mis-targets, or breaks a named core mechanism, regularizer, ODE/optimization step, or theoretical constraint foregrounded in the paper's title, abstract, theorem, or main algorithm (for example: disabling fusion by default with `NotImplementedError` when enabled; applying an $L_1$ penalty on a linear weight matrix to a `LayerNorm` gain vector; optimizing a supposedly non-trainable global scalar parameter in violation of a stated locality definition; replacing a stated per-patch wavelet spectral energy mask with an axis-misaligned FFT interpolation).
- **Criterion M2 (Primary Evaluation Split Contamination or Metric Leakage):** Active code evaluates, selects checkpoints/hyperparameters, or computes headline test scores for the proposed method on leaked training/test splits or input context views (for example: aliasing `val_dl` and `test_dl` to the identical `test_ds` object; passing `test_features`/`test_labels` as validation data for checkpoint selection; leaking test subjects into training preprocessing; averaging input context views into a reported novel-view synthesis score).
- **Criterion M3 (Corrupted Null Control or Headline Metric Arithmetic):** Active code corrupts a baseline/null control or main-text summary calculation in a way that materially alters or invalidates a headline reported comparison (for example: omitting an outlier-low model from a stated multi-model mean, or corrupting a baseline/null control in a way that systematically inflates headline gap claims in the paper's actual operating regime).

### `Moderate Forward Drift` (`Moderate`)
Assign **`Moderate`** when there is no unequivocal primary-path M1–M3 breach, **yet** active code introduces substantive methodological, architectural, or protocol drift that alters quantitative behavior—specifically any of:

1. **Algorithmic / Loss / Architectural Drift:** Undisclosed changes to loss terms, clamping bounds, normalization factors, update ordering (e.g., asynchronous in-place vs. synchronous state updates), smoothing/centering terms, or model layer/width structure that alter optimization dynamics or estimator behavior while keeping the core algorithm recognizable.
2. **Ambiguous-Provenance Training Defect:** A severe defect in a shipped training entrypoint (e.g., indenting `loss.backward()` / `optimizer.step()` outside the mini-batch loop or hardcoding a module scalar that ignores its config argument) where released pretrained checkpoints exhibit parameter values incompatible with the buggy script, leaving ambiguity over whether the published tables were produced by that script.
3. **Auxiliary / Diagnostic-Only Leakage:** Test-label leakage confined strictly to an auxiliary or diagnostic reference script (e.g., using `(val_acc, test_acc)` as an exact-tie breaker for an oracle upper bound excluded from deployable-baseline claims) rather than the primary proposed method's training or evaluation loop.

*(Out-of-the-box script crashes and dependency bit-rot are excluded from `Moderate` and recorded strictly under Dimension 3 `Script Crash`.)*

### `Minor Configuration Drift` (`Minor`)
Assign **`Minor`** when core equations, algorithmic steps, architecture, and split isolation are faithfully implemented, **yet** shipped default CLI flags, example config files, or non-structural experiment parameters diverge from stated manuscript or appendix defaults (without breaking core math or leaking evaluation splits).

### `Conforming Forward Code` (`Conforming`)
Assign **`Conforming`** when active code faithfully implements all audited mathematical formulas, algorithmic steps, architectural constraints, default experiment configurations, and split-isolation guarantees—up to algebraic/framework equivalence, benign comparison-preserving constant-factor conventions, explicit disclosures, and deterministic numerical/metadata offsets (`< 1%` scoped strictly to closed-form analytical calculations, never stochastic training variance). Graded independently of environment-induced crashes (Dimension 3) and printed PDF typos (Dimension 2).

---

## 4. Dimension 2 — Reverse Manuscript Drift (`Yes` / `No`)

Dimension 2 is a binary indicator evaluating whether the **peer-reviewed PDF** contains a verifiable mathematical or algebraic specification error while the **released active code** implements the mathematically valid formula:

- **`Yes`:** At least one printed equation in the audited PDF is dimensionally inconsistent (e.g., linear $d/f$ instead of squared $(d/f)^2$ for variance propagation), double-counts/drops a channel or rank factor (e.g., $c_{\text{out}}^2$ instead of $c_{\text{in}} c_{\text{out}}$ in MAC complexity; dividing trace by batch size $b$ instead of spectrum rank $m$), or reverses matrix multiplication order relative to Sinkhorn scaling, **while** the corresponding active repository function implements the mathematically valid operation. *(Note: a clean-room re-implementation written solely from the PDF could inherit these errors.)*
- **`No`:** No verified broken printed PDF equation backed by valid active code.

---

## 5. Dimension 3 — Counterfactual Replay Barrier (`None` / `Cache/Scorer` / `Script Crash` / `Retrain/Data`)

Dimension 3 classifies whether an independent third-party auditor—operating strictly under a **1-commodity-GPU (16–24 GB VRAM), $\le 2$-hour wall-clock budget using ONLY publicly released code, checkpoints, and datasets**—can apply a minimal spec-faithful patch for the identified divergence and directly measure the resulting $\Delta$-Table 1 shift.

Apply the four mutually exclusive labels using the following **strict precedence order**:

1. **`Script Crash`:** A documented primary training, evaluation, or experiment reproduction script raises an unhandled runtime exception (`AttributeError`, `KeyError`, `ImportError`, `TypeError`) out-of-the-box on the pinned commit before completing the target evaluation.
2. **`Retrain/Data`:** Re-measuring the patched Table-1 cell cannot complete within the 1-GPU / 2-hour bundled-asset budget because it requires multi-GPU or multi-hour pretraining/retraining from scratch, unreleased model checkpoints/extracted circuits, or unbundled/externally gated benchmark datasets.
3. **`Cache/Scorer`:** Retraining is unnecessary, and measuring the patched metric shift would complete in `< 1 minute` if the authors had archived frozen per-sample/per-view predictions, evaluation index caches, or full dataset splits, rather than omitting them.
4. **`None`:** End-to-end patched counterfactual replay of the affected experiment or benchmark fits cleanly within 1 commodity GPU and $\le 2$ hours using only released code and bundled/publicly downloadable assets (including zero-GPU CPU counterfactuals).

---

## 6. Three-Level Evidentiary Separation Standard

Every evidence packet strictly separates three evidentiary claims so unmeasured downstream table impacts are never conflated with proven code defects:

1. **(a) Deterministic Code Breach:** What the pinned active code literally computes or executes versus the verbatim manuscript obligation.
2. **(b) Measured Invariant / Sensitivity Witness:** Deterministic numerical, tensor-shape, gradient, exception, or object-identity outputs measured directly by running the unmodified author functions on CPU/container inputs.
3. **(c) Counterfactual Table-1 Status:** Explicit classification under the 1-GPU / 2-hour bundled-asset budget, stating whether $\Delta$-Table 1 is directly measurable (`None`) or blocked (`Cache/Scorer`, `Script Crash`, `Retrain/Data`).

---

## 7. Independent Rater Scoring Schema

Independent human raters record four fields per case (`C-01`–`C-20`) in the rating sheet:

| Field | Allowed Values | Definition |
| :--- | :--- | :--- |
| `active_breach_confirmed` | `Yes`, `No`, `Disputed` | Does the evidence verify an active-path discrepancy (forward code discrepancy or reverse manuscript drift) after ruling out innocent explanations? |
| `forward_fidelity` | `Major`, `Moderate`, `Minor`, `Conforming` | Dimension 1 verdict following Section 3 (4-tier scale). |
| `reverse_drift` | `Yes`, `No` | Dimension 2 verdict following Section 4. |
| `replay_barrier` | `None`, `Cache/Scorer`, `Script Crash`, `Retrain/Data` | Dimension 3 verdict under the 1-GPU / 2-hour bundled-asset budget following Section 5. |
