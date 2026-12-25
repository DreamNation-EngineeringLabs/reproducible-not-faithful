# Evidence Packet: C-14 — Echo learning enables biologically plausible temporal credit assignment

## Artifact Metadata
- **Case ID:** `C-14`
- **Venue:** NeurIPS 2026
- **Source ID:** `arXiv:2612.01652` (Audited arXiv Version: `2612.01652v1`; Latest as of 2026-12-18: `2612.01652v1`)
- **Paper URL:** `https://arxiv.org/abs/2612.01652v1`
- **PDF URL:** `https://arxiv.org/pdf/2612.01652v1.pdf`
- **Audited PDF SHA-256:** `cf1995592bb6f1cbd747e82adf44ca4faaedd7e8e40052956745e33150616a2a` (`27` pages, `1792521` bytes)
- **GitHub Repository:** `asedauphin/echo_learning`
- **Pinned Commit SHA:** `0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2`
- **Pinned Snapshot URL:** `https://github.com/asedauphin/echo_learning/tree/0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2`
- **Operational Pre-Status:** Post-cutoff stratum (`stratum = post_cutoff_2026`, outside the earlier `RECLAIM` NeurIPS 2025 pool).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Major Forward Violation`
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Retrain/Data`
- **Structural Modes:** `Mode B (Ghost/Disabled Mechanism) + Mode C (Evaluation Leakage / Broken Control)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `cf1995592bb6f1cbd747e82adf44ca4faaedd7e8e40052956745e33150616a2a` (`2612.01652v1`, `27` pages)

- **O1 (Local Trainable Parameter Set $\theta = \{W, b\}$ with No Model Parameter $\beta$):**
  - **Location:** Section 3.1 (Equation 6) and Section 3.2 (*Spatio-temporal sum-separability*, Definition 1), PDF **p. 4–5**.
  - **Verbatim Quote (Sec. 3.1, Eq. 6):**
    > "where $u_k$ is the input at channel $k$, $x_i$ the activity of neuron $i$, $v_i$ its conjugate momentum, $B_{ik}$ the input weight from channel $k$ to neuron $i$, $\rho = \tanh$ a saturating nonlinearity, and $\theta = \{W, b\}$ the trainable parameters with symmetric recurrent connectivity ($W = W^\top$)."
  - **Note:** Section 3.1 Eq. (6) and Section 3.2 Definition 1 contain **no** model parameter $\beta$; the inverse-temperature scalar `self.beta` (initialized to `0.05` in the Copy-Paste repo config) is introduced solely in code and never disclosed as a trainable parameter.

- **O2 (Held-Out Evaluation Split Separation Across Temporal Benchmarks):**
  - **Location:** Section 4.1 (*Cosine-similarity analysis*, Table 1, Figure 1), PDF **p. 8**.
  - **Verbatim Quote (p. 8):**
    > "Cosine-similarity analysis confirms that HEL computes the exact BPTT gradient direction throughout training, whereas e-prop and truncated BPTT show only partial overlap (Fig. 1); this correspondence directly explains the performance gap in Table 1 and provides empirical validation of Theorem 1."

- **O3 (Recurrent Weight Initialization Spectrum $[0.5, 1.0]$ and Partial-Overlap `e-prop` Baseline):**
  - **Location:** Appendix F.1 (*Experimental details* — *Heidelberg Digits*), PDF **p. 26**; Table 1 / Figure 1, PDF **p. 8**.
  - **Verbatim Quote (p. 26, Appendix F.1, Heidelberg Digits subsection):**
    > "Recurrent weights were initialized as positive semi-definite matrices with eigenvalues uniformly sampled from $[0.5, 1.0]$. Biases were initialized to zero."
  - **Scope Note:** Appendix F.1 states the $[0.5, 1.0]$ spectrum explicitly under Heidelberg Digits rather than repeating it under Copy-Paste; our Copy-Paste counterfactual extends this specification to Copy-Paste, matching the shared `hopfield.py:35-37` defaults (`w_init_min=0.5, w_init_max=1.0`).

## 2. Pinned Code Coordinates

- **F1 (`hel/train.py` Optimizes Every Equinox Array Leaf Including Undisclosed Global Scalar `self.beta`, Breaking Local Parameter Specification $\theta = \{W, b\}$):**
  - **Pinned Permalink:** [`hel/train.py#L129-L144`](https://github.com/asedauphin/echo_learning/blob/0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2/hel/train.py#L129-L144), [`hel/train.py#L180-L189`](https://github.com/asedauphin/echo_learning/blob/0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2/hel/train.py#L180-L189), and [`hel/models/hopfield.py#L37-L44`](https://github.com/asedauphin/echo_learning/blob/0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2/hel/models/hopfield.py#L37-L44)
  - **Symbol & Line Range:** `hel/models/hopfield.py:40` stores `self.beta = jnp.array([beta_value], dtype=dtype)` as a JAX `jnp.ndarray` leaf on `RNNSingleLayer` (note `self.dt` at line 22 is marked `eqx.field(static=True)`). Meanwhile `hel/train.py:130` sets `filter_spec = jax.tree_util.tree_map(lambda _: True, model)` and `opt.init(eqx.filter(model, eqx.is_array))` (line 144), causing every `make_step` call (lines 180–189) to compute global non-local gradients through `self.beta` and update `model.rnn.beta` alongside weights.
```python
# hel/train.py:129-131, 144
    filter_spec = jax.tree_util.tree_map(lambda _: True, model)
...
    opt_state = opt.init(eqx.filter(model, eqx.is_array))
```
```python
# hel/models/hopfield.py:37-44
        self.W = positive_semidefinite_init(w_init_min, w_init_max)(W_key, (N, N), dtype)
        self.b = jnp.zeros((N,), dtype=dtype)
        self.alpha = jr.uniform(alpha_key, shape=(N,), dtype=dtype, minval=0.0, maxval=1.0)
        self.beta = jnp.array([beta_value], dtype=dtype)
        self.dt = jnp.array([dt], dtype=dtype)
        self.epsilon = epsilon
```

- **F2 (`val_dl` and `test_dl` Alias the Identical Test Split `test_ds` on Heidelberg Digits — Print-Only Logging Risk):**
  - **Pinned Permalink:** [`common/data/hd.py#L237-L250`](https://github.com/asedauphin/echo_learning/blob/0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2/common/data/hd.py#L237-L250) and [`hel/train.py#L205-L219`](https://github.com/asedauphin/echo_learning/blob/0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2/hel/train.py#L205-L219)
  - **Symbol & Line Range:** `common/data/hd.py:237` creates a single `test_ds = SHD_MelDataset(data_cfg.root, is_train=False, ...)` and wraps that identical dataset object in both `val_dl` (lines 244–246) and `test_dl` (lines 247–249). Note: in `hel/train.py:164,205-219`, `val_metric` is print-only (checkpoints save at fixed epochs `0`, `N/2`, `N-1`, not by best `val_metric`), so `C-14`'s Major grade is anchored strictly on Criterion M1 (`F1` + `F3`) rather than M2.
```python
# common/data/hd.py:237, 244-249
    test_ds = SHD_MelDataset(data_cfg.root, is_train=False, ...)
    ...
    val_dl = DataLoader(test_ds, batch_size=train_cfg.batch_size, shuffle=False, ...)
    test_dl = DataLoader(test_ds, batch_size=train_cfg.batch_size, shuffle=False, ...)
```

- **F3 (`W^T W` Initialization Yields Eigenvalues Orders of Magnitude Above `[0.5, 1.0]`, and `e-prop` Implementation Is Non-Local & Double-Counts $\partial_W$):**
  - **Pinned Permalink:** [`hel/models/utils.py#L5-L15`](https://github.com/asedauphin/echo_learning/blob/0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2/hel/models/utils.py#L5-L15) and [`hel/models/leapfrog_dynamics.py#L88-L119`](https://github.com/asedauphin/echo_learning/blob/0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2/hel/models/leapfrog_dynamics.py#L88-L119)
  - **Symbol & Line Range:** `positive_semidefinite_init` (`hel/models/utils.py:12-13`) forms `W_temp.T @ W_temp` from `Uniform(0.5, 1.0)` entries rather than sampling eigenvalues in `[0.5, 1.0]`, inflating initial $\lambda_{\max}$ to `2289.03` (`N=64`) and `9224.49` (`N=128`) vs. Appendix F.1's `[0.5, 1.0]`. Furthermore, `apply_rnn_leapfrog_eprop` (`hel/models/leapfrog_dynamics.py:88-119`) differentiates through the full dense off-diagonal `W` (violating neuron-local eligibility traces), double-counts $\partial_W$ (`~2x` norm vs. BPTT), drops input/bias Jacobians, and lags the recurrent Jacobian by a half-step — yielding `0.999803` cosine direction on small-$\Delta t^2 \beta \|W\|$ synthetic inputs (`W * 0.01, T = 10`) while diverging sharply at large HD-scale `W` (`cos ≈ -0.055`).
```python
# hel/models/utils.py:12-13
        W_temp = jr.uniform(key, shape, dtype=dtype, minval=w_init_min, maxval=w_init_max)
        return W_temp.T @ W_temp
```

## 3. Active Execution-Path Trace
1. Documented `scripts/fig1_train.sh` and `scripts/appendix_hel_grid.sh` invoke `hel/train.py` (`--dataset hd-mel` or `--dataset copy`, `--training_algo HEL | BPTT | EPROP`).
2. `hel/train.py:130, 144, 180` builds an unconstrained `True` Equinox `filter_spec` over all array leaves and steps `self.beta` (`hopfield.py:40`) alongside `W, b` (`F1`), while `get_hd_mel_loaders` (`common/data/hd.py:237-250`) supplies the identical `test_ds` for both `val_dl` and `test_dl` (`F2`).
3. `HopfieldLayer.__init__` (`hopfield.py:37`) calls `positive_semidefinite_init` (`utils.py:12-13`), and `HopfieldLayer.__call__` (`hopfield.py:55-56`) dispatches `"EPROP"` directly to `apply_rnn_leapfrog_eprop` (`leapfrog_dynamics.py:88-119`) (`F3`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Optimizing an undisclosed global inverse-temperature scalar `self.beta` (`jnp.array([beta_value])`, absent from Def. 1's $\theta = \{W, b\}$) is not mathematically equivalent to fixed $\beta$ under spatio-temporal locality, because `self.beta` multiplies all synaptic interactions globally across every neuron (`beta_grad_norm = 2.2e-05` in the synthetic witness; under the shipped warmup-from-zero cosine schedule `create_warmup_cosine_schedule` matching HD's `max_lr=0.1, warmup_fraction=0.1, b2=0.99, total_steps=1600, warmup_steps=160`, step 1 at `lr=0.0` leaves `beta=1.0`, and step 2 at `lr=0.000625` shifts `beta` to `0.999375`).
2. **Appendix / Footnote / Config Disclosure:** Neither Def. 1 nor Appendix F.1 discloses introducing or optimizing `beta`, using `W_temp.T @ W_temp` instead of eigenvalues in `[0.5, 1.0]` (explicitly stated for Heidelberg Digits), or aliasing `val_dl` to `test_ds`.
3. **Wrapper / Helper-Only Misuse:** All findings trigger directly from the documented primary launcher `scripts/fig1_train.sh` -> `hel/train.py`.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `hel/train.py#L130,L144` optimizes all Equinox array leaves including the undisclosed global scalar `self.beta` (`hopfield.py#L40`, absent from Definition 1's $\theta = \{W, b\}$) (Criterion M1).
  - `common/data/hd.py#L237-L250` aliases `val_dl` and `test_dl` to the same `test_ds` split (print-only `val_metric` in `hel/train.py:164,205-219`; hygiene risk noted alongside M1).
  - `hel/models/utils.py#L12-L13` constructs `W_temp.T @ W_temp` rather than `[0.5, 1.0]` eigenvalues, and `apply_rnn_leapfrog_eprop` is a broken non-local implementation (dense off-diagonal `W`, double-counted $\partial_W$, half-step lag) rather than local e-prop.
- **(b) Measured Invariant / Sensitivity Witness (`witnesses/C-14/witness_output.json`):**
  - Running two consecutive steps with the shipped warmup-cosine schedule (`common/schedule.py`, `hel/train.py:137-143`, `configs/fig1/hel-RNN-hd-mel.yaml`: `max_lr=0.1`, `warmup_fraction=0.1`, `min_lr_coeff=0.02`, `b2=0.99`, HD `total_steps=1600`, `warmup_steps=160`) yields non-zero gradient `beta_grad_norm = 2.2e-05` at step 1 while `lr=0.0` keeps `model.rnn.beta = 1.0`, then shifts `model.rnn.beta` from **`1.0` -> `0.999375`** at step 2 (`lr=0.000625`), confirming `filter_spec` leaves global scalar `self.beta` trainable (`all_true_filter_spec_in_train = true`).
  - Measuring eigenvalues of `positive_semidefinite_init(0.5, 1.0)` yields initial $\lambda_{\max} = \mathbf{2289.03}$ at `N=64` and **`9224.49`** at `N=128` (vs. stated `[0.5, 1.0]`).
  - Measuring cosine similarity between `apply_rnn_leapfrog_eprop` and `apply_rnn_leapfrog_bptt` on the small-scale CPU witness (`W * 0.01, T = 10`) yields **`0.999803`** (due to small $\Delta t^2 \beta \|W\|$, hiding the `~2x` $\partial_W$ double-count and diverging to `cos ≈ -0.055` at HD-scale `W`).
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Retrain/Data` (Heidelberg Digits only).** The Heidelberg Digits (`hd_audio`) dataset is not bundled in the repository and requires external download, placing `C-14` under `Retrain/Data` for HD. For synthetic Copy-Paste, a single patched run averages ~24 min on an NVIDIA L4 (fitting inside the 1-GPU / 2-hour budget). Outside the offline CPU-only Docker suite, an external 5-seed 2×2 NVIDIA L4 GPU counterfactual (`7.9790` GPU-h, `20/20` runs clean, `counterfactuals/C-14/results.json`) extends App. F.1's HD `[0.5, 1.0]` eigenvalue spec to Copy-Paste (matching shared `hopfield.py:35-37` defaults) and toggles freezing the undisclosed scalar `self.beta` at its config init (`0.05`). Unmodified `original` averages `86.02% ± 19.71% SD` because seed 1 collapses to `50.77%` (`beta=0.1246`; 4 non-collapsed seeds match published Table 1: `94.84 ± 0.22%` vs. `94.87 ± 0.27%` s.e.m., and L4 / JAX `0.6.2` vs. authors' RTX Pro 6000 / A100 differences are not ruled out; ten further seed-1 runs in `counterfactuals/C-14/seed1_diag.json` (`1.71` GPU-h) and `counterfactuals/C-14/seed1_same_init.json` (`2.61` GPU-h) show exact repeats on L4 `float32` (`0.5077` three times, `beta=0.1246`), collapse in one of three A100-40GB `float32` runs (`0.5043`, `0.9475`, `0.9502`), `0.9780` twice under unmodified `precision: float64` on A100-40GB (`beta=0.0751`, with different initial draws from the same key), and collapse of `float64` arithmetic started from the `float32` initial weights (`0.5350`; `0.4950` with `W^T W` recomputed in `float64`), so `float32` rounding does not explain the collapse; computed in `float64` from the `float32` draws, `W^T W` has $\kappa$ between $8.5 \times 10^7$ and $1.4 \times 10^9$ at seeds 0 to 4 and $9.9 \times 10^8$ at seed 1). Freezing `beta` within the 2×2 factorial (`both_fixed` `94.38%` vs. `eig_init` `95.94%`) drops accuracy **`-1.56 pp`** (95% paired $t$-CI `[-1.95, -1.16] pp`, $t=-10.86$, `5/5` seeds), whereas all three contrasts directly against unmodified `original` cross zero (wide CIs from seed-1 collapse; `1/5` vs. `0/5` collapse is Fisher $p=1.0$). Fair reading: `both_fixed` (`94.38 ± 0.18%` s.e.m.) stays within `0.49 pp` of published `94.87 ± 0.27%`, so *Echo Learning*'s core empirical result largely survives (doubling the gap to BPTT from `-0.50` to `-0.99 pp` while preserving the `17–23 pp` margin over Eprop/Truncated).
