# Evidence Packet: C-12 — Locally Optimal Private Sampling: Beyond the Global Minimax

## Artifact Metadata
- **Case ID:** `C-12`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2510.09485` (Audited arXiv Version: `2510.09485v1`; Latest as of 2026-12-18: `2510.09485v1`)
- **Paper URL:** `https://arxiv.org/abs/2510.09485v1`
- **PDF URL:** `https://arxiv.org/pdf/2510.09485v1.pdf`
- **Audited PDF SHA-256:** `8dc1f382a7cedb5a0a5433995ee275fff335984b071ba860147fa603a2236797` (`44` pages, `1042029` bytes)
- **GitHub Repository:** `hradghoukasian/private_sampling`
- **Pinned Commit SHA:** `51748b906b9e2a589155242eb1796908f9ca236b`
- **Pinned Snapshot URL:** `https://github.com/hradghoukasian/private_sampling/tree/51748b906b9e2a589155242eb1796908f9ca236b`
- **Operational Pre-Status:** RECLAIM `eval_100` pool member (`4/4` autonomous RECLAIM runs graded `reproduced`, best score `10`, `retrain` tier, `0.0` H100h); local in-audit CPU replay marked `True` (`plotting.plot_finite_pure` runs in `1.07 s` and clean-room 1D/2D Laplace mechanism wins `36/36` trials, while 2 documented 1D Laplace scripts crash out-of-the-box).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Minor Configuration Drift`
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `None` *(reconciled from pre-consensus `Script Crash` after native SciPy 1.11.4 check)*
- **Structural Modes:** `Configuration Default Drift (core mechanism formulas conforming; older-SciPy API bit-rot reconciled to None in Dim. 3)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `8dc1f382a7cedb5a0a5433995ee275fff335984b071ba860147fa603a2236797` (`2510.09485v1`, `44` pages)

- **O1 (1D Laplace Mixture Experiments with Scale Parameter $b = 1$):**
  - **Location:** Section 6 (*Experiments*), PDF **p. 9**; Appendix E.7, PDF **p. 42**; Appendix F.3, PDF **p. 43**.
  - **Verbatim Quote (p. 9):**
    > "components with scale parameter $b = 1$; the complete procedure for generating these distributions is Appendix E.7."
  - **Verbatim Quote (p. 43, Appendix F.3):**
    > "`python -m experiments.exp_1DLaplaceMix_pure --eps 0.1 --scale 1 --seed 1`"

- **O2 (Squared Hellinger Divergence $f(t) = (\sqrt{t} - 1)^2$ / $\frac{1}{2}(\sqrt{p}-\sqrt{q})^2$):**
  - **Location:** Section 3, PDF **p. 5**; Appendix B.1, PDF **p. 15**.
  - **Verbatim Quote (p. 15):**
    > "squared Hellinger distance ($f(t) = (\sqrt{t}-1)^2$)"

## 2. Pinned Code Coordinates

- **F1 (Two Documented 1D Laplace Mixture Scripts Crash Out-of-the-Box with `scipy.integrate._quadpack` `TypeError`):**
  - **Pinned Permalink:** [`experiments/exp_1DLaplaceMix_pure.py#L37-L45`](https://github.com/hradghoukasian/private_sampling/blob/51748b906b9e2a589155242eb1796908f9ca236b/experiments/exp_1DLaplaceMix_pure.py#L37-L45), [`experiments/exp_1DLaplaceMix_GLDP.py#L37-L45`](https://github.com/hradghoukasian/private_sampling/blob/51748b906b9e2a589155242eb1796908f9ca236b/experiments/exp_1DLaplaceMix_GLDP.py#L37-L45), and [`utils/div.py#L6-L15`](https://github.com/hradghoukasian/private_sampling/blob/51748b906b9e2a589155242eb1796908f9ca236b/utils/div.py#L6-L15)
  - **Symbol & Line Range:** Running `python -m experiments.exp_1DLaplaceMix_pure` or `python -m experiments.exp_1DLaplaceMix_GLDP` passes `ContinuousMeasure` densities returning 1-element NumPy arrays into `scipy.integrate.nquad`, raising `TypeError: only 0-dimensional arrays can be converted to Python scalars` in `_quadpack._qagie`.
```python
# utils/div.py:6-14
def kl(p, q):
    epsilon = 1e-10  # Small epsilon to avoid log(0)
    def integrand(*x):
        p_val = p._density_packed(*x)
        q_val = q._density_packed(*x)
        p_val = np.maximum(p_val, epsilon)
        q_val = np.maximum(q_val, epsilon)
        return p_val * (np.log(p_val) - np.log(q_val))
    return nquad(integrand, p.ranges)[0]
```

- **F2 (Two Script Parameter / Normalization Drifts: `scale = 2.0` Default vs. $b = 1$, and `0.5x` `hellinger` / `hellinger_f` Scaling):**
  - **Pinned Permalink:** [`experiments/exp_nDLaplaceMix_pure.py#L25-L31`](https://github.com/hradghoukasian/private_sampling/blob/51748b906b9e2a589155242eb1796908f9ca236b/experiments/exp_nDLaplaceMix_pure.py#L25-L31), [`experiments/exp_nDLaplaceMix_pure.py#L97`](https://github.com/hradghoukasian/private_sampling/blob/51748b906b9e2a589155242eb1796908f9ca236b/experiments/exp_nDLaplaceMix_pure.py#L97), and [`utils/div.py#L27-L39`](https://github.com/hradghoukasian/private_sampling/blob/51748b906b9e2a589155242eb1796908f9ca236b/utils/div.py#L27-L39)
  - **Symbol & Line Range:** `experiments/exp_nDLaplaceMix_pure.py:31, 97` defaults `--scale 2.0` (while Appendix E.7 p. 42 specifies $b = 1$ for the 2D Laplace mixture and Appendix F.3 p. 44 omits `--scale` for nD runs; note that the 1D scripts `exp_1DLaplaceMix_pure.py:80` and `exp_1DLaplaceMix_GLDP.py:72` override their function signature default `scale=2` with `argparse` `default=1` and Appendix F.3 passes `--scale 1`). Separately, `utils/div.py:27-30, 38-39` divides `hellinger` by `2` and defines `hellinger_f(x) = 1 - np.sqrt(x)` (`0.5x` Appendix B.1's $f(t) = (\sqrt{t}-1)^2$ on normalized densities).
```python
# experiments/exp_nDLaplaceMix_pure.py:92-98
    parser = ArgumentParser()
    parser.add_argument("--eps", type=str, default="1.0")
    parser.add_argument("--dim", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--scale", type=float, default=2.0)
```
```python
# utils/div.py:27-30, 38-39
def hellinger(p, q):
    def integrand(*x):
        return (np.sqrt(p._density_packed(*x)) - np.sqrt(q._density_packed(*x)))**2
    return nquad(integrand, p.ranges)[0] / 2
...
def hellinger_f(x):
    return 1 - np.sqrt(x)
```

## 3. Active Execution-Path Trace
1. `README.md` documents running `experiments/exp_1DLaplaceMix_pure.py`, `experiments/exp_1DLaplaceMix_GLDP.py`, and `experiments/exp_nDLaplaceMix_pure.py`.
2. Executing `python -m experiments.exp_1DLaplaceMix_pure` or `exp_1DLaplaceMix_GLDP` invokes `kl`/`tv`/`hellinger` (`utils/div.py:6-30`) over unbounded `[[-np.inf, np.inf]]` `ContinuousMeasure` objects, triggering `scipy.integrate._quadpack` `TypeError` (`F1`).
3. Running `python -m experiments.exp_nDLaplaceMix_pure` executes with default `--scale 2.0` (`F2`), and all divergence computations call `utils/div.py:hellinger` (`F2`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Scaling the squared Hellinger $f(t)$ by `0.5` is a standard comparison-preserving convention that keeps all local-vs-global ordering invariants intact (`36/36` Laplace trials won cleanly), so it qualifies for the benign constant-factor exclusion in `CODEBOOK.md` Section 2. The `_quadpack` `TypeError` is a SciPy `>= 1.14` API incompatibility crash on 1-element array returns from `_density_packed`, reconciled to Dimension 3 `None` after verifying unmodified execution under SciPy `1.11.4`. Only the shipped 2D CLI default `scale = 2.0` vs. Appendix E.7 $b = 1$ remains as a forward discrepancy, placing `C-12` in `Minor Configuration Drift`.
2. **Appendix / Footnote / Config Disclosure:** Appendix E.7 states $b = 1$ and Appendix B.1 writes $f(t) = (\sqrt{t}-1)^2$ without noting the `0.5x` normalization or `scale=2.0` default.
3. **Wrapper / Helper-Only Misuse:** `experiments/exp_1DLaplaceMix_pure.py` and `exp_1DLaplaceMix_GLDP.py` are top-level CLI scripts documented in Appendix F.3.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `experiments.exp_1DLaplaceMix_pure` and `experiments.exp_1DLaplaceMix_GLDP` crash out-of-the-box with `scipy.integrate._quadpack` `TypeError: only 0-dimensional arrays can be converted to Python scalars`.
  - `exp_nDLaplaceMix_pure.py` defaults `scale = 2.0` vs. Appendix E.7 $b = 1$, and `utils/div.py:30, 39` scales Hellinger divergence by `0.5` relative to Appendix B.1.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Core clean-room mechanism invariants pass across `36/36` 1D/2D Laplace trials (when shimming `nquad` to return Python scalars), and `plotting.plot_finite_pure` executes in `1.07 s`.
  - Direct execution of `python -m experiments.exp_1DLaplaceMix_pure` and `exp_1DLaplaceMix_GLDP` exits with `rc = 1` (`TypeError` in `_quadpack._qagie`).
  - `utils/div.py::hellinger_f(x)` evaluates to exactly `0.5000x` of Appendix B.1's $f(t) = (\sqrt{t}-1)^2$ (on normalized densities where $\int q = \int p = 1$).
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `None` (reconciled).** Under modern Python 3.12 / SciPy 1.15.2, two documented 1D Laplace scripts raise a `_quadpack` `TypeError`; however, re-running unmodified `utils/measure.py` and `utils/div.py` inside `python:3.10-slim` (`Python 3.10.22 / NumPy 1.24.4 / SciPy 1.11.4`) succeeds with zero warnings (`kl = 0.12015907`, `tv = 0.22512995`, `hellinger = 0.03148913`), confirming API bit-rot rather than a source defect while finite-space plotting runs in `1.07 s`. Separately, automated runs in `data/reclaim_runs_s1.json` executed the finite-space closed-form scripts (`plotting/plot_finite_pure.py`, `plot_finite_GLDP.py`) rather than the continuous 1D Laplace mixture scripts (see `data/reclaim_crash_reconciliation.json`).
