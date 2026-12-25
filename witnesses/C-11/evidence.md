# Evidence Packet: C-11 — Robust Distributed Estimation: Extending Gossip Algorithms to Ranking and Trimmed Means

## Artifact Metadata
- **Case ID:** `C-11`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2505.17836` (Audited arXiv Version: `2505.17836v8`; Latest as of 2026-12-18: `2505.17836v8`)
- **Paper URL:** `https://arxiv.org/abs/2505.17836v8`
- **PDF URL:** `https://arxiv.org/pdf/2505.17836v8.pdf`
- **Audited PDF SHA-256:** `2df4f018935e68b423d54dfa747fb3debb7ee2df0a336211e22adde276418d00` (`30` pages, `1680322` bytes)
- **GitHub Repository:** `anna-vanelst/robust-gossip`
- **Pinned Commit SHA:** `474023f6335861fa254c77845dd02cc73be781ba`
- **Pinned Snapshot URL:** `https://github.com/anna-vanelst/robust-gossip/tree/474023f6335861fa254c77845dd02cc73be781ba`
- **Operational Pre-Status:** RECLAIM `eval_100` pool member (`0/4` autonomous RECLAIM runs graded `reproduced`, best verdict `partial` [score `6`], `retrain` tier, `0.0` H100h); local in-audit CPU replay marked `True` (`run_experiments.py --exp_name exp4` runs in `5.78 s`, GoRank error `0.038` vs. baseline `0.215`).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Minor Configuration Drift` *(post-feedback downgrade from `Moderate Forward Drift` on 2026-12-25; see note below)*
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `None`
- **Structural Modes:** *(Minor parameter/logging/documentation drift only)*
<!-- CLASSIFICATION_END -->

> **Post-Feedback Correction (2026-12-25):** Following pre-posting author outreach, Anna Van Elst clarified all three items and pushed cleanup commit [`0dafb64`](https://github.com/anna-vanelst/robust-gossip/commit/0dafb64272063e63aa88eb5f2a84d975fd69c411). Independent verification against commit `474023f` and `arXiv:2505.17836v8` confirmed two inaccuracies in our earlier packet: (1) `exp14` loads `data/graph_0.pkl` (`105` nodes) and overwrites `n = len(data)`, ignoring `n: 100` and `graph: 2D Grid` in `configs/exp14.yaml`; and (2) `MeanEstimate.update_mean` keeps the synchronous Algorithm 2 iterates `Z(t)` and final iterate exact, with the in-place write to `self.historical_z[t - 1]` affecting only post-hoc logged intermediate states (`t < T - 1`) in `run_experiments.py:155-158`. In addition, at the paper's actual scale (`n = 500, k = 4, seed = 42`), `p = 0.4` yields `c = 3.3104e-4`, matching Section 3.2's reported `c = 3.31e-4` (whereas `p = 0.2` yields `1.4762e-4`), confirming `p = 0.2` is a manuscript parameter typo. Accordingly, `C-11` was downgraded from `Moderate` to `Minor` and the conflated `C-11` CPU ablation was retired.

## 1. Manuscript Obligation
- Audited PDF SHA-256: `2df4f018935e68b423d54dfa747fb3debb7ee2df0a336211e22adde276418d00` (`2505.17836v8`, `30` pages)

- **O1 (Watts–Strogatz Random Graph Rewiring Probability $p = 0.2$):**
  - **Location:** Section 3.2 (*Numerical Experiments for GoRank*), PDF **p. 6**; Appendix K, PDF **p. 29**.
  - **Verbatim Quote (p. 6):**
    > "and the Watts–Strogatz network ($c = 3.31 \times 10^{-4}$), a randomized graph with average degree $k = 4$ and rewiring probability $p = 0.2$, offering intermediate connectivity between the complete and grid graphs."

- **O2 (Basel Real-World Sensor Dataset Size $n = 105$):**
  - **Location:** Section 4.3 (*Numerical Experiments for GoTrim*), PDF **p. 9**.
  - **Verbatim Quote (p. 9):**
    > "Experiment (c) uses the Basel Luftklima dataset, corrupted with shift $s = 100$. This dataset includes temperature measurements from $n = 105$ sensors across Basel."

- **O3 (Synchronous $t - 1$ Gossip State Update in Algorithm 2 GoTrim):**
  - **Location:** Section 2, PDF **p. 3**; Section 4.2, Algorithm 2 (*GoTrim*), PDF **p. 8**.
  - **Verbatim Quote (p. 3):**
    > "We focus on the synchronous gossip setting, where nodes have access to a global clock and synchronize their updates [5, 10, 13]."
  - **Verbatim Quote (p. 8):**
    > "$Z_k(t) = Z_k(t - 1) + \delta_k(t) \cdot X_k$, where $\delta_k(t) = W_k(t) - W_k(t - 1)$."

## 2. Pinned Code Coordinates

- **F1 (`src/graph.py::generate_graph` Uses `p = 0.4` vs. Section 3.2 Text `p = 0.2` — Manuscript Typo):**
  - **Pinned Permalink:** [`src/graph.py#L6-L13`](https://github.com/anna-vanelst/robust-gossip/blob/474023f6335861fa254c77845dd02cc73be781ba/src/graph.py#L6-L13)
  - **Symbol & Line Range:** `generate_graph` (`src/graph.py:9-12`) hardcodes `p = 0.4 # Rewiring probability` (unchanged since initial commit `b665907`). At `n = 500, k = 4, seed = 42`, `p = 0.4` produces `c = 3.3104e-4`, matching Section 3.2's printed `c = 3.31e-4` (whereas `p = 0.2` produces `1.4762e-4`).
```python
# src/graph.py:9-12
    elif type == "Watts-Strogatz":
        k = 4  # Average degree for Watts-Strogatz
        p = 0.4  # Rewiring probability
        G = nx.watts_strogatz_graph(n, k, p, seed=seed)
```

- **F2 (Non-Executed Stale Config/Doc Text on Basel Experiment — `exp14` Actually Runs `n = 105`):**
  - **Pinned Permalink:** [`configs/exp14.yaml#L9-L15`](https://github.com/anna-vanelst/robust-gossip/blob/474023f6335861fa254c77845dd02cc73be781ba/configs/exp14.yaml#L9-L15)
  - **Symbol & Line Range:** `configs/exp14.yaml:10-11` contains leftover template fields `n: 100` and `graph: 2D Grid`, while pinned `README.md:66` (and Appendix G.2) cites stale text `"99 Meteoblue sensors"`. At runtime, `run_experiments.py:45-56` loads `data/graph_0.pkl` (which has **105 nodes, 569 edges**), sets `graph_init = True` (skipping `generate_graph` at line 95), and overwrites `n = len(data) = 105` — matching Section 4.3. *(Cleaned up in commit `0dafb64`.)*
```yaml
# configs/exp14.yaml:9-15 (unused template fields overwritten at runtime)
data:
  type: real
  n: 100
  treshold: 0
  eps: 0.1
  outlier: 100
```

- **F3 (`MeanEstimate.update_mean` Overwrites `self.historical_z[t - 1]` In-Place — Post-Hoc Logging Only):**
  - **Pinned Permalink:** [`src/trim.py#L19-L36`](https://github.com/anna-vanelst/robust-gossip/blob/474023f6335861fa254c77845dd02cc73be781ba/src/trim.py#L19-L36)
  - **Symbol & Line Range:** `MeanEstimate.update_mean` (`src/trim.py:27`) overwrites `self.historical_z[t - 1]` before copying and averaging nodes `i, j` into `self.historical_z[t]`. Because step `t + 1` reads only `self.historical_z[t]` (never `t - 1`), the algorithm's **synchronous dynamics, iterates `Z(t)`, and final iterate are completely unaffected**. The overwrite affects only post-hoc trajectory logging in `run_experiments.py:155-158` for `t < horizon - 1` (plotted by `plot/plot_trim.py`). *(Fixed with a temporary buffer in commit `0dafb64`.)*
```python
# src/trim.py:25-36
        # update z estimate of all nodes
        delta = self.historical_w[t] - self.historical_w[t - 1]
        self.historical_z[t - 1] = self.historical_z[t - 1] + delta * self.data

        # update z estimate for nodes i, j
        self.historical_z[t] = self.historical_z[t - 1].copy()
        self.historical_z[t][i] = (
            self.historical_z[t - 1][i] + self.historical_z[t - 1][j]
        ) / 2
```

## 3. Active Execution-Path Trace
1. For synthetic Watts–Strogatz experiments (e.g., `run_experiments.py --exp_name exp5`), `run_experiments.py:95` calls `generate_graph(n=500, type="Watts-Strogatz", seed=42)` using `p = 0.4` (`F1`), yielding `c = 3.3104e-4` matching Section 3.2.
2. For the real Basel experiment (`run_experiments.py --exp_name exp14`), `run_experiments.py:45-56` checks `data.type == "real"`, loads `data/graph_0.pkl` (`105` nodes, `569` edges), sets `graph_init = True` (so `generate_graph` is skipped), and overwrites `n = len(data) = 105` (`F2` is non-executed template/doc text).
3. At every averaging iteration `t`, `run_experiments.py:141` calls `estimate.update_mean(t, i, j)` (`src/trim.py:19-36`), producing exact synchronous iterates in `self.historical_z[t]` while mutating the already-consumed history slot `self.historical_z[t - 1]` read post-hoc at `run_experiments.py:155-158` (`F3`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** At `n = 500, k = 4, seed = 42`, `p = 0.4` yields `c = 3.3104e-4` matching Section 3.2's reported `c = 3.31e-4`, so the paper's `p = 0.2` is a prose typo that does not mismatch the reported connectivity. In `src/trim.py:27`, the iterates `Z(t)` and final iterate are mathematically identical to an immutable-buffer implementation; only logged intermediate entries `t < horizon - 1` record the pre-averaging state `Z(t) + delta(t + 1) * X` (small mean MAE shift on `exp14` trajectories, exact `0.0` at `t = horizon - 1`).
2. **Active-Path Check:** `configs/exp14.yaml`'s `n: 100` and `graph: 2D Grid` are overwritten/ignored by `run_experiments.py:45-56` and therefore excluded from active-path breaches under `CODEBOOK.md` Section 2.1.
3. **Post-Commit Fix:** Commit `0dafb64` (2026-12-25) removed the unused `exp14.yaml` fields, updated `README.md` to `105` sensors, and switched `src/trim.py` to a temporary `z_updated` buffer.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code/Text Discrepancy (Minor):**
  - `src/graph.py:11` uses `p = 0.4` vs. Section 3.2 prose typo `p = 0.2` (reported `c = 3.31e-4` matches `p = 0.4`).
  - `src/trim.py:27` mutates the history slot `self.historical_z[t - 1]` read post-hoc by `run_experiments.py:155-158` (`t < horizon - 1`), leaving synchronous iterates `Z(t)` and the final iterate exact.
  - `configs/exp14.yaml:11` (`n: 100`, `graph: 2D Grid`) and `README.md:66`/App. G.2 (`99`) are stale non-executed config/doc text; runtime uses `data/graph_0.pkl` (`n = 105`).
- **(b) Measured Invariant / Sensitivity Witness:**
  - At `n = 500, k = 4, seed = 42`, `generate_graph` (`p = 0.4`) gives `c = 0.000331` (matching Sec. 3.2's `3.31e-4`), whereas `p = 0.2` gives `c = 0.000148`.
  - Calling `MeanEstimate.update_mean(t=1, i=0, j=1)` mutates `historical_z[0]` in-place while leaving `historical_z[1]` identical to a non-mutating reference update.
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `None`.** Graded `Minor Configuration Drift` following author clarification on 2026-12-25; the earlier coupled `C-11` CPU ablation (which mistakenly read `exp14.yaml` `n = 100` alongside `p = 0.4 -> 0.2`) was retired.
