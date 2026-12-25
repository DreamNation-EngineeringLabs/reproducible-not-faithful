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
- **Forward Code Fidelity:** `Moderate Forward Drift`
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `None`
- **Structural Modes:** `Mode A (Unstated Objectives/Config)`
<!-- CLASSIFICATION_END -->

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

- **F1 (`src/graph.py::generate_graph` Hardcodes Watts–Strogatz `p = 0.4` vs. Stated `p = 0.2`):**
  - **Pinned Permalink:** [`src/graph.py#L6-L13`](https://github.com/anna-vanelst/robust-gossip/blob/474023f6335861fa254c77845dd02cc73be781ba/src/graph.py#L6-L13)
  - **Symbol & Line Range:** `generate_graph` (`src/graph.py:9-12`) hardcodes `p = 0.4 # Rewiring probability` for `nx.watts_strogatz_graph(n, k, p, seed=seed)`.
```python
# src/graph.py:9-12
    elif type == "Watts-Strogatz":
        k = 4  # Average degree for Watts-Strogatz
        p = 0.4  # Rewiring probability
        G = nx.watts_strogatz_graph(n, k, p, seed=seed)
```

- **F2 (Three-Way Sensor Count Conflict on Basel Real-World Experiment: `configs/exp14.yaml` `n: 100` vs. `README.md` `99` vs. Paper `n = 105`):**
  - **Pinned Permalink:** [`configs/exp14.yaml#L9-L15`](https://github.com/anna-vanelst/robust-gossip/blob/474023f6335861fa254c77845dd02cc73be781ba/configs/exp14.yaml#L9-L15)
  - **Symbol & Line Range:** `configs/exp14.yaml:10-11` sets `type: real`, `n: 100`, while `README.md:66` states "99 Meteoblue sensors across the Basel region" and PDF Sec. 4.3 (p. 9) states `n = 105` sensors.
```yaml
# configs/exp14.yaml:9-15
data:
  type: real
  n: 100
  treshold: 0
  eps: 0.1
  outlier: 100
```

- **F3 (`MeanEstimate.update_mean` Mutates `self.historical_z[t - 1]` In-Place Asynchronously):**
  - **Pinned Permalink:** [`src/trim.py#L19-L36`](https://github.com/anna-vanelst/robust-gossip/blob/474023f6335861fa254c77845dd02cc73be781ba/src/trim.py#L19-L36)
  - **Symbol & Line Range:** `MeanEstimate.update_mean` (`src/trim.py:27`) overwrites `self.historical_z[t - 1]` in-place (`self.historical_z[t - 1] = self.historical_z[t - 1] + delta * self.data`) before copying and averaging nodes `i, j` into `self.historical_z[t]`, mutating the previous step's history buffer rather than leaving `t - 1` immutable.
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
1. `python run_experiments.py --exp_name exp4` (and `exp14`) loads `configs/exp*.yaml` (`F2`), calls `generate_graph(n=n, type=graph_type, seed=seed)` at `run_experiments.py:95` (`F1`), and constructs `GoRankEstimate` / `MeanEstimate` (`src/trim.py:6`).
2. At every gossip iteration `t`, `run_experiments.py:141` invokes `estimate.update_mean(t, i, j)` (`src/trim.py:19-36`), mutating `self.historical_z[t - 1]` in-place (`F3`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Rewiring probability `p = 0.4` vs. `p = 0.2` substantially increases algebraic connectivity $\lambda_2$ on `n = 500` Watts–Strogatz graphs, directly accelerating the $O(1/ct)$ gossip convergence rate in Theorem 1. Mutating `self.historical_z[t - 1]` in-place corrupts the recorded $t - 1$ trajectory history whenever inspected post-hoc or across multi-step synchronous buffers.
2. **Appendix / Footnote / Config Disclosure:** Section 3.2 (p. 6) specifies `p = 0.2` and Section 4.3 (p. 9) specifies `n = 105`; neither `p = 0.4` nor `n = 100`/`99` is disclosed in the manuscript.
3. **Wrapper / Helper-Only Misuse:** All three discrepancies occur on the primary `run_experiments.py --exp_name exp*` path.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `src/graph.py:11` hardcodes Watts–Strogatz `p = 0.4` vs. stated `p = 0.2`.
  - `configs/exp14.yaml:11` sets `n: 100` vs. `README.md:66` (`99`) and Sec. 4.3 (`n = 105`).
  - `src/trim.py:27` mutates `self.historical_z[t - 1]` in-place rather than keeping synchronous $t - 1$ state immutable.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Calling `generate_graph(500, "Watts-Strogatz")` produces spectral gap/connectivity corresponding to `p = 0.4` rather than `p = 0.2` (`c = 3.31e-4`).
  - Calling `MeanEstimate.update_mean(t, i, j)` mutates `historical_z[t - 1]` in-place whenever `delta != 0`; in-audit replay confirms `GoRank` achieves `0.038` error vs. `0.215` baseline.
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `None`.** All simulations execute on CPU in seconds; a zero-GPU paired CPU counterfactual (10 seeds) restoring `p = 0.2`, `n = 105`, and immutable `t - 1` buffering in `MeanEstimate.update_mean` is directly runnable.
