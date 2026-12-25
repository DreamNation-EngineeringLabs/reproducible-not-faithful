# Evidence Packet: C-18 — Improving Generalization of Neural Combinatorial Optimization for Vehicle Routing Problems via Test-Time Projection Learning

## Artifact Metadata
- **Case ID:** `C-18`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2506.02392` (Audited arXiv Version: `2506.02392v3`; Latest as of 2026-12-21: `2506.02392v3`)
- **Paper URL:** `https://arxiv.org/abs/2506.02392v3`
- **PDF URL:** `https://arxiv.org/pdf/2506.02392v3.pdf`
- **Audited PDF SHA-256:** `95b5bfa389e996c4543ee2cceef6d2ff5864a0d285766f4eacc3dedf77ace900` (`43` pages, `6614089` bytes)
- **GitHub Repository:** `CIAM-Group/TTPL`
- **Pinned Commit SHA:** `d9687fc310080a0dc67fe2a646440161d11ed025`
- **Pinned Snapshot URL:** `https://github.com/CIAM-Group/TTPL/tree/d9687fc310080a0dc67fe2a646440161d11ed025`
- **Operational Pre-Status:** RECLAIM public benchmark pool member (`3/4` autonomous RECLAIM runs graded `reproduced`, best verdict `reproduced`, `run` tier, `0.6302` actual H100-h [`0.2507` reproduced], `2.0156` wall-clock h, `9,490,358` tokens).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Moderate Forward Drift`
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Retrain/Data`
- **Structural Modes:** `Mode A (Unstated Objectives/Config)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `95b5bfa389e996c4543ee2cceef6d2ff5864a0d285766f4eacc3dedf77ace900` (`2506.02392v3`, `43` pages)

- **O1 (Exponential Rank-Based Parent Selection, Eq. (2)):**
  - **Location:** Section 5.1 (*Test-Time Projection Learning — Individual Generation*), Eq. (2), PDF **p. 6**.
  - **Verbatim Quote (p. 6):**
    > "In each iteration, we first randomly select a set of parent individuals from the current population based on the probability: $\text{prob}_i = \frac{1/2^{r_i}}{\sum_{j=1}^N 1/2^{r_j}}$, (2) where $r_i$ is the rank of their fitness."

- **O2 (Multi-View Decision Fusion Logit Aggregation, Eq. (3)):**
  - **Location:** Section 5.2 (*Multi-View Decision Fusion*), Eq. (3), PDF **p. 6**.
  - **Verbatim Quote (p. 6):**
    > "In particular, given a subgraph with coordinates $\mathbf{X} \in \mathbb{R}^{k \times 2}$, we generate $M$ augmented variants through geometric transformations $T_m(\mathbf{X})$ proposed in [6]. Each augmented subgraph $\mathbf{X}_m = T_m(\mathbf{X})$ is solved by the NCO model to produce logits $\mathbf{l}_m \in \mathbb{R}^K$. The final selection probability is derived by aggregating logits across all augmentations: $\mathbf{p} = \sigma\left(\sum_{m=1}^M \mathbf{l}_m\right)$, (3) where $\sigma(\cdot)$ denotes the softmax function."

## 2. Pinned Code Coordinates

- **F1 (Algorithmic Drift in Active Evolutionary Parent Selection — Shifted Harmonic vs. Exponential Rank Decay):**
  - **Pinned Permalink:** [`TTPL/llm4ad/method/eoh/population.py#L80-L86`](https://github.com/CIAM-Group/TTPL/blob/d9687fc310080a0dc67fe2a646440161d11ed025/TTPL/llm4ad/method/eoh/population.py#L80-L86)
  - **Symbol & Line Range:** `Population.selection` (`TTPL/llm4ad/method/eoh/population.py:80-86`) computes `p = [1 / (r + len(func)) for r in range(len(func))]` ($\propto \frac{1}{r_i - 1 + N}$, shifted harmonic weighting) rather than Eq. (2)'s exponential decay $\propto 1/2^{r_i}$. At the configured `pop_size = 15` (`TTPL/llm4ad/run_TTPL.py:136`), the top-to-bottom parent selection ratio drops from $2^{14} = 16{,}384\times$ to $29/15 = 1.933\times$.
```python
# TTPL/llm4ad/method/eoh/population.py:80-86
    def selection(self) -> Function:
        funcs = [f for f in self._population if not math.isinf(f.score)]
        func = sorted(funcs, key=lambda f: f.score, reverse=True)
        p = [1 / (r + len(func)) for r in range(len(func))]
        p = np.array(p)
        p = p / np.sum(p)
        return np.random.choice(func, p=p)
```

- **F2 (Positive Conformance of Core Inference MVDF Eq. (3)):**
  - **Pinned Permalink:** [`TTPL/lehd/TSP/TSPModel.py#L204-L227`](https://github.com/CIAM-Group/TTPL/blob/d9687fc310080a0dc67fe2a646440161d11ed025/TTPL/lehd/TSP/TSPModel.py#L204-L227), [`TTPL/lehd/TSP/TSPModel.py#L365-L380`](https://github.com/CIAM-Group/TTPL/blob/d9687fc310080a0dc67fe2a646440161d11ed025/TTPL/lehd/TSP/TSPModel.py#L365-L380)
  - **Symbol & Line Range:** `MVDF_POMO` generates `8` dihedral geometric views (`8 * batch`), and `TSPModel` aggregates logits via `.reshape(-1, batch_size_V, out.size(1)).sum(0)` before `F.softmax(out, dim=-1)`, matching Eq. (3).

## 3. Active Execution-Path Trace
1. `TTPL/README.md:92` documents `python llm4ad/run_TTPL.py` for discovering projection functions.
2. `TTPL/llm4ad/run_TTPL.py:132-141` configures `method = {"name": "EoH", "max_sample_nums": 2000, "max_generations": 105, "pop_size": 15, ...}` and calls `EoH.run()`.
3. During parent selection, `EoH` invokes `Population.selection` (`TTPL/llm4ad/method/eoh/population.py:80-86`), applying shifted harmonic weights `1 / (r + N)` instead of Eq. (2)'s `1 / 2^{r_i}` (`F1`).
4. At inference time (`lehd/TSP/test_tsp.py`), `MVDF=True` invokes `MVDF_POMO` and sums logits across `8` views before softmax (`F2`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Shifted harmonic weighting $\propto 1/(r_i - 1 + N)$ is fundamentally different from exponential decay $\propto 1/2^{r_i}$ (inherited from upstream `llm4ad` EoH defaults): selection pressure shifts from strongly elitist ($16{,}384\times$ top-to-bottom ratio at $N=15$; `prob_1 = 0.500015`) to nearly uniform ($1.933333\times$ top-to-bottom ratio; `prob_1 = 0.093885`), producing $L_1$ distribution distance `1.220572` at $N=15$.
2. **Appendix / Footnote / Config Disclosure:** Section 5.1 explicitly prints Eq. (2) as $1/2^{r_i}$ without disclosing the shifted harmonic substitution `1 / (r + N)`.
3. **Wrapper / Helper-Only Misuse:** `Population.selection` is called directly on the documented `python llm4ad/run_TTPL.py` evolutionary search path.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `TTPL/llm4ad/method/eoh/population.py:83` implements `p = [1 / (r + len(func)) for r in range(len(func))]` instead of Section 5.1 Eq. (2)'s exponential rank-selection probability $\propto 1/2^{r_i}$.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Calling unmodified `Population.selection()` with `pop_size = 15` (matching `run_TTPL.py:136`) yields `code_p_rank1_n15 = 0.093885` vs. `paper_eq2_p_rank1_n15 = 0.500015`, top-to-bottom ratio `1.933333` vs. `16384.0`, and $L_1$ distance `1.220572` (at `N=10`: `1.9` vs. `512.0`, $L_1 = 0.988624$).
  - Calling unmodified `MVDF_POMO` on a `(2, 5, 2)` tensor outputs shape `(16, 5, 2)` with `8` distinct geometric transforms, confirming Eq. (3) inference conformance.
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Retrain/Data`.** Re-running the evolutionary TTPL search (`max_sample_nums = 2000` external LLM API calls with redacted placeholder credentials in `run_TTPL.py:126-129`) and full-scale external benchmark datasets (Google Drive archive) cannot be completed under the self-contained 1-GPU / 2-h budget.
