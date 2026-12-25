# Evidence Packet: C-10 — How Benchmark Prediction from Fewer Data Misses the Mark

## Artifact Metadata
- **Case ID:** `C-10`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2506.07673` (Audited arXiv Version: `2506.07673v2`; Latest as of 2026-12-21: `2506.07673v2`)
- **Paper URL:** `https://arxiv.org/abs/2506.07673v2`
- **PDF URL:** `https://arxiv.org/pdf/2506.07673v2.pdf`
- **Audited PDF SHA-256:** `5cfc609e967e4021c801f3458aa0782666472bdbd224b47e9cbdfc452ca036e4` (`39` pages, `846841` bytes)
- **GitHub Repository:** `socialfoundations/benchmark-prediction`
- **Pinned Commit SHA:** `5b7a23e32ee738c69b4c408cb9746429a7fd0043`
- **Pinned Snapshot URL:** `https://github.com/socialfoundations/benchmark-prediction/tree/5b7a23e32ee738c69b4c408cb9746429a7fd0043`
- **Operational Pre-Status:** RECLAIM public benchmark pool member (`4/4` autonomous RECLAIM runs graded `reproduced`, best verdict `reproduced`, `retrain` tier, `1.6406` actual H100-h, `2.1467` wall-clock h, `7,097,082` tokens).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Moderate Forward Drift`
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `None`
- **Structural Modes:** `Mode B (Broken Active Mechanism/Control)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `5cfc609e967e4021c801f3458aa0782666472bdbd224b47e9cbdfc452ca036e4` (`2506.07673v2`, `39` pages)

- **O1 (AIPW Estimator Formula, Eq. (3)):**
  - **Location:** Section 3.2 (*Benchmark Prediction Methods*), Eq. (2)–(3), PDF **p. 6**.
  - **Verbatim Quote (p. 6):**
    > "$h_{\text{AIPW}}(f) = \bar{s}(f, C) + \frac{1}{1 + \frac{n}{N - n}}\left(\frac{1}{N - n}\sum_{z \in D - C}\hat{s}(f, z) - \frac{1}{n}\sum_{z \in C}\hat{s}(f, z)\right)$."

- **O2 (Interpolation and Extrapolation Model Splits):**
  - **Location:** Section 4.2 (*Estimation Gap Reduction under Interpolation*), PDF **p. 7**; Section 4.3 (*Estimation Gap Increase under Extrapolation*), PDF **p. 9**.
  - **Verbatim Quote (p. 7):**
    > "For each benchmark, we randomly select 75% of models as source models $F^{(s)}$ ... The remaining 25% of models serve as target models $F^{(t)}$ for assessment of benchmark prediction methods in the interpolation setting"
  - **Verbatim Quote (p. 9):**
    > "The lowest-performing 50% of these models are designated as source models, while the top 30% serve as target models for evaluating benchmark prediction methods."

- **O3 (ImageNet Model Pool Size $|F| = 110$):**
  - **Location:** Appendix B, PDF **p. 24**.
  - **Verbatim Quote (p. 24):**
    > "ImageNet [51]: We collect $|F| = 110$ models from Pytorch Hub and evaluate them on ImageNet"

- **O4 (PCA Imputation Cross-Validation Over $k \in \{2, 5, 10, 20\}$):**
  - **Location:** Appendix A, PDF **p. 22–23**, Algorithm 1.
  - **Verbatim Quote (p. 22):**
    > "We select $k$ among $\{2, 5, 10, 20\}$ through cross-validation. The Pseudo codes are in Algorithm 1."

## 2. Pinned Code Coordinates

- **F1 (Conforming AIPW Implementation in `benchpred/aipw.py`):**
  - **Pinned Permalink:** [`benchpred/aipw.py#L45-L61`](https://github.com/socialfoundations/benchmark-prediction/blob/5b7a23e32ee738c69b4c408cb9746429a7fd0043/benchpred/aipw.py#L45-L61)
  - **Symbol & Line Range:** `AIPWPred.predict` (`benchpred/aipw.py:45-61`) defines `n = len(self.compressed_data_indices)` and `N = len(rest_indices)` (where `rest_indices` is $D - C$, i.e. $N_{\text{paper}} - n_{\text{paper}}$), fits `Ridge(alpha=10)` on source coreset scores, and computes `y_train.mean() + (y_pred_test.mean() - y_pred_train.mean()) / (1 + n / N)`, which is algebraically identical to Eq. (3).
```python
# benchpred/aipw.py:49-59
            rgs = Ridge(alpha=10)
            rgs.fit(x_train, y_train.reshape(-1, 1))

            y_pred_train = rgs.predict(x_train).squeeze()
            y_pred_test = rgs.predict(x_test).squeeze()

            n = len(self.compressed_data_indices)
            N = len(rest_indices)
            ppi_part = y_train.mean()
            ppi_part += (y_pred_test.mean() - y_pred_train.mean()) / (1 + n / N)
            ret.append(ppi_part)
```

- **F2 (Conforming Split Logic with Unhandled Default Flag in `main.py`):**
  - **Pinned Permalink:** [`main.py#L14-L47`](https://github.com/socialfoundations/benchmark-prediction/blob/5b7a23e32ee738c69b4c408cb9746429a7fd0043/main.py#L14-L47)
  - **Symbol & Line Range:** `config` sets `"model_split_method": "random"` (`main.py:21`), while `process_run` (`main.py:37-46`) only accepts `"interpolation"` (`25%` random target, `75%` source) and `"extrapolation"` (`lowest 50%` source, `top 30%` target), raising `NotImplementedError` on the default value. The `README.md:43` Quick Start command omits `--model_split_method`.
```python
# main.py:21, 37-46
        "model_split_method": "random",
...
    if config.model_split_method == "interpolation":
        num_target_models = int(0.25 * num_model)
        target_models = list(np.random.permutation(num_model)[:num_target_models])
        source_models = [i for i in range(num_model) if i not in target_models]
    elif config.model_split_method == "extrapolation":
        order = np.argsort(full_scores.mean(-1))
        source_models = order[: int(0.5 * num_model)]
        target_models = order[-int(0.3 * num_model) :]
    else:
        raise NotImplementedError
```

- **F3 (Broken Chained Fancy-Indexing Mask in `benchpred/pca.py:59` Collapses CV to `n_comp = 2`):**
  - **Pinned Permalink:** [`benchpred/pca.py#L48-L74`](https://github.com/socialfoundations/benchmark-prediction/blob/5b7a23e32ee738c69b4c408cb9746429a7fd0043/benchpred/pca.py#L48-L74)
  - **Symbol & Line Range:** `PCAPred.fit` (`benchpred/pca.py:55-73`) executes `masked_matrix[val_models][:, not_selected_indices] = np.nan`. Because NumPy fancy indexing `masked_matrix[val_models]` returns a **copy**, assigning `= np.nan` mutates only a temporary array and leaves `0` `NaN` entries in `masked_matrix`. In `pca_impute` (`lines 124-136`), `mask` is all-`False`, so `np.linalg.norm(diff) == 0.0 < tol` exits immediately at iteration `0` with `gap == 0.0` for the first candidate `n_comp = 2`, locking `self.n_comp = 2` on every dataset and seed regardless of true rank.
```python
# benchpred/pca.py:55-73
            masked_matrix = source_full_scores.copy()
            not_selected_indices = np.array(
                [i for i in range(num_data) if i not in self.compressed_data_indices]
            )
            masked_matrix[val_models][:, not_selected_indices] = np.nan

            best_n_comp, best_gap = None, 1e9
            for n_comp in [2, 5, 10, 20]:
                filled_matrix = self.pca_impute(
                    masked_matrix, n_comp, self.max_iter, self.tol
                )
                gap = np.fabs(
                    filled_matrix[val_models].mean(1)
                    - source_full_scores[val_models].mean(1)
                ).mean()
                if gap < best_gap:
                    best_gap = gap
                    best_n_comp = n_comp
            self.n_comp = best_n_comp
```

## 3. Active Execution-Path Trace
1. `README.md:43` Quick Start invokes `python main.py --dataset_name imagenet --coreset_size 50 --no-multi_process --methods aipw --num_run 1 --seed_start 0 --no-use_git`.
2. Without `--model_split_method`, `main.py:21` retains default `"random"`, causing `process_run` (`main.py:46`) to raise `NotImplementedError` before calling any predictor (`F2`).
3. Passing `--model_split_method interpolation` or `extrapolation` dispatches to all methods in `benchpred.all_methods`: `AIPWPred.fit` / `AIPWPred.predict` (`benchpred/aipw.py:13-61`) matches Eq. (3) and the stated split ratios (`F1`), while `PCAPred.fit` (`benchpred/pca.py:59`) fails to mask held-out validation entries and collapses cross-validation to `n_comp = 2` (`F3`). Additionally, bundled `data/scores/imagenet.jbl` contains `(110, 50000)` binary accuracies, and `data_utils.py:74-76` (`real_acc > 0.3`) preserves all `110` models.

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Although `benchpred/aipw.py:56` names `N = len(rest_indices)` (matching $N - n$ in the paper's notation), the resulting factor `1 / (1 + n / N)` equals $\frac{1}{1 + n/(N_{\text{paper}}-n)}$ identically. By contrast, `benchpred/pca.py:59` is an unambiguous NumPy copy-mutation bug that completely disables cross-validation over $k \in \{2, 5, 10, 20\}$. Because `PCA` is a benchmarked baseline rather than the paper's proposed estimator (`AIPW`), it is graded `Moderate Forward Drift` (Protocol/Algorithmic Defect) rather than `Major`.
2. **Orthogonality to Operational Runnability (`CODEBOOK.md` Section 2.3):** The `NotImplementedError` caused by default `"model_split_method": "random"` is an omitted-flag CLI default issue rather than a forward-fidelity breach (Dimension 1) or a substantive replay blocker (Dimension 3), since explicitly passing `--model_split_method interpolation` or `extrapolation` runs cleanly within the 1-GPU / 2-h budget. *(Note: `pyproject.toml` also pins `py-irt==0.4.10` which depends on `torch<2.0.0`, lacking Python 3.12 wheels.)*
3. **Wrapper / Helper-Only Misuse:** `benchpred/aipw.py`, `benchpred/pca.py`, and `main.py` all execute directly on the primary `main.py` CLI path (`all_methods`).

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - **Forward Code (`Moderate Forward Drift`):** `benchpred/pca.py:59` mutates a temporary copy via chained fancy indexing `masked_matrix[val_models][:, not_selected_indices] = np.nan`, leaving `0` `NaN` values and forcing `PCAPred.fit` to always select `n_comp = 2`. (By contrast, `AIPWPred.predict` conforms identically to Eq. (3), and `main.py:37-44` implements both stated split protocols accurately.)
  - **CLI Default Flag Note (Non-Blocking for Replay):** `main.py:21` defaults `model_split_method` to `"random"`, which hits `raise NotImplementedError` at `main.py:46`; `README.md:43` Quick Start omits `--model_split_method`, though passing `--model_split_method interpolation` or `extrapolation` bypasses it directly.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Offline CPU witness executes unmodified `AIPWPred` and `RandomSampling` on a deterministic `(40, 200)` binary score matrix (with exact closed-form Ridge stub, `alpha=10`) and confirms `AIPWPred.predict` matches literal Eq. (3) to `< 1e-12` (`max_abs_err = 0.0`), with lower estimation gap than `RandomSampling`.
  - Executing unmodified `PCAPred.fit` on a synthetic exact rank-10 `(40, 100)` matrix yields `pca_code_nan_count_in_cv = 0` and locks `pca_code_selected_n_comp = 2`, whereas replacing line `59` with `masked_matrix[np.ix_(val_models, not_selected_indices)] = np.nan` yields `800` masked entries (`10 x 80`) and recovers the exact planted rank `10` (`pca_fixed_selected_n_comp = 10`).
  - Executing the exact `main.py:37-46` split dispatch raises `NotImplementedError` on the default `"random"` setting and produces disjoint `75%/25%` (`interpolation`) and lowest-`50%`/top-`30%` (`extrapolation`) splits when explicitly overridden.
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `None`.** Although the `README.md:43` Quick Start omits `--model_split_method` (triggering `NotImplementedError` on the `"random"` default at `main.py:46`), supplying `--model_split_method interpolation` or `extrapolation` resolves it trivially via CLI without code patches, and the patched PCA counterfactual and full benchmark (`1.6406` H100-h in RECLAIM; CPU for PCA/AIPW) complete cleanly within the 1-GPU / 2-hour budget.
