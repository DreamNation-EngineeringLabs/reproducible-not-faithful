# Evidence Packet: C-16 — Collaboration without Representation Alignment: Sparse Prediction Topology Learning for Vertical Graph Views

## Artifact Metadata
- **Case ID:** `C-16`
- **Venue:** AAAI 2027
- **Source ID:** `arXiv:2612.11455` (Audited arXiv Version: `2612.11455v1`; Latest as of 2026-12-18: `2612.11455v1`)
- **Paper URL:** `https://arxiv.org/abs/2612.11455v1`
- **PDF URL:** `https://arxiv.org/pdf/2612.11455v1.pdf`
- **Audited PDF SHA-256:** `a2700ee282d4d5d800a67bc68d508398dd98b4e13aaa8b765938a22ab36d99bc` (`27` pages, `1395788` bytes)
- **GitHub Repository:** `yinkuanl/ta-dvfg`
- **Pinned Commit SHA:** `bd8d780c9e678ff45e7a71bd074e4e5c3120cf07`
- **Pinned Snapshot URL:** `https://github.com/yinkuanl/ta-dvfg/tree/bd8d780c9e678ff45e7a71bd074e4e5c3120cf07`
- **Operational Pre-Status:** Post-cutoff stratum (`stratum = post_cutoff_2026`, outside the earlier `RECLAIM` NeurIPS 2025 pool).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Moderate Forward Drift`
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Cache/Scorer`
- **Structural Modes:** `Mode A (Unstated Objective/Config) + Mode C (Evaluation Leakage / Broken Control)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `a2700ee282d4d5d800a67bc68d508398dd98b4e13aaa8b765938a22ab36d99bc` (`2612.11455v1`, `27` pages)

- **O1 (Strict Test-Label Isolation — `"Test labels are audit-only"`):**
  - **Location:** Appendix C.1 (*Validation-label flow*), PDF **p. 11**; Appendix Table S7 / Alignment Study, PDF **p. 17**.
  - **Verbatim Quote (p. 11):**
    > "In the primary cached protocol, the held-out validation split supplies labels for reliability estimation, candidate-topology scoring, and validation-based epoch selection. Test labels are not used for any of these decisions and are reserved for final reporting."
  - **Verbatim Quote (p. 17):**
    > "checkpoint selection; test labels are audit-only. ... The useful-only method additionally uses oracle knowledge of the controlled benchmark’s useful-party subset"

- **O2 (Greedy Topology Candidate Ordering Uses Pairwise Tie-Break Utility $u^{\mathrm{pair}}_{ij}$, Not $u^{\mathrm{comp}}_{ij}$):**
  - **Location:** Appendix C.2 (*Greedy Topology Selection*), PDF **p. 11**; Equation (S14), PDF **p. 13**.
  - **Verbatim Quote (p. 11, Appendix C.2):**
    > "For deterministic reproduction, candidates are ordered by descending pairwise utility and then by descending party indices. Here, the pairwise tie-break score is $u^{\mathrm{pair}}_{ij}$ defined in Eq. (S14); it affects only candidate ordering and graph-level score ties."
  - **Verbatim Quote (p. 13, Eq. S14):**
    > "$u^{\mathrm{pair}}_{ij} = 0.45 a_{ij} + 0.25 \rho_{ij} + 0.05 d_{ij}, \qquad u^{\mathrm{comp}}_{ij} = 0.45 a_{ij} + 0.20 g_{ij} + 0.25 \rho_{ij} + 0.30 c_{ij} + 0.05 d_{ij} - 0.20 w_{ij}.$"

## 2. Pinned Code Coordinates

- **F1 (`Useful-Only` Oracle Selection Reads `item.test_acc` Inside Its Sort Key):**
  - **Pinned Permalink:** [`experiments/alignment_references.py#L1203-L1225`](https://github.com/yinkuanl/ta-dvfg/blob/bd8d780c9e678ff45e7a71bd074e4e5c3120cf07/experiments/alignment_references.py#L1203-L1225)
  - **Symbol & Line Range:** Line 1206 selects the `Useful-Only best latent fusion` diagnostic oracle via `sorted(diagnostic_candidates, key=lambda item: (item.val_acc, item.test_acc), reverse=True)[0]`, directly incorporating `test_acc` as a tie-breaking selection key despite p. 17 declaring `"test labels are audit-only"`. Note that line 1216 logs `"selected_by": "validation_accuracy_over_oracle_candidates"`.
```python
# experiments/alignment_references.py:1206-1217
        useful_best = sorted(diagnostic_candidates, key=lambda item: (item.val_acc, item.test_acc), reverse=True)[0]
        selected_runs.append((useful_best, [hiddens[i] for i in useful_party_ids], useful_party_ids))
        rows.append(
            {
                ...
                "method": "Useful-Only best latent fusion",
                "interface_type": "diagnostic oracle: known useful parties only",
                "d_ref": useful_best.d_ref,
                "selected_by": "validation_accuracy_over_oracle_candidates",
```

- **F2 (Default `TA-DVFG` Candidate Ordering Evaluates Complementarity Utility $u^{\mathrm{comp}}_{ij}$ Instead of Stated Pairwise Utility $u^{\mathrm{pair}}_{ij}$):**
  - **Pinned Permalink:** [`main%20experiment/ta_dvfg_hgb_reliability.py#L1978-L1994`](https://github.com/yinkuanl/ta-dvfg/blob/bd8d780c9e678ff45e7a71bd074e4e5c3120cf07/main%20experiment/ta_dvfg_hgb_reliability.py#L1978-L1994), [`main%20experiment/ta_dvfg_hgb_reliability.py#L2012-L2051`](https://github.com/yinkuanl/ta-dvfg/blob/bd8d780c9e678ff45e7a71bd074e4e5c3120cf07/main%20experiment/ta_dvfg_hgb_reliability.py#L2012-L2051), [`main%20experiment/ta_dvfg_hgb_reliability.py#L2496-L2503`](https://github.com/yinkuanl/ta-dvfg/blob/bd8d780c9e678ff45e7a71bd074e4e5c3120cf07/main%20experiment/ta_dvfg_hgb_reliability.py#L2496-L2503), and [`main%20experiment/ta_dvfg_hgb_reliability.py#L3290`](https://github.com/yinkuanl/ta-dvfg/blob/bd8d780c9e678ff45e7a71bd074e4e5c3120cf07/main%20experiment/ta_dvfg_hgb_reliability.py#L3290)
  - **Symbol & Line Range:** For `method == "adaptive"` / `"adaptive_graph_val"` (`TA-DVFG`), `active_adaptive_score_for_method` (line 2501–2502) returns `"graph_val"`. Inside `cached_edge_utility` (`lines 1978-1993`), `"graph_val"` falls through `if args._active_adaptive_score == "pair":` into the `else:` branch computing the 6-term complementarity utility $u^{\mathrm{comp}}_{ij}$ (`pair_acc`, `pair_gain`, `reliability`, `corrective`, `disagreement`, `-both_wrong`), which `update_adaptive_topology_from_cache` (`lines 2012-2048`) uses to order candidate edges and break `val_score` ties—diverging from Appendix C.2's explicit statement that $u^{\mathrm{pair}}_{ij}$ is used (`line 1978`).
```python
# main experiment/ta_dvfg_hgb_reliability.py:1978-1993
            if args._active_adaptive_score == "pair":
                score = (
                    args.pair_acc_weight * pair_acc
                    + args.reliability_weight * reliability
                    + args.disagreement_weight * disagreement
                )
            else:
                score = (
                    args.pair_acc_weight * pair_acc
                    + args.pair_gain_weight * pair_gain
                    + args.reliability_weight * reliability
                    + args.corrective_weight * corrective
                    + args.disagreement_weight * disagreement
                    - args.both_wrong_weight * both_wrong
                )
```

## 3. Active Execution-Path Trace
1. `REPRODUCE.md` and `README.md` reference `main experiment/ta_dvfg_hgb_reliability.py` as the primary HGB engine and `experiments/alignment_references.py` as the alignment-reference benchmark script (producing Tables S8–S12 / Fig. S1 diagnostics).
2. `ta_dvfg_hgb_reliability.py:2501` sets `args._active_adaptive_score = "graph_val"` for `TA-DVFG`, dispatching `update_adaptive_topology_from_cache` (`line 2012`) -> `cached_edge_utility` (`line 1984`, computing $u^{\mathrm{comp}}_{ij}$, `F2`).
3. `experiments/alignment_references.py:1206` selects the `Useful-Only best latent fusion` oracle checkpoint row with `(item.val_acc, item.test_acc)` (`F1`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Including `pair_gain`, `corrective`, and `-both_wrong` (`u^comp`) produces strictly different candidate orderings, candidate truncations (`adaptive_candidate_edges`), and `val_score` tie-breaks than the 3-term `u^pair` formula specified in Appendix C.2 (p. 11). Likewise, `(item.val_acc, item.test_acc)` accesses test labels inside a selection sort key explicitly forbidden by the paper's audit-only test-label rule (`O1`).
2. **Appendix / Footnote / Config Disclosure:** Appendix C.2 explicitly names $u^{\mathrm{pair}}_{ij}$ as the tie-break score for `TA-DVFG` (p. 11) and distinguishes $u^{\mathrm{comp}}_{ij}$ only as a competing baseline score (p. 13), without disclosing that `"graph_val"` runs fall back to $u^{\mathrm{comp}}_{ij}$. Similarly, p. 17 states `"test labels are audit-only"` without mentioning the `test_acc` secondary sort key.
3. **Auxiliary / Diagnostic-Only Leakage Scope (`CODEBOOK.md` Section 3):** While reading `test_acc` in `alignment_references.py:1206` is a real audit-only leakage pattern, (i) it sits in an auxiliary `Useful-Only` oracle reference script excluded from deployable-baseline claims (p. 21: `"The useful-only latent result is an oracle diagnostic and is excluded from deployable-baseline claims"`), and (ii) it triggers only on exact `val_acc` ties, while the main `TA-DVFG` algorithm's own code (`F2`) exhibits non-leaking utility-ordering drift ($u^{\mathrm{comp}}$ vs. $u^{\mathrm{pair}}$). Accordingly, `C-16` receives **`Moderate Forward Drift`** under the auxiliary/diagnostic-only leakage rule in `CODEBOOK.md` Section 3.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `experiments/alignment_references.py#L1206` reads `item.test_acc` inside the selection key of `useful_best` despite p. 11/17 test-label isolation rules (auxiliary/diagnostic-only leakage).
  - `main experiment/ta_dvfg_hgb_reliability.py#L1978-L2051` orders candidate edges and breaks ties in `TA-DVFG` (`"graph_val"`) using $u^{\mathrm{comp}}_{ij}$ rather than Appendix C.2's stated $u^{\mathrm{pair}}_{ij}$ (Mode A).
- **(b) Measured Invariant / Sensitivity Witness:**
  - Direct AST/source inspection confirms `active_adaptive_score_for_method("adaptive", ...)` returns `"graph_val"` (`line 2501`), which branches to `u^comp` at `line 1984`, and `experiments/alignment_references.py:1206` literally evaluates `(item.val_acc, item.test_acc)` over `diagnostic_candidates`.
  - Repository verification scripts (`artifacts/published/summarize.py`, `artifacts/published/full_grid/verify.py`) recalculate descriptive statistics solely over already-exported summary CSVs rather than cached party predictions.
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Cache/Scorer`.** Original cached per-party prediction `.pt` tensors and both HGB (`data_hgb`) and MovieLens-1M (`ml-1m.zip`) dataset bundles are omitted from the repository (`metadata/` and `artifacts/published/` contain only aggregate CSVs). Re-scoring greedy edge selection with $u^{\mathrm{pair}}_{ij}$ and removing `item.test_acc` from `useful_best` would execute in `< 1 minute` if the cached validation/test prediction tensors were archived.
