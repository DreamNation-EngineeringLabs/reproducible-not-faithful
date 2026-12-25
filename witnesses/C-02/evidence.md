# Evidence Packet: C-02 — Practical Bayes-Optimal Membership Inference Attacks

## Artifact Metadata
- **Case ID:** `C-02`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2505.24089` (Audited arXiv Version: `2505.24089v1`; Latest as of 2026-12-18: `2505.24089v2`)
- **Paper URL:** `https://arxiv.org/abs/2505.24089v1`
- **PDF URL:** `https://arxiv.org/pdf/2505.24089v1.pdf`
- **Audited PDF SHA-256:** `6fd528577a5d9565010ed879e1f8e2e1ca68d174cd516d524195f6010585f49b` (`24` pages, `2224512` bytes)
- **GitHub Repository:** `MarcusLassila/MIA-audit-GNN`
- **Pinned Commit SHA:** `03d044b5785362280987c643c32e4243594f3a7f`
- **Pinned Snapshot URL:** `https://github.com/MarcusLassila/MIA-audit-GNN/tree/03d044b5785362280987c643c32e4243594f3a7f`
- **Operational Pre-Status:** RECLAIM `eval_100` pool member (`4/4` autonomous RECLAIM runs graded `reproduced`, best score `9`, `retrain` tier, `12.8` H100h); local in-audit replay marked `False` (`5/6` benchmark graph datasets unbundled).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Minor Configuration Drift` *(post-review downgrade from `Moderate Forward Drift` on 2026-12-25; see note below)*
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Retrain/Data`
- **Structural Modes:** *(Minor / off-config defect and rank-invariant baseline implementation note)*
<!-- CLASSIFICATION_END -->

> **Post-Review Downgrade (2026-12-25):** On re-audit against `arXiv:2505.24089v1` Theorem 2 and `config.yaml`, `RMIA.run_attack` leaving `p_z` unaveraged of shape `(K, num_z)` is **mathematically rank-invariant** on every ROC metric reported in the paper (`AUC`, `TPR@FPR`) because `ratio_z` does not depend on target node `x` (confirmed by `0.00%` AUC difference between online RMIA and BASE on `6/6` datasets in Table 1). The remaining real bug — `G_BASE.score` reading missing `self.config.prior` instead of `self.prior` — is absent from shipped `config.yaml` (though active when `G_BASE` is enabled via `mia_audit.py:168`). `C-02` was therefore downgraded from `Moderate` to `Minor`.

## 1. Manuscript Obligation
- Audited PDF SHA-256: `6fd528577a5d9565010ed879e1f8e2e1ca68d174cd516d524195f6010585f49b` (`2505.24089v1`, `24` pages)

- **O1 (Prior Membership Probability $\lambda = P(m_v = 1)$ in G-BASE Score):**
  - **Location:** Section 4.2, Theorem 1, Eq. (5), PDF **p. 4–5**; Appendix B.1, Eq. (11), PDF **p. 13**.
  - **Verbatim Quote (p. 5):**
    > "In (5), $\lambda = P(m_v = 1)$ denotes the prior probability that node $v$ is a member of the training set, before observing the model, and $\sigma$ is the sigmoid function."
  - **Verbatim Quote (p. 13, Eq. (11)):**
    > "$P(m_v = 1|\theta, G) = \mathbb{E}_{\tilde{M} \sim P(\tilde{M}|\theta, G)} \left[\sigma\left(\log \frac{p(\theta|m_v=1,\tilde{M},G)}{p(\theta|m_v=0,\tilde{M},G)} + \log \frac{\lambda}{1-\lambda}\right)\right]$"

- **O2 (RMIA Reference Population Ratio $\Lambda_{\text{RMIA}}$ and Offline Interpolation Parameter):**
  - **Location:** Section 5.1 (*Connection to RMIA*), PDF **p. 7**; Appendix E.3, Eq. (18), PDF **p. 19**; Table 1 & Section 6, PDF **p. 8–9**.
  - **Verbatim Quote (p. 19, Eq. (18)):**
    > "The RMIA score function is defined as $\Lambda_{\text{RMIA}}(x_i, y_i; \theta) = \Pr_{(x_j, y_j)\sim \pi}\left[\frac{p(\theta|x_i, y_i)}{p(\theta|x_j, y_j)} \ge \gamma\right]$, where $\theta$ is the target model parameters, $(x_i, y_i)$ the feature-label pair defining the target sample, and $\pi$ the data population."
  - **Verbatim Quote (p. 8):**
    > "Table 1 shows the performance of BASE and G-BASE and the baseline MIAs across multiple datasets and GNN target models. All attacks use the same set of $K$ shadow models for a fair comparison."

- **O3 (Six-Dataset Graph MIA Benchmark Suite):**
  - **Location:** Section 6 (*Experiments*), Table 1, PDF **p. 8–9**; Appendix A, PDF **p. 12**.
  - **Verbatim Quote (p. 8):**
    > "Figure 1 shows the ROC curves for G-BASE (using model-independent sampling) and several baselines on Flickr ... Table 1 shows the performance of BASE and G-BASE and the baseline MIAs across multiple datasets and GNN target models."

## 2. Pinned Code Coordinates

- **F1 (`G_BASE.__init__` Sets `self.prior = 0.5` Fallback While `G_BASE.score` Reads `self.config.prior`):**
  - **Pinned Permalink:** [`src/attacks.py#L169-L174`](https://github.com/MarcusLassila/MIA-audit-GNN/blob/03d044b5785362280987c643c32e4243594f3a7f/src/attacks.py#L169-L174) and [`src/attacks.py#L287-L298`](https://github.com/MarcusLassila/MIA-audit-GNN/blob/03d044b5785362280987c643c32e4243594f3a7f/src/attacks.py#L287-L298)
  - **Symbol & Line Range:** `G_BASE.__init__` (`src/attacks.py:169-173`) and `G_BASE.score` (`src/attacks.py:296-298`); note neither `default_parameters.yaml` nor `config.yaml` defines `prior`.
```python
# src/attacks.py:169-173
        try:
            self.prior = config.prior
        except AttributeError:
            print('No prior specified. Using default value 0.5')
            self.prior = 0.5
```
```python
# src/attacks.py:295-298
        threshold = shadow_loss_diff.logsumexp(0) - np.log(shadow_loss_diff.shape[0])
        score = target_loss_diff - self.threshold_scale_factor * threshold
        score += np.log(self.config.prior) - np.log(1 - self.config.prior)
        return score.sigmoid()
```

- **F2 (`RMIA.run_attack` Leaves `p_z` Unaveraged of Shape `(K, num_z)` — Rank-Invariant on ROC Metrics):**
  - **Pinned Permalink:** [`src/attacks.py#L1130-L1167`](https://github.com/MarcusLassila/MIA-audit-GNN/blob/03d044b5785362280987c643c32e4243594f3a7f/src/attacks.py#L1130-L1167)
  - **Symbol & Line Range:** `RMIA.run_attack` (`src/attacks.py:1138-1166`). While `p_x` is averaged across shadow models (`p_x.mean(dim=1)`), `p_z` remains unaveraged with shape `(K, num_z)` (lines 1159–1160), so `score(x) = (ratio_x(x) > ratio_z * gamma).float().mean()`. Because `ratio_z` is independent of target node `x`, this empirical CDF is a **monotone non-decreasing transformation of `ratio_x(x)`** and therefore preserves ROC rankings (modulo tie-breaking) per the paper's Theorem 2 — consistent with Table 1 showing identical online RMIA and BASE AUCs on `6/6` datasets.
```python
# src/attacks.py:1139-1167
        if self.offline:
            mask = utils.offline_shadow_model_mask(target_node_index, [train_mask for _, train_mask in self.shadow_models])
            p_x_out = p_x[mask].reshape(-1, len(self.shadow_models) // 2)
            p_x_out = p_x_out.mean(dim=1)
            p_x = 0.5 * ((1 + self.interp_param) * p_x_out + 1 - self.interp_param)
        else:
            p_x = p_x.mean(dim=1)
        ...
        p_z = torch.stack(p_z)
        assert p_z.shape == (len(self.shadow_models), self.num_z)
        p_z_target = F.softmax(
            self.target_model(self.graph.x[self.z_set], empty_edge_index),
            dim=1,
        )[torch.arange(self.num_z), self.graph.y[self.z_set]]
        ratio_z = p_z_target / p_z
        score = torch.tensor([(x > ratio_z * self.config.rmia_gamma).float().mean().item() for x in ratio_x])
        return score
```

- **F3 (5 of 6 Benchmark Graph Datasets Unbundled in Repository):**
  - **Pinned Permalink:** [`config.yaml#L1-L30`](https://github.com/MarcusLassila/MIA-audit-GNN/blob/03d044b5785362280987c643c32e4243594f3a7f/config.yaml#L1-L30) and [`src/datasetup.py#L394-L420`](https://github.com/MarcusLassila/MIA-audit-GNN/blob/03d044b5785362280987c643c32e4243594f3a7f/src/datasetup.py#L394-L420)
  - **Symbol & Line Range:** Only `data/GitHub/` (`raw/github.npz`, `processed/data.pt`) is bundled; `cora`, `citeseer`, `pubmed`, `amazon-photo`, and `flickr` (present in `results/hyperparams/` and defaulted to `"cora"` in `config.yaml:3` and `default_parameters.yaml:3`) are unbundled.

## 3. Active Execution-Path Trace
1. `README.md:5` instructs users to configure `config.yaml` and run `python src/run_audit.py`.
2. `src/run_audit.py:11-32` merges `default_parameters.yaml` with `config.yaml` (defaulting `dataset: "cora"`, `attacks: {lira, rmia, base}`) and invokes `mia_audit.run(params)`.
3. `src/mia_audit.py:117-153` tunes `interp_param` for `offline-rmia` using Optuna, and `MembershipInferenceAudit.get_attacker` (`src/mia_audit.py:166-225`) instantiates `attacks.G_BASE` or `attacks.RMIA`.
4. `G_BASE.__init__` (`src/attacks.py:169-173`) catches missing `config.prior` and sets `self.prior = 0.5`, after which `G_BASE.run_attack` (`src/attacks.py:372`) calls `self.score(...)`, which reads `self.config.prior` directly (`src/attacks.py:297`), crashing if `config.prior` is omitted and ignoring `self.prior` overrides.
5. `RMIA.run_attack` (`src/attacks.py:1126-1167`) computes `p_z` without `mean(dim=0)` and without `self.interp_param`.

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Reading `self.config.prior` instead of `self.prior` is a real bug when `G_BASE` is enabled without `config.prior` (as in `default_parameters.yaml`), causing `AttributeError` and ignoring `attacker.prior` overrides; however, `G_BASE` is not in the shipped `config.yaml` attack list. By contrast, in the `RMIA` baseline (`src/attacks.py:1159-1166`), leaving `p_z` unaveraged `(K, num_z)` yields a monotone function of `ratio_x(x)` independent of `x`, preserving ROC ranking modulo ties on every reported metric (Theorem 2).
2. **Appendix / Footnote / Config Disclosure:** Neither Appendix A nor Appendix E discloses omitting `mean(dim=0)` or `interp_param` on `p_z` in RMIA, nor do `default_parameters.yaml` or `config.yaml` supply `prior`.
3. **Wrapper / Helper-Only Misuse:** Both `G_BASE` and `RMIA` are invoked directly by `MembershipInferenceAudit.get_attacker` (`src/mia_audit.py:167-175`).

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `G_BASE.__init__` (`src/attacks.py:169-173`) sets `self.prior = 0.5` when `config.prior` is missing, while `G_BASE.score` (`src/attacks.py:297`) reads `self.config.prior` instead of `self.prior`.
  - `RMIA.run_attack` (`src/attacks.py:1159-1166`) asserts `p_z.shape == (len(self.shadow_models), self.num_z)` and never reduces `p_z` across shadow models (`dim=0`) or applies `self.interp_param` offline smoothing, contrary to `p_x` on lines 1142–1145.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Instantiating `G_BASE` with a config lacking `.prior` succeeds in `__init__` (`self.prior == 0.5`) and raises `AttributeError: 'Config' object has no attribute 'prior'` inside `G_BASE.score`; mutating `attacker.prior` leaves `score()` output unchanged.
  - Calling `RMIA.run_attack` with `K = 8` shadow models computes `ratio_z` of shape `(8, num_z)` instead of `(num_z,)`, changing the empirical CDF comparison score whenever shadow models disagree on population samples `z`.
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Retrain/Data`.** Under the 1-GPU / 2-hour bundled-asset budget, 5 of the 6 benchmark graph datasets (`cora`, `citeseer`, `pubmed`, `amazon-photo`, `flickr`) are unbundled locally (`data/` contains only `GitHub`), and full Table 1 evaluation trains shadow GNNs (`K = 8..128`) and runs local subgraph sampling across all target nodes.
  - **External Replay Note:** In the published run ledger (`data/reclaim_runs_s1.json`), automated agents ran `src/run_audit.py` on `1` of `6` datasets (`Cora`, 2-layer GCN, `K = 8`, online BASE; `82.23%–82.69%` AUC) after applying minor compatibility patches, including a pandas pretty-print deprecation workaround after persisting `stats_0.pkl` (see `data/reclaim_crash_reconciliation.json`).
