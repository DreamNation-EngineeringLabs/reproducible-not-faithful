# Evidence Packet: C-06 — Preference-Driven Multi-Objective Combinatorial Optimization with Conditional Computation

## Artifact Metadata
- **Case ID:** `C-06`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2506.08898` (Audited arXiv Version: `2506.08898v1`; Latest as of 2026-12-18: `2506.08898v4`)
- **Paper URL:** `https://arxiv.org/abs/2506.08898v1`
- **PDF URL:** `https://arxiv.org/pdf/2506.08898v1.pdf`
- **Audited PDF SHA-256:** `34cd3219f8b84630e0f0611d944cd69d4ea603bc804b2349925f5cae45c03e13` (`22` pages, `955197` bytes)
- **GitHub Repository:** `mingfan321/POCCO`
- **Pinned Commit SHA:** `79fa144be4383826a359b00c45dcbe0408ad2232`
- **Pinned Snapshot URL:** `https://github.com/mingfan321/POCCO/tree/79fa144be4383826a359b00c45dcbe0408ad2232`
- **Operational Pre-Status:** RECLAIM `eval_100` pool member (`1/3` autonomous RECLAIM runs graded `reproduced`, best score `8`, `retrain` tier, `9.6` H100h); local in-audit replay marked `False` (`POCCO-W` checkpoints absent and 4 `test_motsp_n*.py` scripts raise `KeyError`).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Moderate Forward Drift`
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Script Crash`
- **Structural Modes:** `Mode A (Unstated Objectives/Config)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `34cd3219f8b84630e0f0611d944cd69d4ea603bc804b2349925f5cae45c03e13` (`2506.08898v1`, `22` pages)

- **O1 (Trajectory-Length-Normalized Bradley–Terry Preference Objective, Eq. (3) & (5)):**
  - **Location:** Section 3 (*Method*), Eq. (3) and Eq. (5), PDF **p. 6**.
  - **Verbatim Quote (p. 6):**
    > "$f_\theta(\pi | G, \lambda_i) = \frac{1}{|\pi|} \log p_\theta(\pi | G, \lambda_i) = \frac{1}{|\pi|} \sum_{t=1}^{|\pi|} \log p_\theta(\pi_t | \pi_{<t}, G, \lambda_i).$ (3)"
    > "$L(\theta | p_\theta, G, \lambda_i, \pi_w, \pi_l) = -y \log \sigma\left(\beta\left[\frac{\log p_\theta(\pi_w | G, \lambda_i)}{|\pi_w|} - \frac{\log p_\theta(\pi_l | G, \lambda_i)}{|\pi_l|}\right]\right).$ (5)"

- **O2 (Tri-Objective Preference Temperature $\beta = 4.5$; No Auxiliary Load-Balancing Loss Stated):**
  - **Location:** Section 4.1 & Hyperparameter Analysis, PDF **p. 9**; Appendix E (*Hyperparameter Sensitivity*), PDF **p. 20**.
  - **Verbatim Quote (p. 9):**
    > "Top $k = 2$, $\beta = 3.5$ for bi-objective tasks, and $\beta = 4.5$ for tri-objective tasks."
  - **Verbatim Quote (p. 20):**
    > "Overall, these trends justify the default settings adopted in our experiments: $\beta = 3.5$ for bi-objective tasks and $\beta = 4.5$ for tri-objective tasks."
  - *(Note: Neither `arXiv:2506.08898v1` nor `v4` mentions an MoE auxiliary load-balancing loss; Eq. (5) and Algorithm 1 specify only the preference loss.)*

- **O3 (Released `POCCO-W` MOTSP Evaluation Scripts):**
  - **Location:** Section 4.1 (*Experiments*), Table 1, PDF **p. 7**; Table 4, PDF **p. 19**.
  - **Verbatim Quote (p. 7):**
    > "Table 1: Performance on BiTSP and MOCVRP Instances ... `POCCO-C` ... `POCCO-W`"

## 2. Pinned Code Coordinates

- **F1 (`POCCO-W/MOTSP_3obj` Adds Unstated `aux_loss`, While Other Trainers Match Eq. (5)):**
  - **Pinned Permalink:** [`POCCO-W/MOTSP_3obj/POMO/MOTSPTrainer_3obj.py#L302-L303`](https://github.com/mingfan321/POCCO/blob/79fa144be4383826a359b00c45dcbe0408ad2232/POCCO-W/MOTSP_3obj/POMO/MOTSPTrainer_3obj.py#L302-L303) and [`POCCO-C/MOTSP/POMO/MOTSPTrainer.py#L226-L227`](https://github.com/mingfan321/POCCO/blob/79fa144be4383826a359b00c45dcbe0408ad2232/POCCO-C/MOTSP/POMO/MOTSPTrainer.py#L226-L227)
  - **Symbol & Line Range:** Because `arXiv:2506.08898v1` (and `v4`) never specifies an auxiliary load-balancing loss, commenting out `if hasattr(self.model, "aux_loss"): loss_mean = loss_mean + self.model.aux_loss` in 7 trainers (including `POCCO-W/MOTSP`, executed by RECLAIM's 3 Bi-TSP50 runs) **conforms** to Eq. (5) and Algorithm 1. Only `POCCO-W/MOTSP_3obj/POMO/MOTSPTrainer_3obj.py:302-303` adds the unstated `self.model.aux_loss` term (`Mode A`). *(Secondary note, not counted on-target: `POCCO-W/MOTSP/POMO/MOTSPTrainer.py:214-217` uses linear problem-size importance weights `nums - 20 + 1` described in a commented-out LaTeX paragraph, while published Sec. 4.1 says "Most hyperparameters are aligned with those used in the original CNH and WE-CA implementations.")*
```python
# POCCO-W/MOTSP_3obj/POMO/MOTSPTrainer_3obj.py:302-303 (unstated extra term)
        if hasattr(self.model, "aux_loss"):
            loss_mean = loss_mean + self.model.aux_loss
```

- **F2 (`POCCO-C/MOTSP_3obj/POMO/MOTSPTrainer_3obj.py` Hardcodes $\beta = 3.5$ vs. Stated $\beta = 4.5$):**
  - **Pinned Permalink:** [`POCCO-C/MOTSP_3obj/POMO/MOTSPTrainer_3obj.py#L222-L226`](https://github.com/mingfan321/POCCO/blob/79fa144be4383826a359b00c45dcbe0408ad2232/POCCO-C/MOTSP_3obj/POMO/MOTSPTrainer_3obj.py#L222-L226)
  - **Symbol & Line Range:** For the three bi-objective `POCCO-C` tasks (`MOTSP`, `MOKP`, `MOCVRP`), hardcoded `beta = 3.5` **matches** Sec. 4.1 & Appendix E. Only the tri-objective trainer `MOTSPTrainer_3obj._train_one_batch` (`POCCO-C/MOTSP_3obj/POMO/MOTSPTrainer_3obj.py:225`) contradicts stated $\beta = 4.5$ by hardcoding `3.5 * log_pair_pro / token_num`.
```python
# POCCO-C/MOTSP_3obj/POMO/MOTSPTrainer_3obj.py:222-226
        po_indicate = tch_reward[:, :, None] > tch_reward[:, None, :]
        log_pair_pro = log_prob[:, :, None] - log_prob[:, None, :]
        token_num = prob_list.shape[2]
        pf_log = torch.log(F.sigmoid(3.5 * log_pair_pro / token_num))
        loss_mean = -torch.mean(po_indicate * pf_log)
```

- **F3 (`MOKP` and `MOCVRP` Divide `log_pair_pro` by Batch-Max `prob_list.shape[2]` Instead of Individual Trajectory $|\pi|$):**
  - **Pinned Permalink:** [`POCCO-C/MOKP/POMO/MOKPTrainer.py#L260-L263`](https://github.com/mingfan321/POCCO/blob/79fa144be4383826a359b00c45dcbe0408ad2232/POCCO-C/MOKP/POMO/MOKPTrainer.py#L260-L263) and [`POCCO-C/MOCVRP/POMO/MOCVRPTrainer.py#L214-L217`](https://github.com/mingfan321/POCCO/blob/79fa144be4383826a359b00c45dcbe0408ad2232/POCCO-C/MOCVRP/POMO/MOCVRPTrainer.py#L214-L217)
  - **Symbol & Line Range:** `token_num = prob_list.shape[2]` divides both $\log p_\theta(\pi_w)$ and $\log p_\theta(\pi_l)$ by the single batch-wide scalar `prob_list.shape[2]` rather than per-trajectory $|\pi_w|$ and $|\pi_l|$ as written in Eq. (5).

- **F4 (`4` `POCCO-W/MOTSP/POMO/test_motsp_n*.py` Scripts Crash with `KeyError` and `POCCO-W` Checkpoints Are Absent):**
  - **Pinned Permalink:** [`POCCO-W/MOTSP/POMO/test_motsp_n100.py#L42-L63`](https://github.com/mingfan321/POCCO/blob/79fa144be4383826a359b00c45dcbe0408ad2232/POCCO-W/MOTSP/POMO/test_motsp_n100.py#L42-L63) and [`POCCO-W/MOTSP/POMO/MOTSPModel.py#L216-L221`](https://github.com/mingfan321/POCCO/blob/79fa144be4383826a359b00c45dcbe0408ad2232/POCCO-W/MOTSP/POMO/MOTSPModel.py#L216-L221)
  - **Symbol & Line Range:** `test_motsp_n20.py`, `test_motsp_n50.py`, `test_motsp_n100.py`, and `test_motsp_n150.py` omit `'num_experts'`, `'topk'`, `'routing_level'`, and `'routing_method'` from `model_params`, raising `KeyError` inside `TSP_Decoder.__init__` (`MOTSPModel.py:217-221`), and `POCCO-W` ships zero `.pt` checkpoint files (`./result/train__tsp_mix` absent).
```python
# POCCO-W/MOTSP/POMO/MOTSPModel.py:216-221
        self.moed_layer = MoE(input_size=embedding_dim, output_size=embedding_dim,
                                   num_experts=self.model_params['num_experts'],
                                   hidden_size=self.model_params['ff_hidden_dim'], k=self.model_params['topk'], T=1.0,
                                   noisy_gating=True,
                                   routing_level=self.model_params['routing_level'],
                                   routing_method=self.model_params['routing_method'], moed_model="MLP")
```

## 3. Active Execution-Path Trace
1. `POCCO-C/MOTSP/POMO/MOTSPTrainer.py`, `POCCO-C/MOTSP_3obj/POMO/MOTSPTrainer_3obj.py`, `POCCO-C/MOKP/POMO/MOKPTrainer.py`, and `POCCO-C/MOCVRP/POMO/MOCVRPTrainer.py` are the active POMO trainers invoked by `train_*.py` in each task folder (`F1`, `F2`, `F3`).
2. `POCCO-W/MOTSP/POMO/test_motsp_n{20,50,100,150}.py` directly instantiate `TSPTester` -> `MOTSPModel` -> `TSP_Decoder` (`MOTSPModel.py:216-221`) using `model_params` without `'num_experts'`/`'topk'`, and point `model_load['path']` to absent `'./result/train__tsp_mix'` (`F4`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** For variable-length problems like MOKP and MOCVRP where rollout lengths $|\pi_w| \neq |\pi_l|$ within the same batch (finished trajectories emit dummy padded steps), dividing $\log p_\theta(\pi_w) - \log p_\theta(\pi_l)$ by batch-max `prob_list.shape[2]` does not equal $\frac{\log p_\theta(\pi_w)}{|\pi_w|} - \frac{\log p_\theta(\pi_l)}{|\pi_l|}$ in Eq. (5). Hardcoding `3.5` in `POCCO-C/MOTSP_3obj` is directly non-equivalent to stated $\beta = 4.5$.
2. **Appendix / Footnote / Config Disclosure:** Page 9 and Appendix E (p. 20) explicitly state $\beta = 4.5$ for tri-objective tasks without disclosing `3.5` in `POCCO-C/MOTSP_3obj`, and never disclose adding `aux_loss` in `POCCO-W/MOTSP_3obj` (conversely, omitting `aux_loss` in the other 7 trainers matches Eq. 5).
3. **Wrapper / Helper-Only Misuse:** All coordinates are inside the top-level trainer and test scripts (`MOTSPTrainer*.py`, `MOKPTrainer.py`, `MOCVRPTrainer.py`, `test_motsp_n*.py`).

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `POCCO-W/MOTSP_3obj/POMO/MOTSPTrainer_3obj.py:302-303` adds an unstated `self.model.aux_loss` term (absent from Eq. 5 and Algorithm 1; the other 7 trainers comment it out and conform to Eq. 5).
  - `POCCO-C/MOTSP_3obj/POMO/MOTSPTrainer_3obj.py:225` hardcodes `3.5` instead of stated tri-objective `4.5` (bi-objective `3.5` matches Sec. 4.1).
  - `MOKPTrainer.py:261-262` and `MOCVRPTrainer.py:215-216` divide `log_pair_pro` by batch-max `prob_list.shape[2]` instead of per-trajectory $|\pi|$.
  - Four `POCCO-W/MOTSP/POMO/test_motsp_n*.py` scripts omit `'num_experts'`/`'topk'` from `model_params`, and `POCCO-W` lacks checkpoints.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Instantiating `POCCO-W/MOTSP/POMO/MOTSPModel` with `test_motsp_n100.model_params` deterministically raises `KeyError: 'num_experts'`.
  - Comparing Eq. (5) against `MOKPTrainer.py:261-262` on two rollouts with $|\pi_w|=12, |\pi_l|=20$ (`prob_list.shape[2]=20`) yields different preference-margin magnitudes whenever $|\pi_w| \neq |\pi_l|$.
  - *(Note on RECLAIM attribution: RECLAIM's 3 `POCCO-W` Bi-TSP50 runs are classified **off-target** because `POCCO-W/MOTSP` matches Eq. 5 (`aux_loss` absent), uses stated bi-objective `beta = 3.5`, and has fixed tour length $|\pi| = n$.)*
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Script Crash`.** Under the 1-GPU / 2-hour bundled-asset budget, the shipped `POCCO-W` MOTSP test scripts crash out-of-the-box with `KeyError` (`num_experts`, `topk`) and zero `POCCO-W` trained checkpoints are released.
