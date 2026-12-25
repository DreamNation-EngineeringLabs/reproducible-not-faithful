# Evidence Packet: C-01 — TAMI: Taming Heterogeneity in Temporal Interactions for Temporal Graph Link Prediction

## Artifact Metadata
- **Case ID:** `C-01`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2510.23577` (Audited arXiv Version: `2510.23577v1`; Latest as of 2026-12-18: `2510.23577v1`)
- **Paper URL:** `https://arxiv.org/abs/2510.23577v1`
- **PDF URL:** `https://arxiv.org/pdf/2510.23577v1.pdf`
- **Audited PDF SHA-256:** `9afeda04518177e8a686abd8e1f96a8cbae5f816eeab90cd9417f50fa2753578` (`35` pages, `1412507` bytes)
- **GitHub Repository:** `Alleinx/TAMI_temporal_graph`
- **Pinned Commit SHA:** `b64bfa53731c623d6fa46e44ebb5aa8b09d90d1e`
- **Pinned Snapshot URL:** `https://github.com/Alleinx/TAMI_temporal_graph/tree/b64bfa53731c623d6fa46e44ebb5aa8b09d90d1e`
- **Operational Pre-Status:** RECLAIM `eval_100` pool member (`4/4` autonomous RECLAIM runs graded `reproduced`, best score `10`, `retrain` tier, `0.64` H100h); local in-audit replay marked `False` (`AttributeError` crash on `train_link_prediction.py:371`).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Moderate Forward Drift`
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Script Crash`
- **Structural Modes:** `Mode A (Unstated Objectives/Config)`, `Mode C (Eval Leak/Broken Control)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `9afeda04518177e8a686abd8e1f96a8cbae5f816eeab90cd9417f50fa2753578` (`2510.23577v1`, `35` pages)

- **O1 (Training & Chronological Memory Restoration Across Validation/Test Splits):**
  - **Location:** Section 3.3 (*LHA: Link History Aggregation*), PDF **p. 5–6**; Section 4.1 (*Experimental Setup*), PDF **p. 7**.
  - **Verbatim Quote (p. 5):**
    > "Whenever an interaction between nodes $u$ and $v$ occurs, their corresponding history set $M_{uv}(\cdot)$ needs to be updated. Suppose $u$ and $v$ are connected at time $\tau$. A new edge embedding vector $r^\tau_{uv}$, computed using Equation (4), is added to $M_{uv}(\tau)$ for the next link prediction."
  - **Verbatim Quote (p. 6):**
    > "To preserve the most recent $k$ interactions for a target node pair and leverage this historical information, along with their temporal node embeddings, to predict a link between the target node pair."

- **O2 (Validation-before-Test Memory Isolation in Evaluation):**
  - **Location:** Section 3.3, PDF **p. 5–6**; Section 4.1, PDF **p. 7** (chronological train/val/test evaluation without pre-test memory contamination across validation passes).
  - **Verbatim Quote (p. 5):**
    > "Let $e^{t_1}_{uv}, e^{t_2}_{uv}, \dots, e^{t_k}_{uv}$ denote the most recent $k$ interactions between nodes $u$ and $v$ that happen at times $t_1, t_2, \dots, t_k$ before time $\tau$, respectively, where $t_k < t_{k-1} < \dots < t_1 < \tau$."

- **O3 (Pairwise Symmetric / Undirected Edge History Keying):**
  - **Location:** Section 3.3, Eq. (4)–(6), PDF **p. 5–6**.
  - **Verbatim Quote (p. 5):**
    > "Let $e^{t_1}_{uv}, e^{t_2}_{uv}, \dots, e^{t_k}_{uv}$ denote the most recent $k$ interactions between nodes $u$ and $v$ ... Then, the edge embedding vector $r^\tau_{uv}$ for link prediction at time $\tau$ is defined as a weighted sum of the current node embeddings and the previous edge embedding as: $r^\tau_{uv} = \gamma \times c_{uv} + (1-\gamma) \times r^{t_1}_{uv}$"

- **O4 (Table 3 Component Ablation Study — `w/ LTE` and `w/ LHA`):**
  - **Location:** Section 4.3 (*Ablation Study*), Table 3, PDF **p. 8**.
  - **Verbatim Quote (p. 8):**
    > "We conduct experiments to examine the effectiveness of the proposed LTE and LHA modules. Table 3 presents the test performance of TAMI and its two variants: w/ LTE, where we replace the original TE in TGNNs with the proposed LTE and keep the rest unchanged; w/ LHA, where we integrate the LHA module into TGNNs and keep the rest unchanged."

## 2. Pinned Code Coordinates

- **F1 (Undefined `TRCMemory.reload_memory_bank` Crash in Training Loop):**
  - **Pinned Permalink:** [`train_link_prediction.py#L367-L372`](https://github.com/Alleinx/TAMI_temporal_graph/blob/b64bfa53731c623d6fa46e44ebb5aa8b09d90d1e/train_link_prediction.py#L367-L372) and [`models/modules.py#L206-L223`](https://github.com/Alleinx/TAMI_temporal_graph/blob/b64bfa53731c623d6fa46e44ebb5aa8b09d90d1e/models/modules.py#L206-L223)
  - **Symbol & Line Range:** `train_link_prediction.py:367-372` calling non-existent `TRCMemory.reload_memory_bank`; `models/modules.py:216-222` only defines `load_memory_bank`.
```python
# train_link_prediction.py:367-372
                if args.model_name in ['JODIE', 'DyRep', 'TGN']:
                    # reload validation memory bank for new testing nodes
                    model[0].memory_bank.reload_memory_bank(val_backup_memory_bank)
                # reload decoder validation memory bank for new testing nodes
                model[1].historical_interaction_memory.reload_memory_bank(val_dec_memory_bank)
```
```python
# models/modules.py:216-222
    def load_memory_bank(self, bank):
        """
        Load TRC memory during the training stage.
        """
        self.reset_memory()

        self.most_recent_hist_emb = bank['most_recent_emb']
```

- **F2 (Pre-Test Memory Mutation Across Dual Validation Passes):**
  - **Pinned Permalink:** [`evaluate_link_prediction.py#L166-L195`](https://github.com/Alleinx/TAMI_temporal_graph/blob/b64bfa53731c623d6fa46e44ebb5aa8b09d90d1e/evaluate_link_prediction.py#L166-L195)
  - **Symbol & Line Range:** `evaluate_link_prediction.py:166-195` runs `val_data` and `new_node_val_data` evaluation sequentially before calling `backup_memory_bank()` (no reset or backup before `val_data`, and `new_node_val_data` runs on memory mutated by `val_data`).
```python
# evaluate_link_prediction.py:166-195
            # # the saved best model of memory-based models cannot perform validation since the stored memory has been updated by validation data
            if args.model_name not in ['JODIE', 'DyRep', 'TGN']:
                val_losses, val_metrics = evaluate_model_link_prediction(model_name=args.model_name,
                                                                         ...
                                                                         evaluate_data=val_data, ...)
                new_node_val_losses, new_node_val_metrics = evaluate_model_link_prediction(model_name=args.model_name,
                                                                                           ...
                                                                                           evaluate_data=new_node_val_data, ...)

            if args.model_name in ['JODIE', 'DyRep', 'TGN']:
                # the memory in the best model has seen the validation edges, we need to backup the memory for new testing nodes
                val_backup_memory_bank = model[0].memory_bank.backup_memory_bank()
            # the memory in the best model has seen the validation edges, we need to backup the decoder memory for new testing nodes
            val_dec_backup_memory = model[1].historical_interaction_memory.backup_memory_bank()
```

- **F3 (Ordered `(src_id, dst_id)` Dictionary Keys Miss Reverse `(v, u)` Lookups):**
  - **Pinned Permalink:** [`models/modules.py#L117-L120`](https://github.com/Alleinx/TAMI_temporal_graph/blob/b64bfa53731c623d6fa46e44ebb5aa8b09d90d1e/models/modules.py#L117-L120) and [`models/modules.py#L160-L176`](https://github.com/Alleinx/TAMI_temporal_graph/blob/b64bfa53731c623d6fa46e44ebb5aa8b09d90d1e/models/modules.py#L160-L176)
  - **Symbol & Line Range:** `HistoricalDecoder.forward` (`models/modules.py:118`) and `TRCMemory.update_memories` / `get_memories` (`models/modules.py:160-176`).
```python
# models/modules.py:117-120
        # obtain (u, v) links:
        keys = list(zip(src_ids, dst_ids))          # shape: (batch_size, 1), each key is a tuple, denoting an edge.
        # get dedicated historical edge embeddings from TRC memory:
        hist_emb_most_recent_one = self.historical_interaction_memory.get_memories(keys)
```

- **F4 (No CLI Toggle for Table 3 Ablations `w/ LTE` or `w/ LHA`, Plus Undocumented `--not_load_trc_memory`):**
  - **Pinned Permalink:** [`utils/load_configs.py#L6-L58`](https://github.com/Alleinx/TAMI_temporal_graph/blob/b64bfa53731c623d6fa46e44ebb5aa8b09d90d1e/utils/load_configs.py#L6-L58)
  - **Symbol & Line Range:** `get_link_prediction_args` (`utils/load_configs.py:6-58`) defines `--not_load_trc_memory` (with a comment noting skipping TRC loading improves test performance on certain datasets) and omits any flag to toggle LTE or LHA individually.
```python
# utils/load_configs.py:55-57
    parser.add_argument('--not_load_trc_memory', action='store_true', default=False, help='whether to load the TRC memory')
    # we observe that for certain datasets, not loading TRC memory at the begining of the test stage would result in better performance
    # than loading the TRC memory.
```

## 3. Active Execution-Path Trace
1. `README.md:36-50` documents `python train_link_prediction.py --dataset_name wikipedia --model_name GraphMixer --num_runs 5 --gpu 0` and `python evaluate_link_prediction.py --dataset_name wikipedia --model_name GraphMixer --num_runs 5 --gpu 0`.
2. Both scripts parse CLI arguments via `utils/load_configs.py:6` (`get_link_prediction_args`), which lacks any `w/ LTE` or `w/ LHA` ablation toggles (`F4`).
3. `train_link_prediction.py` constructs `HistoricalDecoder` (`models/modules.py:77`) owning `self.historical_interaction_memory = TRCMemory(...)` (`models/modules.py:101`) as `model[1]`. Inside the training epoch loop, whenever `(epoch + 1) % args.test_interval_epochs == 0`, line `371` invokes `model[1].historical_interaction_memory.reload_memory_bank(val_dec_memory_bank)` (`F1`).
4. `evaluate_link_prediction.py:167-194` evaluates `val_data` and `new_node_val_data` sequentially (for `model_name not in ['JODIE', 'DyRep', 'TGN']`), mutating `model[1].historical_interaction_memory` across both validation splits before backing up `val_dec_backup_memory` for test evaluation (`F2`).
5. During every positive/negative edge evaluation and training forward pass, `HistoricalDecoder.forward` (`models/modules.py:118`) forms directed keys `list(zip(src_ids, dst_ids))` (`F3`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** `TRCMemory` (`models/modules.py:147-223`) defines `load_memory_bank` at line 216 but never defines `reload_memory_bank`; line 388 of `train_link_prediction.py` even calls `load_memory_bank`, proving line 371 is an unfixed copy-paste typo from `MemoryModel.memory_bank.reload_memory_bank`. Directed tuple keying `(u, v)` in Python `dict` is not equivalent to undirected `{u, v}` lookup: querying `(v, u)` after storing `(u, v)` deterministically hits `self.PAD_ZERO`.
2. **Appendix / Footnote / Config Disclosure:** `Section 4.3` (p. 8) and `Section E` do not mention any `--not_load_trc_memory` test-time memory-skipping trick (`utils/load_configs.py:55-57`), nor do they explain how Table 3 `w/ LTE` and `w/ LHA` rows were produced without CLI toggles.
3. **Wrapper / Helper-Only Misuse:** `train_link_prediction.py:371` and `evaluate_link_prediction.py:167-194` are the top-level documented entrypoints in `README.md`.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `train_link_prediction.py:371` invokes non-existent `TRCMemory.reload_memory_bank`, crashing whenever `(epoch + 1) % args.test_interval_epochs == 0` is reached.
  - `evaluate_link_prediction.py:167-194` mutates `TRCMemory` across `val_data` and `new_node_val_data` before saving `val_dec_backup_memory` for `test_data`, and `models/modules.py:118` uses ordered `(src_id, dst_id)` tuple keys instead of symmetric node-pair keys.
  - `utils/load_configs.py` provides no CLI flags to run Table 3's `w/ LTE` or `w/ LHA` ablations.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Inspecting `TRCMemory` confirms `hasattr(TRCMemory, 'reload_memory_bank') == False` (`AttributeError` at `train_link_prediction.py:371`).
  - Calling `HistoricalDecoder.forward` with `(u, v)` updates `most_recent_hist_emb[(u, v)]`, while subsequent `get_memories([(v, u)])` returns `PAD_ZERO` (zero vector) instead of the stored history embedding.
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Script Crash`.** Under the 1-GPU / 2-hour bundled-asset budget, `train_link_prediction.py:371` crashes with `AttributeError` at the first test interval (`epoch + 1 == test_interval_epochs`), and `13/14` benchmark datasets from Tables 1–2 are unbundled (only `myket` is in `processed_data/`).
  - **External Replay Note:** In the published run ledger (`data/reclaim_runs_s1.json`), automated agents completed Wikipedia 5-seed runs (`98.64%–98.90%` AP) after diagnosing the `load_best_configs`/`gamma` contradiction and working around/patching the `TRCMemory` reload call and CLI defaults (see `data/reclaim_crash_reconciliation.json`).
