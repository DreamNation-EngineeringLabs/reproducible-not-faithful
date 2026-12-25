# Evidence Packet: C-05 — PhysioWave: A Multi-Scale Wavelet-Transformer for Physiological Signal Representation

## Artifact Metadata
- **Case ID:** `C-05`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2506.10351` (Audited arXiv Version: `2506.10351v1`; Latest as of 2026-12-18: `2506.10351v4`)
- **Paper URL:** `https://arxiv.org/abs/2506.10351v1`
- **PDF URL:** `https://arxiv.org/pdf/2506.10351v1.pdf`
- **Audited PDF SHA-256:** `d7528d809c2ae9bf77c1d0fd9b8aad345e52b1fdc30a0fa35051612a67ca99d3` (`22` pages, `1881621` bytes)
- **GitHub Repository:** `ForeverBlue816/PhysioWave`
- **Pinned Commit SHA:** `3c8711fc422e55cdc8f6ec290f1dcb02aa3974de`
- **Pinned Snapshot URL:** `https://github.com/ForeverBlue816/PhysioWave/tree/3c8711fc422e55cdc8f6ec290f1dcb02aa3974de`
- **Operational Pre-Status:** RECLAIM `eval_100` pool member (`2/4` autonomous RECLAIM runs graded `reproduced`, best score `8`, `run` tier, `1.0` H100h); local in-audit replay marked `False` (`1.78M`-sample multi-GPU pretraining corpus and downstream EPN-612 raw dataset unbundled).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Major Forward Violation`
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Retrain/Data`
- **Structural Modes:** `Mode A (Unstated Objectives/Config)`, `Mode B (Ghost/Disabled/Mis-Targeted Mechanism)`, `Mode C (Eval Leak/Broken Control)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `d7528d809c2ae9bf77c1d0fd9b8aad345e52b1fdc30a0fa35051612a67ca99d3` (`2506.10351v1`, `22` pages)

- **O1 (Algorithm 1 Per-Patch Wavelet Spectral Energy Frequency-Guided Masking):**
  - **Location:** Section 2.2 (*Frequency-guided Masking and Tokenisation*), Algorithm 1, PDF **p. 6–7**.
  - **Verbatim Quote (p. 6):**
    > "The multi-band feature map $\operatorname{Spec}(X)$ from Eq. (12) is first sliced along the time axis into $N = \lfloor T/w \rfloor$ non-overlapping segments of length $w$, yielding a patch array of shape $\mathbb{R}^{N \times w}$ for each signal. In the next step, the FFT is applied to each patch to capture its frequency components. The energy of each patch in the frequency domain is then computed, which serves as an indicator of its importance."

- **O2 (Subject-Level Train/Validation/Test Partitioning Preventing Subject Leakage):**
  - **Location:** Section 3.1 (*Datasets and Training Settings — Downstream Tasks and Evaluation Protocol*), PDF **p. 8**.
  - **Verbatim Quote (p. 8):**
    > "Each benchmark is split by subject into 6:2:2 train/validation/test partitions to prevent subject leakage."

- **O3 (Smooth-L1 Pretraining Reconstruction Loss and 8-Layer, 8-Head Transformer Decoder):**
  - **Location:** Section 2.3 (*Patch-level reconstruction loss*), Eq. (14), PDF **p. 7**; Appendix Tables 4 and 5, PDF **p. 16**.
  - **Verbatim Quote (p. 7):**
    > "A deliberately shallow decoder then projects the latent width to $D_{\text{dec}}$, refines it with $L_{\text{dec}}$ vanilla Transformer blocks, and uses a final linear head to reconstruct every element of each patch, yielding $\hat{P} \in \mathbb{R}^{N \times w}$ ... The model is trained to minimise the mean Smooth-L1 discrepancy over only the masked patches: $\mathcal{L} = \frac{1}{|M|}\sum_{n\in M} \operatorname{SmoothL1}(\hat{p}_n, p_n)$ (14)"
  - **Verbatim Quote (p. 16, Tables 4 & 5, `v1`):**
    > "Decoder embed dim: `256` / Decoder depth / heads: `8 / 8`"
  - *(Note: `arXiv:2506.10351v4`, the NeurIPS 2025 camera-ready, updated Tables 4–5 to a `[256]` GELU MLP `Reconstruction Head` matching `model.py:173-178`, while keeping Sec. 2.3 prose on $L_{\text{dec}}$ Transformer blocks and Eq. (14) `SmoothL1` unchanged.)*

## 2. Pinned Code Coordinates

- **F1 (`frequency_guided_masking` Applies 1D `rfft` Across the Token Sequence Axis + `F.interpolate(..., size=L)`):**
  - **Pinned Permalink:** [`model.py#L364-L413`](https://github.com/ForeverBlue816/PhysioWave/blob/3c8711fc422e55cdc8f6ec290f1dcb02aa3974de/model.py#L364-L413)
  - **Symbol & Line Range:** `BERTWaveletTransformer.frequency_guided_masking` (`model.py:364-413`) permutes `[B, L, D]` to `[B, D, L]`, takes `torch.fft.rfft(tokens_reshaped, dim=2)` across the `L` token-position axis (generating `L//2 + 1` bins), sums over embedding dimension `D`, and linearly stretches `L//2 + 1` bins back to `L` via `F.interpolate(..., size=L)` instead of computing per-patch spectral energy.
```python
# model.py:383-392
        # Calculate frequency domain importance
        tokens_reshaped = tokens.permute(0, 2, 1)
        tokens_fft = torch.abs(torch.fft.rfft(tokens_reshaped, dim=2))
        importance_scores = torch.sum(tokens_fft, dim=1)

        # Interpolate to original length
        importance_full = F.interpolate(
            importance_scores.unsqueeze(1), size=L,
            mode='linear', align_corners=True
        ).squeeze(1)
```

- **F2 (Test-Subject Leakage into Training Split in Original Sept-2025 `EMG/epn_finetune.py`):**
  - **Pinned Permalink:** [`EMG/epn_finetune.py#L148-L160`](https://github.com/ForeverBlue816/PhysioWave/blob/3c8711fc422e55cdc8f6ec290f1dcb02aa3974de/EMG/epn_finetune.py#L148-L160) *(present since the original NeurIPS 2025 upload `0f8520bbff7b` on `2025-09-29`, predating RECLAIM's Sept 2026 runs and unchanged at pinned commit `3c8711fc422e`)*
  - **Symbol & Line Range:** `process_testing_json` (`EMG/epn_finetune.py:148-159`). Every testing-directory user routes its first 10 `trainingSamples` per gesture into `train_data` and only the remaining samples into `test_data` (`if i < 10: train_data.append(...) else: test_data.append(...)`), placing test subjects into the training set. *(Note: `EMG/emg_downstream_prep.py` was added on `2026-11-06` in commit `a6664ddf39e0` for the TPAMI follow-up PhysioWave-T—postdating RECLAIM—and mirrors this exact split; our executable witness and primary claim therefore cite `EMG/epn_finetune.py`.)*
```python
# EMG/epn_finetune.py:148-159 (original 2025-09-29 commit 0f8520bbff7b)
        # Split samples: first 10 for training, rest for testing
        for gesture, samples in gesture_map_data.items():
            for i, sample in enumerate(samples):
                emg, label = extract_emg_signal(sample, seq_len)
                if label == 6:  # Skip invalid gestures
                    continue
                if i < 10:
                    train_data.append(emg)
                    train_labels.append(label)
                else:
                    test_data.append(emg)
                    test_labels.append(label)
```

- **F3 (MSE Pretraining Loss vs. Eq. (14) `SmoothL1` and MLP `ReconstructionHead` vs. Tables 4–5 8L8H Decoder):**
  - **Pinned Permalink:** [`pretrain.py#L67-L71`](https://github.com/ForeverBlue816/PhysioWave/blob/3c8711fc422e55cdc8f6ec290f1dcb02aa3974de/pretrain.py#L67-L71) and [`model.py#L172-L178`](https://github.com/ForeverBlue816/PhysioWave/blob/3c8711fc422e55cdc8f6ec290f1dcb02aa3974de/model.py#L172-L178)
  - **Symbol & Line Range:** `compute_masked_reconstruction_loss` (`pretrain.py:70`) computes `F.mse_loss(masked_pred, masked_target)` rather than `F.smooth_l1_loss`, and `BERTWaveletTransformer.__init__` (`model.py:173-178`) constructs an MLP `ReconstructionHead(embed_dim=embed_dim, patch_dim=self.patch_dim, hidden_dims=[embed_dim], dropout=dropout)` instead of an 8-layer, 8-head Transformer decoder.
```python
# pretrain.py:67-71
        masked_pred = pred_patches[mask]
        masked_target = target_patches[mask]
        
        loss = F.mse_loss(masked_pred, masked_target)
        return loss
```

## 3. Active Execution-Path Trace
1. `pretrain.py:106` calls `self.model(x, mask_ratio=mask_ratio, task='pretrain')` -> `BERTWaveletTransformer.forward` (`model.py:734-737`) -> `forward_pretrain` (`model.py:677-680`), which calls `self.frequency_guided_masking(...)` (`F1`), encodes with `self.encoder`, and predicts via `self.task_heads['pretrain']` (`F3`).
2. `pretrain.py:107` calls `self.compute_masked_reconstruction_loss(pred_patches, target_patches, mask)`, computing `F.mse_loss` (`F3`).
3. Downstream EPN-612 preparation in `EMG/epn_finetune.py:148-159,185` (original Sept 29, 2025 commit `0f8520bbff7b`, predating RECLAIM) assigns the first 10 samples per gesture from every testing user to `train_data` and the rest to `test_data` (`F2`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Taking `rfft` along the token-index axis `dim=2` of `[B, D, L]` and stretching `L//2 + 1` frequency bins back to `L` via linear interpolation maps low-frequency bin magnitudes onto the left half of the sequence and high-frequency bin magnitudes onto the right half—an index-coordinate artifact unrelated to per-patch wavelet spectral energy in Algorithm 1. `F.mse_loss` and `F.smooth_l1_loss` are non-equivalent objectives, and an MLP `ReconstructionHead` lacks the 8-layer Transformer decoder blocks of Tables 4–5.
2. **Appendix / Footnote / Config Disclosure:** Exclusion #2 requires explicit disclosure in the audited manuscript itself. Section 3.1 (p. 8) of `arXiv:2506.10351v1` (and `v4`) explicitly claims *"split by subject into 6:2:2 train/validation/test partitions to prevent subject leakage"*, directly contradicting the original Sept 2025 `EMG/epn_finetune.py` split. The later Nov 6, 2026 docstring in `EMG/emg_downstream_prep.py:14-19` (added for the TPAMI follow-up PhysioWave-T, stating *"test users are seen in training (user-dependent)"*) postdates both the audited NeurIPS 2025 paper and RECLAIM's Sept 2026 runs, so it does **not** trigger Exclusion #2.
3. **Wrapper / Helper-Only Misuse:** All three discrepancies reside directly in the top-level `pretrain.py`, `BERTWaveletTransformer.forward_pretrain`, and original Sept 2025 `EMG/epn_finetune.py` script.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `BERTWaveletTransformer.frequency_guided_masking` (`model.py:384-392`) applies `torch.fft.rfft` over the token-sequence axis and linearly interpolates `L//2 + 1` spectral bins back to `L` rather than computing per-patch wavelet energy.
  - `EMG/epn_finetune.py:148-159` (Sept 2025 commit `0f8520bbff7b`) routes test users' first 10 samples per gesture into `train_data`.
  - `pretrain.py:70` uses `F.mse_loss` vs. Eq. (14) `SmoothL1`, and `model.py:173-178` uses an MLP `ReconstructionHead` vs. Tables 4–5's 8L8H decoder.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Running `frequency_guided_masking` with `importance_ratio=1.0` on a synthetic tensor with a zero-DC Nyquist alternating signal placed strictly on the **left** (`positions 0..7`, identically `0.0` on `8..31`) masks all 8 positions strictly inside the zero-signal **right** region (`positions >= 8`), directly proving that sequence-axis `rfft` + `F.interpolate` maps FFT bin index onto token coordinate index unrelated to per-patch wavelet energy.
  - Executing unmodified `EMG/epn_finetune.py::process_testing_json` on 4 synthetic `testingJSON` users (15 `trainingSamples` per gesture) places each testing user's first 10 samples into `train_data` and remaining 5 into `test_data` (`40` train / `20` test rows; `4/4` synthetic test users leaked; in full EPN-612, all 306 testing users leak).
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Retrain/Data`.** Under the 1-GPU / 2-hour bundled-asset budget, re-scoring Tables 1–5 requires multi-GPU pretraining on 1.78M physiological signal samples and downloading external ECG/EMG corpora (none bundled in the repository).
