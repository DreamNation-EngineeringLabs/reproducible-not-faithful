# Evidence Packet: C-07 — GeneFlow: Translation of Single-cell Gene Expression to Histopathological Images via Rectified Flow

## Artifact Metadata
- **Case ID:** `C-07`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2511.00119` (Audited arXiv Version: `2511.00119v1`; Latest as of 2026-12-18: `2511.00119v1`)
- **Paper URL:** `https://arxiv.org/abs/2511.00119v1`
- **PDF URL:** `https://arxiv.org/pdf/2511.00119v1.pdf`
- **Audited PDF SHA-256:** `5fdeb09eafbe6d37fd687665186c7637356bafc9983979df5f4de7dd92a6d16e` (`34` pages, `39678415` bytes)
- **GitHub Repository:** `wangmengbo/GeneFlow`
- **Pinned Commit SHA:** `77064e6bed3ae1c1e9cc50c53d86ce0674656fa0`
- **Pinned Snapshot URL:** `https://github.com/wangmengbo/GeneFlow/tree/77064e6bed3ae1c1e9cc50c53d86ce0674656fa0`
- **Operational Pre-Status:** RECLAIM `eval_100` pool member (`1/3` autonomous RECLAIM runs graded `reproduced`, best score `8`, `retrain` tier, `12.0` H100h); local in-audit replay marked `True` (reduced RF trend ran, while full `rectified_generate.py` crashes on missing `rectified_utils`).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Major Forward Violation`
- **Reverse Manuscript Drift:** `No`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Script Crash`
- **Structural Modes:** `Mode A (Unstated Objectives/Config)`, `Mode B (Ghost/Disabled/Mis-Targeted Mechanism)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `5fdeb09eafbe6d37fd687665186c7637356bafc9983979df5f4de7dd92a6d16e` (`2511.00119v1`, `34` pages)

- **O1 ($L_1$ Sparsity Regularization on First Linear Layer Weights $W_1$):**
  - **Location:** Section 3.1 (*GeneFlow Architecture*), PDF **p. 4**.
  - **Verbatim Quote (p. 4):**
    > "where $\lambda = 0.001$ is a regularization parameter and $W_1$ represents the weights of the first layer in the encoder, encouraging sparsity in gene utilization."

- **O2 (Sinusoidal Path Velocity $v^*(x(t), t)$ Including $-\frac{d\epsilon_t}{dt}$ and Noise Schedule $\sigma(t) \in [0.002, 80.0]$):**
  - **Location:** Section 3.2 (*Generative Modeling With Rectified Flow*), Eq. (8)–(10), PDF **p. 5**.
  - **Verbatim Quote (p. 5):**
    > "For each data point $x_1$, we construct a sinusoidal interpolation path with small stochastic perturbation $\epsilon_t = (1-t)\sigma z$, where $\sigma = 0.05$ and $z \sim \mathcal{N}(0, I)$:
    > $x(t) = \sin(t\pi/2) x_1 + (1 - \sin(t\pi/2))\text{noise} + \epsilon_t,$ (8)
    > $v^*(x(t), t) = \frac{dx(t)}{dt} = (x_1 - \text{noise})\frac{\pi}{2}\cos(t\pi/2) - \frac{d\epsilon_t}{dt},$ (9)
    > ... A noise schedule $\sigma(t) = \sigma_{\min} + (\sigma_{\max} - \sigma_{\min})(1-t)$, $\sigma_{\min} = 0.002$, $\sigma_{\max} = 80.0$, controls noise magnitude along the trajectory."

- **O3 (Adaptive 5th-Order Dormand–Prince ODE Inference Integrator):**
  - **Location:** Section 3.2, PDF **p. 5**.
  - **Verbatim Quote (p. 5):**
    > "During inference, we solve the ODE using a fifth-order Runge–Kutta integrator [33] with adaptive step size, ensuring accurate, stable transformation of initial noise into high-resolution H&E or multi-channel (e.g., DAPI) histological images."

## 2. Pinned Code Coordinates

- **F1 (`rectified_train.py` Applies $L_1$ Penalty to `encoder[0].weight` = `nn.LayerNorm`, Not $W_1$, and Crashes if `use_layer_norm=False`):**
  - **Pinned Permalink:** [`rectified/rectified_train.py#L322-L333`](https://github.com/wangmengbo/GeneFlow/blob/77064e6bed3ae1c1e9cc50c53d86ce0674656fa0/rectified/rectified_train.py#L322-L333) and [`src/single_model.py#L86-L100`](https://github.com/wangmengbo/GeneFlow/blob/77064e6bed3ae1c1e9cc50c53d86ce0674656fa0/src/single_model.py#L86-L100)
  - **Symbol & Line Range:** `rectified_train.py:322-333` computes `torch.sum(torch.abs(model.rna_encoder.encoder[0].weight)) * 0.001`. In `RNAEncoder.__init__` (`src/single_model.py:86-100`), when `self.use_layer_norm` is `True` (default), `encoder[0]` is `nn.LayerNorm(prev_dim)` (1D gain vector), leaving linear $W_1$ inside `encoder[1]` (`ResidualBlock` or `nn.Linear`) completely unpenalized; when `use_layer_norm=False`, `encoder[0]` is a `ResidualBlock` with no `.weight` attribute (`AttributeError`).
```python
# rectified/rectified_train.py:327-333
                else:
                    v_pred = model(x_t, t, gene_expr, gene_mask)
                    if isinstance(model, DDP):
                        l1_penalty = torch.sum(torch.abs(model.module.rna_encoder.encoder[0].weight)) * 0.001
                    else:
                        l1_penalty = torch.sum(torch.abs(model.rna_encoder.encoder[0].weight)) * 0.001

                base_loss = rectified_flow.loss_fn(v_pred, target_velocity) + l1_penalty
```
```python
# src/single_model.py:86-100
        for i, hidden_dim in enumerate(hidden_dims):
            if self.use_layer_norm:
                layers.append(nn.LayerNorm(prev_dim))
            if self.use_residual_blocks:
                layers.append(ResidualBlock(prev_dim, hidden_dim, dropout))
            else:
                layers.extend([nn.Linear(prev_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout)])
            prev_dim = hidden_dim
        self.encoder = nn.Sequential(*layers)
```

- **F2 (`RectifiedFlow.sample_path` Drops $d\epsilon_t/dt$ From Eq. (9) and Leaves `noise_schedule(t)` $\in [0.002, 80]$ Unused in $x_t$):**
  - **Pinned Permalink:** [`rectified/rectified_flow.py#L28-L39`](https://github.com/wangmengbo/GeneFlow/blob/77064e6bed3ae1c1e9cc50c53d86ce0674656fa0/rectified/rectified_flow.py#L28-L39) and [`rectified/rectified_flow.py#L83-L96`](https://github.com/wangmengbo/GeneFlow/blob/77064e6bed3ae1c1e9cc50c53d86ce0674656fa0/rectified/rectified_flow.py#L83-L96)
  - **Symbol & Line Range:** GeneFlow p. 5 explicitly specifies $\sigma = 0.05$ for $\epsilon_t = (1-t)\sigma z$ in Eq. (8), so `noise_level = (1 - t_expanded) * 0.05` (line 83) matches Eq. (8). However, `self.noise_schedule(t)` (`sigma_min = 0.002`, `sigma_max = 80.0`, line 39) is returned as `"sigma_t"` without affecting `x_t`, and `velocity` (line 89) omits the $-\frac{d\epsilon_t}{dt}$ term printed in Eq. (9) (note Eq. (9) itself also prints $-\frac{d\epsilon_t}{dt}$ instead of $+\frac{d\epsilon_t}{dt}$ given $+\epsilon_t$ in Eq. (8)). *(Post-publication notes: in GitHub Issue `#3` on 2026-03-13, co-author `shouryaverma` disclosed omitting the `d(eps_t)/dt` velocity term by default due to mixed dataset results; in Issue `#2` on 2026-08-01, pretrained checkpoints were uploaded to Hugging Face, though `rectified_generate.py:27` still fails importing missing `rectified_utils`.)*
```python
# rectified/rectified_flow.py:83-96
        noise_level = (1 - t_expanded) * 0.05
        stochastic_noise = torch.randn_like(x_1) * noise_level
        x_t = x_t + stochastic_noise
        
        velocity = (x_1 - noise) * (math.pi / 2) * torch.cos(t_expanded * (math.pi / 2))
        
        return {
            "x_t": x_t,
            "velocity": velocity,
            "noise": noise,
            "sigma_t": self.noise_schedule(t_expanded)
        }
```

- **F3 (Custom DOPRI5 Stage-7 Reuses `a[5]` Instead of `b`, Forcing $|x_6 - x_7| \equiv 0$, and `rectified_generate.py` Crashes on Missing `rectified_utils`):**
  - **Pinned Permalink:** [`rectified/rectified_flow.py#L248-L270`](https://github.com/wangmengbo/GeneFlow/blob/77064e6bed3ae1c1e9cc50c53d86ce0674656fa0/rectified/rectified_flow.py#L248-L270) and [`rectified/rectified_generate.py#L27`](https://github.com/wangmengbo/GeneFlow/blob/77064e6bed3ae1c1e9cc50c53d86ce0674656fa0/rectified/rectified_generate.py#L27)
  - **Symbol & Line Range:** `DOPRI5Solver._dormand_prince_step` (`rectified/rectified_flow.py:249-268`) computes `x_final = x + dt * sum(self.a[5][j] * k[j] for j in range(5))` (reusing stage-6 row `a[5]` rather than `b`), so stage-7 evaluates the exact same state as stage-6 (`|x_6 - x_7| == 0.0`). While the 5th-order update `x_next` (lines 258–260) uses `self.b[0..5]`, the embedded 4th-order solution `x_next_star` (lines 263–265) consumes the corrupted stage-7 derivative `k[6]` via `self.b_star[6]`, distorting the adaptive step-size error estimate `error = x_next - x_next_star` (line 268).
```python
# rectified/rectified_flow.py:248-260
            # Compute final stage (7th stage)
            x_final = x.clone()
            for j in range(5):
                x_final = x_final + dt * self.a[5][j] * k[j]
            
            t_final = t + dt
            t_final_batch = torch.ones(batch_size, device=device) * t_final
            k.append(self.model(x_final, t_final_batch, rna_expr))
            
            # Compute 5th order solution
            x_next = x.clone()
            for i in range(6):
                x_next = x_next + dt * self.b[i] * k[i]
```
```python
# rectified/rectified_generate.py:27
from rectified.rectified_utils import generate_images_with_rectified_flow
```

## 3. Active Execution-Path Trace
1. `train.sh` launches `rectified/rectified_main.py`, which builds `RNAtoHnEModel` (`src/single_model.py:86-100`, where `encoder[0]` is `nn.LayerNorm`) and passes it to `rectified/rectified_train.py:315-333` (`F1`, `F2`).
2. `generate.sh` launches `rectified/rectified_generate.py`, which immediately fails at module import on line `27` (`from rectified.rectified_utils import generate_images_with_rectified_flow`, as `rectified/rectified_utils.py` does not exist in the repository) (`F3`).
3. `RectifiedFlow.sample` uses `DOPRI5Solver` (`rectified/rectified_flow.py`) during ODE sampling (`F3`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Penalizing `nn.LayerNorm.weight` ($\gamma$, shape `(input_dim,)`) pushes normalization gains toward zero rather than inducing sparsity on gene-projection matrix $W_1$ (shape `(hidden_dim, input_dim)`), leaving $\nabla_{W_1}\mathcal{R}_{L_1} \equiv 0$ identically.
2. **Appendix / Footnote / Config Disclosure:** Section 3.1 explicitly defines $W_1$ as "the weights of the first layer in the encoder, encouraging sparsity in gene utilization"; no disclosure shifts the penalty to `LayerNorm`.
3. **Wrapper / Helper-Only Misuse:** `rectified_train.py` and `rectified_generate.py` are the top-level training and generation entrypoints invoked by `train.sh` and `generate.sh`.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `rectified_train.py:323-331` applies $L_1$ regularization to `encoder[0].weight` (`nn.LayerNorm` gain) instead of $W_1$, and crashes with `AttributeError` when `use_layer_norm=False`.
  - `rectified_flow.py:82-87` drops `d(eps_t)/dt` from velocity relative to Eq. (9) and leaves `self.noise_schedule(t)` unused in `x_t` (note: `sigma = 0.05` in `x_t` matches GeneFlow p. 5 Eq. (8)).
  - `rectified_flow.py:249-268` truncates stage-7 of custom `DOPRI5` (`range(5)` reusing `a[5]` instead of `b`), corrupting the embedded 4th-order error estimate `error = x_next - x_next_star`, and `rectified_generate.py:27` imports non-existent `rectified.rectified_utils`.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Differentiating `l1_penalty = sum(|encoder[0].weight|) * 0.001` via PyTorch autograd yields non-zero gradient exclusively on `nn.LayerNorm` gain `encoder[0].weight` and `grad is None` (zero) on the first linear weight $W_1$ inside `encoder[1]`; toggling `use_layer_norm=False` leaves `encoder[0]` (`ResidualBlock`) without a `.weight` attribute.
  - Spying on `DOPRI5Solver._dormand_prince_step` confirms 7 model evaluations with `|x_6 - x_7| = 0.0` (exact duplicate stage-6 input at stage 7).
  - Importing `rectified/rectified_generate.py` with stubbed sibling modules deterministically raises `ModuleNotFoundError: No module named 'rectified.rectified_utils'`.
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Script Crash`.** Reduced RF directional trend replayed in-audit, while the documented generation entrypoint `rectified/rectified_generate.py` crashes out-of-the-box on line 27 (`ModuleNotFoundError`) and full Xenium/HEST-1k training takes 12 hours on an H100 (`78 GB` VRAM, p. 5) with unbundled datasets.
