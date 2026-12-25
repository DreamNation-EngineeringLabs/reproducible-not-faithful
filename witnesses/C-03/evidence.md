# Evidence Packet: C-03 — Contrastive Self-Supervised Learning As Neural Manifold Packing

## Artifact Metadata
- **Case ID:** `C-03`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2506.13717` (Audited arXiv Version: `2506.13717v1`; Latest as of 2026-12-18: `2506.13717v2`)
- **Paper URL:** `https://arxiv.org/abs/2506.13717v1`
- **PDF URL:** `https://arxiv.org/pdf/2506.13717v1.pdf`
- **Audited PDF SHA-256:** `a370b00cab0b63d441560e9911ba6467a9250fd07410e7e8b9c5530dbe93e4f8` (`17` pages, `6763326` bytes)
- **GitHub Repository:** `guanming-zhang/clamp`
- **Pinned Commit SHA:** `4c6f3cffd30c6a0063af597a448c2c4b1af62ba2`
- **Pinned Snapshot URL:** `https://github.com/guanming-zhang/clamp/tree/4c6f3cffd30c6a0063af597a448c2c4b1af62ba2`
- **Operational Pre-Status:** RECLAIM `eval_100` pool member (`3/4` autonomous RECLAIM runs graded `reproduced`, best score `9`, `retrain` tier, `9.6` H100h); local in-audit replay marked `True` (view-scaling directional trend $+0.048$ accuracy gain replayed).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Moderate Forward Drift`
- **Reverse Manuscript Drift:** `Yes`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `Retrain/Data` *(corrected after review from consensus `None`; the shipped CIFAR-10 config pretrains for 1,000 epochs and RECLAIM's four runs used 8.40 to 23.23 H100-h each)*
- **Structural Modes:** `Mode A (Unstated Objectives/Config)`, `Mode D (Reverse Manuscript Drift)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `a370b00cab0b63d441560e9911ba6467a9250fd07410e7e8b9c5530dbe93e4f8` (`2506.13717v1`, `17` pages)

- **O1 (Unclamped Pairwise Ellipsoid Repulsion Threshold $\|Z_i - Z_j\|_2 < r_i + r_j$):**
  - **Location:** Section 3.1, Eq. (1), PDF **p. 4**; Algorithm 1, PDF **p. 13**.
  - **Verbatim Quote (p. 4):**
    > "$L_{\text{overlap}} = \begin{cases} \sum_{i\neq j} \left(1 - \frac{\|Z_i - Z_j\|_2}{r_i + r_j}\right)^2, & \text{if } \|Z_i - Z_j\|_2 < r_i + r_j \\ 0, & \text{otherwise} \end{cases}$"

- **O2 (CIFAR-10 ResNet-18 Backbone $1\times 1$ Stem Conv and `[2048, 128]` Projection Head):**
  - **Location:** Section 3.2.2 (*Architecture — CIFAR10*), PDF **p. 6**.
  - **Verbatim Quote (p. 6):**
    > "For the CIFAR10 dataset [36], we used the ResNet-18 [37] network as the backbone and a two-layer MLP of size `[2048,128]` as the projection head. Following [4, 2], we removed the max pooling layer and modified the first convolution layer to be `kernel_size=1,stride=1,padding=2`."

- **O3 (ImageNet-100 8-View Configuration):**
  - **Location:** Section 3.1, PDF **p. 4**; Appendix K.2 (*Number of augmentations $m$*), PDF **p. 17**.
  - **Verbatim Quote (p. 17):**
    > "We observed that increasing the number of data augmentations leads to higher linear evaluation accuracy. ... `2 views` / `4 views` / `8 views`"

- **O4 (Reverse Manuscript Drift — Eq. (1) Batch-Size Denominator $b$ vs. Algorithm 1 Rank/Views Denominator $m$):**
  - **Location:** Section 3.1, Eq. (1), PDF **p. 4** vs. Algorithm 1 (*CLAMP algorithm*), PDF **p. 13**.
  - **Verbatim Quote (p. 4, Eq. (1)):**
    > "where $r_i = r_s \sqrt{\frac{\operatorname{Tr}(\Lambda_i)}{b}}$."
  - **Verbatim Quote (p. 13, Algorithm 1):**
    > "$r_i = r_s \sqrt{\frac{1}{m}\operatorname{Tr}(\Lambda_i)}$ # manifold size"

## 2. Pinned Code Coordinates

- **F1 (Unstated `sum_radii` Clamping `[1e-3, 1.5]` in Active Packing Loss):**
  - **Pinned Permalink:** [`model/loss_module.py#L131-L145`](https://github.com/guanming-zhang/clamp/blob/4c6f3cffd30c6a0063af597a448c2c4b1af62ba2/model/loss_module.py#L131-L145) and [`model/loss_module.py#L185-L190`](https://github.com/guanming-zhang/clamp/blob/4c6f3cffd30c6a0063af597a448c2c4b1af62ba2/model/loss_module.py#L185-L190)
  - **Symbol & Line Range:** `LogRepulsiveEllipsoidPackingLossUnitNorm.__init__` (`131-145`) and `__call__` (`185-189`) enforce unstated `min_margin = 1e-3` and `max_range = 1.5` on `sum_radii` and `dist_matrix`.
```python
# model/loss_module.py:131-133, 185-189
class LogRepulsiveEllipsoidPackingLossUnitNorm:
    def __init__(self,n_views:int,batch_size:int,lw0:float=1.0,lw1:float=1.0,
                 rs:float=2.0,pot_pow:float=2.0,min_margin:float=1e-3,max_range:float=1.5):
...
        sum_radii = radii[None,:] + radii[:,None] + 1e-6
        sum_radii = torch.min(sum_radii,self.max_range*torch.ones_like(sum_radii,device=sum_radii.device))
        nbr_mask = torch.logical_and(dist_matrix < sum_radii,dist_matrix > self.min_margin)
```

- **F2 (`BackboneNet._replace_conv1` Uses `kernel_size=3` and CIFAR-10 Default Config Sets `proj_out_dim = 256`):**
  - **Pinned Permalink:** [`model/models.py#L57-L59`](https://github.com/guanming-zhang/clamp/blob/4c6f3cffd30c6a0063af597a448c2c4b1af62ba2/model/models.py#L57-L59) and [`default_configs/default_config_cifar10.ini#L33-L38`](https://github.com/guanming-zhang/clamp/blob/4c6f3cffd30c6a0063af597a448c2c4b1af62ba2/default_configs/default_config_cifar10.ini#L33-L38)
  - **Symbol & Line Range:** `BackboneNet._replace_conv1` (`model/models.py:57-59`) sets `kernel_size=3, stride=1, padding=2`, and `default_configs/default_config_cifar10.ini:37-38` configures `[2048, 256]` (`proj_dim = 2048`, `proj_out_dim = 256`).
```python
# model/models.py:57-59
    def _replace_conv1(self):
        # repalce the conv1 for CIFAR10 dataset
        self.net.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=2, bias=False)
```
```ini
# default_configs/default_config_cifar10.ini:33-38
[SSL]
backbone = resnet18
;backbone_out_dim = 2048
use_projection_head = yes
proj_dim = 2048
proj_out_dim = 256
```

- **F3 (`examples/imagenet100_8views/config.ini` Configures `n_views = 4`):**
  - **Pinned Permalink:** [`examples/imagenet100_8views/config.ini#L11-L14`](https://github.com/guanming-zhang/clamp/blob/4c6f3cffd30c6a0063af597a448c2c4b1af62ba2/examples/imagenet100_8views/config.ini#L11-L14)
  - **Symbol & Line Range:** `[DATA]` section sets `n_views = 4` inside the `imagenet100_8views` directory.
```ini
# examples/imagenet100_8views/config.ini:11-14
[DATA]
dataset = IMAGENET100
n_views = 4
n_trans = 2
```

- **F4 (Valid Code for Reverse Manuscript Drift — `min(D, n_views)` Rank Normalization):**
  - **Pinned Permalink:** [`model/loss_module.py#L174-L180`](https://github.com/guanming-zhang/clamp/blob/4c6f3cffd30c6a0063af597a448c2c4b1af62ba2/model/loss_module.py#L174-L180)
  - **Symbol & Line Range:** `LogRepulsiveEllipsoidPackingLossUnitNorm.__call__` (`model/loss_module.py:180`) normalizes `traces` by `min(preds.shape[-1], self.n_views)` ($m = \min(D, n_{\text{views}})$), matching Algorithm 1 rather than Eq. (1)'s $b$.
```python
# model/loss_module.py:174-180
        traces = torch.sum(torch.permute(preds,(1,0,2))**2,dim=(1,2))/(self.n_views -1.0)
        ...
        radii = self.rs*torch.sqrt(traces/min(preds.shape[-1],self.n_views)+ 1e-12)
```

## 3. Active Execution-Path Trace
1. `README.md` invokes `python pretrain.py examples/cifar10 default_configs/default_config_cifar10.ini` (or `examples/imagenet100_8views/config.ini`).
2. `pretrain.py` reads the `.ini` file (`n_views`, `proj_dim`, `proj_out_dim`, `loss_function = LogRepulsiveEllipsoidPackingLossUnitNorm`, `rs = 7.0`) and instantiates `model/lightning_models.py:CLAMP`.
3. `CLAMP` builds `models.BackboneNet(..., prune=True)` for CIFAR-10, calling `self._replace_conv1()` (`model/models.py:47-59`), creating a $3\times 3$ stem convolution with `[2048, 256]` projection MLP (`F2`).
4. `CLAMP` instantiates `loss_module.LogRepulsiveEllipsoidPackingLossUnitNorm` (`model/loss_module.py:131`), executing `radii = self.rs * torch.sqrt(traces / min(preds.shape[-1], self.n_views) + 1e-12)` (`F4`) and clamping `sum_radii = torch.min(sum_radii, 1.5)` plus `dist_matrix > 1e-3` (`F1`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Clamping `sum_radii <= 1.5` is non-equivalent to Eq. (1): for `rs = 7.0` or `8.5` on unit-norm centered embeddings, `2 * radii` can exceed `1.5`, so clamping `sum_radii` truncates both the neighbor cutoff and the denominator of `(1 - d / sum_radii)^2`. Likewise, $3\times 3$ convolution with `padding=2` changes receptive field and feature spatial dimensions compared to $1\times 1$ with `padding=2`, and dividing $\operatorname{Tr}(\Lambda_i)$ by batch size $b$ (Eq. 1) vs. $m = \min(D, n_{\text{views}})$ (Algorithm 1/code) shrinks radii as $b^{-1/2}$ when $b = 1024$.
2. **Appendix / Footnote / Config Disclosure:** Neither Section 3.1 nor Appendix D/K discloses clamping `sum_radii` to `[1e-3, 1.5]` or changing CIFAR-10's conv1 to `3x3` (note that `arXiv:2506.13717v1`'s Appendix hyperparameter table already prints `[2048, 256]`, internally contradicting Sec. 3.2.2 prose `[2048, 128]`; `v2` later fixed Eq. (1) from `/b` to `/m`).
3. **Wrapper / Helper-Only Misuse:** All four coordinates lie on the documented `pretrain.py` + `default_config_cifar10.ini` / `examples/imagenet100_8views/config.ini` training path.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - Active `LogRepulsiveEllipsoidPackingLossUnitNorm` clamps `sum_radii` at unstated `max_range = 1.5` and `min_margin = 1e-3`.
  - `BackboneNet._replace_conv1` uses `kernel_size=3`, CIFAR-10 default config sets `[2048, 256]` instead of `[2048, 128]`, and `examples/imagenet100_8views/config.ini` sets `n_views = 4`.
  - *Reverse Drift:* Sec. 3.1 Eq. (1) prints $\sqrt{\operatorname{Tr}(\Lambda_i)/b}$ whereas Algorithm 1 and `loss_module.py:180` divide by $m = \min(D, n_{\text{views}})$.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Evaluating `LogRepulsiveEllipsoidPackingLossUnitNorm` on unit-sphere multi-view embeddings with `rs = 7.0` produces `radii > 0.75` (`2 * radii > 1.5`), triggering `sum_radii` truncation at `1.5` and altering the active loss value relative to unclamped Eq. (1); `BackboneNet('resnet18', ..., prune=True).net.conv1.kernel_size == (3, 3)`.
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `Retrain/Data` (corrected after review).** The shipped `default_configs/default_config_cifar10.ini` pretrains for `n_epochs = 1000` and `examples/imagenet100_8views/config.ini` for `n_epochs = 200`, and the four RECLAIM runs on the CIFAR-10 target used `8.40` to `23.23` H100-h each (`data/reclaim_runs_s1.json`), so re-measuring the reported accuracy after a patch exceeds the 1-GPU / 2-hour budget. A directional view-scaling replay (`+0.048` accuracy gain) executed cleanly and loss-level ablations fit the budget, but neither re-measures the reported CIFAR-10 accuracy. *Reverse-drift note:* A clean-room re-implementation written strictly from Sec. 3.1 Eq. (1) without consulting Algorithm 1 *could inherit* the $1/b$ batch-size denominator error, collapsing ellipsoid radii as $b$ grows.
