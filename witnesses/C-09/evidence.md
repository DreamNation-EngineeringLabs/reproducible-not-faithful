# Evidence Packet: C-09 — msf-CNN: Patch-based Multi-Stage Fusion with Convolutional Neural Networks for TinyML

## Artifact Metadata
- **Case ID:** `C-09`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2505.11483` (Audited arXiv Version: `2505.11483v3`; Latest as of 2026-12-18: `2505.11483v3`)
- **Paper URL:** `https://arxiv.org/abs/2505.11483v3`
- **PDF URL:** `https://arxiv.org/pdf/2505.11483v3.pdf`
- **Audited PDF SHA-256:** `85bb88748a7abc0cdb862e7ffea554fd74191b631f3b092497cd9b222259e696` (`18` pages, `485327` bytes)
- **GitHub Repository:** `TinyPART/msf-CNN`
- **Pinned Commit SHA:** `fd74a7c8f5d8c33c534904c6bd754805e026d36a`
- **Pinned Snapshot URL:** `https://github.com/TinyPART/msf-CNN/tree/fd74a7c8f5d8c33c534904c6bd754805e026d36a`
- **Operational Pre-Status:** RECLAIM `eval_100` pool member (`0/4` autonomous RECLAIM runs graded `reproduced`, best verdict `partial` [score `6`], `run` tier, `0.0` H100h); local in-audit CPU replay marked `True` (all `33/33` Table 1 cells matched within `0.37%` max relative deviation in `1.78s`).

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Conforming Forward Code`
- **Reverse Manuscript Drift:** `Yes`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `None`
- **Structural Modes:** `Mode D (Reverse Manuscript Drift)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `85bb88748a7abc0cdb862e7ffea554fd74191b631f3b092497cd9b222259e696` (`2505.11483v3`, `18` pages)

- **O1 (Table 1 Peak RAM & Compute Overhead Optimization Across `MBV2-w0.35`, `MN2-vvw5`, `MN2-320K`):**
  - **Location:** Section 6.3 (*Analytical Results*), Table 1, PDF **p. 6–8**.
  - **Verbatim Quote (p. 6):**
    > "As shown in Table 1, both optimizers can indeed theoretically suppress the peak RAM usage without violating all preset constraints. The high RAM usage compression is achieved with increase of deep fusion blocks, thereby introducing a high compute overhead."

- **O2 (Appendix B H-Cache Buffer Size `Buf_1 = 0`, Eq. (11)):**
  - **Location:** Appendix B (*Analysis of the H-cache buffer size*), Eq. (11), PDF **p. 15**.
  - **Verbatim Quote (p. 15):**
    > "$Buf_i = t_i \times k_i \times c^{\text{in}}_i$ (11) where $t_i$, $k_i$ and $c^{\text{in}}_i$ are the tile size, kernel size and input channels number, respectively. Obviously, the first layer of the fusion block does not need any input cache, thus $Buf_1 = 0$."

- **O3 (Reverse Manuscript Drift — Appendix C Eq. (14) Double-Counted `c_out` in MAC Complexity):**
  - **Location:** Appendix C (*Analysis of the amount of MAC operations*), Eq. (12)–(14), PDF **p. 15**.
  - **Verbatim Quote (p. 15, Eq. (13)–(14)):**
    > "$O^{\text{tile}} = \lfloor \frac{t - k}{s_{\text{layer}}} + 1 \rfloor c_{\text{out}}.$ (13) whereby $c_{\text{out}}$ is the number of output channels. We can therefore derive the number $C_{\text{layer}}$ of MAC operations of a fused convolutional layer as: $C_{\text{layer}} = N^{\text{tile}} \times O^{\text{tile}} \times k^2 \times c_{\text{out}}.$ (14)"
    *(Because $O^{\text{tile}}$ already includes one factor of $c_{\text{out}}$, multiplying by $c_{\text{out}}$ again while omitting $c_{\text{in}}$ yields $H_{\text{out}}W_{\text{out}}k^2 c_{\text{out}}^2$ instead of the mathematically valid $H_{\text{out}}W_{\text{out}}k^2 c_{\text{in}} c_{\text{out}}$.)*

## 2. Pinned Code Coordinates

- **F1 (Conforming Analytical Profiler Reproducing `33/33` Table 1 Cells Within `0.37%`):**
  - **Pinned Permalink:** [`analysis_optimization.py#L24-L52`](https://github.com/TinyPART/msf-CNN/blob/fd74a7c8f5d8c33c534904c6bd754805e026d36a/analysis_optimization.py#L24-L52) and [`analysis/building_blocks.py#L255-L267`](https://github.com/TinyPART/msf-CNN/blob/fd74a7c8f5d8c33c534904c6bd754805e026d36a/analysis/building_blocks.py#L255-L267)
  - **Symbol & Line Range:** `FusedBlock.memory_usage` (`analysis/building_blocks.py:255-267`) sums `l.buffer_memory_usage` across all layers including `layers[0]` (`tile_buffer_size = k_1 * t_1 * c_in`, rather than Eq. (11)'s `Buf_1 = 0`), yielding a `45`-byte offset on a `k_1=3, t_1=5, c_in=3` 2-layer test block (`2957` vs. `2912`) and `<= 0.37%` maximum relative deviation across all `33/33` Table 1 entries.

- **F2 (Valid Code for Reverse Manuscript Drift — Exact `c_in * k^2 * out_ch` MAC Formula):**
  - **Pinned Permalink:** [`analysis/building_blocks.py#L116-L144`](https://github.com/TinyPART/msf-CNN/blob/fd74a7c8f5d8c33c534904c6bd754805e026d36a/analysis/building_blocks.py#L116-L144) and [`analysis/building_blocks.py#L274-L300`](https://github.com/TinyPART/msf-CNN/blob/fd74a7c8f5d8c33c534904c6bd754805e026d36a/analysis/building_blocks.py#L274-L300)
  - **Symbol & Line Range:** `ConvLayer.forward_common` (`116-118`) and `ConvLayer.forward` (`143`) set `self.MAC_per_element = input_tensor.shape[2] * (self.kernel_size**2)` ($c_{\text{in}} \cdot k^2$), and `FusedBlock.total_fusion_mac` (`294`) multiplies by `out_ch` ($c_{\text{out}}$) once, computing exact $H_{\text{out}}W_{\text{out}}k^2 c_{\text{in}} c_{\text{out}}$.
```python
# analysis/building_blocks.py:116-118, 292-295
    def forward_common(self, input_tensor):
        self.MAC_per_element = input_tensor.shape[2] * (self.kernel_size**2)
        return super().forward_common(input_tensor)
...
            out_ch = l.output_channels

            total_mac += outer_out_h * outer_out_w * inner_out_h * inner_out_w * out_ch * l.MAC_per_element
```

## 3. Active Execution-Path Trace
1. `python analysis_optimization.py -m MBV2-w0.35 -p P1 -c1 inf` constructs `mobilenetv2_layers` (`analysis_optimization.py:25-52`), invokes `analysis/fusion_cost_graph.py:MACEstimator` (`22-43`) and `FusedBlock` (`analysis/building_blocks.py:274-300`), and executes in `1.78s` on CPU.
2. `FusedBlock.total_fusion_mac` evaluates `ConvLayer.forward` (`143`), where `MAC_per_element = c_in * k^2` (`F2`), matching all `33/33` Table 1 numbers within `0.37%` (`F1`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** For any convolutional layer with $c_{\text{in}} \neq c_{\text{out}}$, Appendix C Eq. (14)'s $H_{\text{out}}W_{\text{out}}k^2 c_{\text{out}}^2$ is strictly non-equivalent to true MACs $H_{\text{out}}W_{\text{out}}k^2 c_{\text{in}} c_{\text{out}}$ (differing by factor $c_{\text{out}}/c_{\text{in}}$). Conversely, including `layers[0].tile_buffer_size` (`Buf_1 = k_1 * t_1 * c_in`) inside `FusedBlock.memory_usage:257` produces `<= 0.37%` difference across Table 1, falling cleanly under `CODEBOOK.md` Section 2(d) numerical tolerance.
2. **Appendix / Footnote / Config Disclosure:** Appendix C explicitly prints Eq. (13) with $c_{\text{out}}$ and Eq. (14) with a second $c_{\text{out}}$ factor.
3. **Wrapper / Helper-Only Misuse:** Not applicable; forward code is conforming on the primary `analysis_optimization.py` path.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - **Forward Code:** None (`Conforming Forward Code` — `analysis_optimization.py` reproduces `33/33` Table 1 cells within `0.37%`, with unzeroed `layers[0]` `Buf_1 = k_1 * t_1 * c_in` in `FusedBlock.memory_usage:257` vs. Eq. (11)).
  - **Reverse Manuscript Drift:** Appendix C Eq. (14) multiplies $O^{\text{tile}}$ (already containing $c_{\text{out}}$) by $c_{\text{out}}$ again instead of $c_{\text{in}}$, whereas `ConvLayer.forward_common:117` and `FusedBlock.total_fusion_mac:294` implement valid $H_{\text{out}}W_{\text{out}}k^2 c_{\text{in}} c_{\text{out}}$.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Running `analysis_optimization.py` across Table 1 matches `33/33` cells with max relative diff `0.00367` (`0.37%`).
  - On a single $18 \times 18 \times 3 \to 16 \times 16 \times 8$ ($k=3$, stride `1`, pad `0`) layer, literal Eq. (14) evaluates to $147{,}456$ MACs whereas `ConvLayer.forward_common` / `FusedBlock.total_fusion_mac` computes exact $55{,}296$ MACs (ratio $8/3 = 2.67\times$, $+166.7\%$ relative error in Eq. (14)).
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `None`.** Executes end-to-end on CPU in `< 2 s`. *Reverse-drift note:* A clean-room re-implementation written solely from Appendix C Eqs. (13)–(14) *could inherit* the $c_{\text{out}}^2$ MAC complexity bug.
