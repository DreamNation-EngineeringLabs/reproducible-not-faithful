# Evidence Packet: C-04 — Unsupervised Learning for Optimal Transport Plan Prediction Between Unbalanced Graphs

## Artifact Metadata
- **Case ID:** `C-04`
- **Venue:** NeurIPS 2025
- **Source ID:** `arXiv:2506.12025` (Audited arXiv Version: `2506.12025v1`; Latest as of 2026-12-18: `2506.12025v3`)
- **Paper URL:** `https://arxiv.org/abs/2506.12025v1`
- **PDF URL:** `https://arxiv.org/pdf/2506.12025v1.pdf`
- **Audited PDF SHA-256:** `c363189524cc74d3c1a4912da17c2a57d4d98478e5cd3dfb4e27ad6db06d0622` (`15` pages, `2313092` bytes)
- **GitHub Repository:** `smazelet/ULOT`
- **Pinned Commit SHA:** `2bd7f5bed4dd3cbaff07eb17f39630d094ec6a37`
- **Pinned Snapshot URL:** `https://github.com/smazelet/ULOT/tree/2bd7f5bed4dd3cbaff07eb17f39630d094ec6a37`
- **Operational Pre-Status:** RECLAIM `eval_100` pool member (`3/4` autonomous RECLAIM runs graded `reproduced`, best score `8`, `run` tier, `0.5` H100h); local in-audit replay marked `True`.

<!-- CLASSIFICATION_START -->
## Audit Classification
- **Forward Code Fidelity:** `Moderate Forward Drift`
- **Reverse Manuscript Drift:** `Yes`
- **Counterfactual Replay Barrier (1-GPU / 2-h Budget):** `None`
- **Structural Modes:** `Mode A (Unstated Objectives/Config)`, `Mode D (Reverse Manuscript Drift)`
<!-- CLASSIFICATION_END -->

## 1. Manuscript Obligation
- Audited PDF SHA-256: `c363189524cc74d3c1a4912da17c2a57d4d98478e5cd3dfb4e27ad6db06d0622` (`2506.12025v1`, `15` pages)

- **O1 (Mini-Batch Epoch Training, $N = 5$ Node Embedding Layers, and Temperature $a = 3$):**
  - **Location:** Appendix A (*Training setup details — Hyperparameters*), Table 1 (*ULOT hyperparameters*), PDF **p. 13**.
  - **Verbatim Quote (p. 13):**
    > "Table 1: ULOT hyperparameters — Simulated dataset: Learning rate `0.001`, Batch size `256`, Optimizer `Adam`, Number of node embedding layers $N$: `5`, Embedding dimension for $\alpha$: `10`, Node embedding layer final out dimension: `256`, MLP hidden dimension: `64`, GCN hidden dimension: `16`, Temperature value $a$: `3`."

- **O2 (Unnormalized FUGW Distance Definition Over Graph Distance Matrices):**
  - **Location:** Section 2.1, Eq. (1)–(3), PDF **p. 2–3**.
  - **Verbatim Quote (p. 3):**
    > "We consider the Fused Unbalanced Gromov-Wasserstein (FUGW) distance between attributed graphs ... where the cost matrices $C_1, C_2$ represent intra-graph structural distances." *(No $1/(10 \cdot \operatorname{mean}(C))$ normalization factor is stated.)*

- **O3 (Reverse Manuscript Drift — Eq. (12) Diagonal Node-Volume Scaling Side):**
  - **Location:** Section 2.3 (*Transport plan prediction with cross attention and node scaling*), Eq. (12), PDF **p. 5**.
  - **Verbatim Quote (p. 5, Eq. (12)):**
    > "$P^{\rho,\alpha}_\theta(G_1, G_2) = \frac{1}{2}\left(\frac{1}{n_1} S_1 \operatorname{diag}(v_1) + \frac{1}{n_2} \operatorname{diag}(v_2) S_2\right)$"
    *(Note: $S_1, S_2 \in \mathbb{R}^{n_1 \times n_2}$ while $v_1 \in \mathbb{R}^{n_1}$ and $v_2 \in \mathbb{R}^{n_2}$; multiplying $S_1 \operatorname{diag}(v_1)$ and $\operatorname{diag}(v_2) S_2$ reverses the valid row/column dimensions whenever $n_1 \neq n_2$.)*

## 2. Pinned Code Coordinates

- **F1 (`ulot/utils.py::train` Indents `loss.backward()` and `optimizer.step()` Outside the Mini-Batch Loop):**
  - **Pinned Permalink:** [`ulot/utils.py#L38-L89`](https://github.com/smazelet/ULOT/blob/2bd7f5bed4dd3cbaff07eb17f39630d094ec6a37/ulot/utils.py#L38-L89)
  - **Symbol & Line Range:** `train` (`ulot/utils.py:38-89`). The `for graph_pair in dataloader:` loop contains only lines `39-40`; lines `41-88` (forward pass, FUGW loss, `backward()`, `optimizer.step()`) sit at 4-space indentation outside the loop, executing **1 gradient step per epoch on only the last batch**.
```python
# ulot/utils.py:38-44, 86-88
    for graph_pair in dataloader:
        if max_n_pairs is not None and total_n_pairs > max_n_pairs:
            break
    n_batches += 1
    n_graphs = graph_pair.num_graphs
    total_n_pairs += n_graphs
...
    L["total"].mean().backward()
    optimizer.step()
```

- **F2 (`matching_layer` Hardcodes `self.a = 10.0` Ignoring `temperature_value` While Shipped Checkpoints Carry `match.a = 3.30`):**
  - **Pinned Permalink:** [`ulot/architectures.py#L14-L25`](https://github.com/smazelet/ULOT/blob/2bd7f5bed4dd3cbaff07eb17f39630d094ec6a37/ulot/architectures.py#L14-L25) and [`ulot/architectures.py#L50-L53`](https://github.com/smazelet/ULOT/blob/2bd7f5bed4dd3cbaff07eb17f39630d094ec6a37/ulot/architectures.py#L50-L53)
  - **Symbol & Line Range:** `matching_layer.__init__` (`ulot/architectures.py:14, 24`) accepts `temperature_value=3.0` (`params_SBM.json:15` sets `"temperature": 3`), yet line 24 hardcodes `self.a = nn.Parameter(torch.tensor([10.0]), requires_grad=False)` (so `a = self.a**2 = 100.0`). Shipped pretrained SBM checkpoints (`results/ULOT/trained_model/*_tem=3_*.pt`) store `first_GMN_layer.match.a = 3.3` and `GMN_layer.match.a = 3.3` (`a^2 = 10.89`).
```python
# ulot/architectures.py:14-24, 50-53
    def __init__(self, temperature_value=3.0, in_channels=None, d_alpha_enc=6):
        ...
        super(matching_layer, self).__init__()
        self.a = nn.Parameter(torch.tensor([10.0]), requires_grad=False)
...
        a = self.a**2

        attention1 = torch.softmax(a * C, dim=2)
        attention2 = torch.softmax(a * C, dim=1)
```

- **F3 (Unstated `C / (10 * mean(C))` Loss Normalization in `gw_loss` and `w_loss`; Exact 5-Layer Embeddings Feed `P`):**
  - **Pinned Permalink:** [`ulot/losses.py#L52-L53`](https://github.com/smazelet/ULOT/blob/2bd7f5bed4dd3cbaff07eb17f39630d094ec6a37/ulot/losses.py#L52-L53), [`ulot/losses.py#L101-L114`](https://github.com/smazelet/ULOT/blob/2bd7f5bed4dd3cbaff07eb17f39630d094ec6a37/ulot/losses.py#L101-L114), and [`ulot/architectures.py#L234-L250`](https://github.com/smazelet/ULOT/blob/2bd7f5bed4dd3cbaff07eb17f39630d094ec6a37/ulot/architectures.py#L234-L250)
  - **Symbol & Line Range:** Both `gw_loss` (`ulot/losses.py:52-53`) and `w_loss` (`ulot/losses.py:101,114`) divide cost matrices by `10 * mean` while leaving marginal regularization terms unscaled, altering the effective weights $\alpha$ and $\rho$. *(Dataflow correction: although `ULOT_net.forward` invokes `GMN_layer` a 6th time via `self.first_GMN_layer` + `5 x self.GMN_layer`, on the 6th call `self.match` executes **before** `self.tail`, so the returned transport plan `P` uses exact $N = 5$ node-embedding layers $x^{(5)}$ and discards $x^{(6)}$. The earlier "6 vs. 5 node-embedding layers" claim was retracted on 2026-12-25.)*
```python
# ulot/losses.py:52-53 (and analogously w_loss at lines 101, 114)
    C1 = C1 / (10 * mean1)
    C2 = C2 / (10 * mean2)
```

- **F4 (Valid Code for Reverse Manuscript Drift — Row-Wise `v1` and Column-Wise `v2` Scaling):**
  - **Pinned Permalink:** [`ulot/architectures.py#L68-L72`](https://github.com/smazelet/ULOT/blob/2bd7f5bed4dd3cbaff07eb17f39630d094ec6a37/ulot/architectures.py#L68-L72)
  - **Symbol & Line Range:** `matching_layer.forward` multiplies `(B, n1, n2)` `attention1` by `(B, n1, 1)` `x1_volume` ($\operatorname{diag}(v_1) S_1$) and `(B, n1, n2)` `attention2` by `(B, 1, n2)` `x2_volume.permute(0, 2, 1)` ($S_2 \operatorname{diag}(v_2)$), reversing Eq. (12)'s swapped matrix order.
```python
# ulot/architectures.py:68-72
        x1_volume = torch.sigmoid(self.linear_volume(x1_rho_alpha))
        x2_volume = torch.sigmoid(self.linear_volume(x2_rho_alpha))
        attention1 = attention1 * x1_volume
        attention2 = attention2 * x2_volume.permute(0, 2, 1)
        matching = (attention1 / num_nodes1 + attention2 / num_nodes2) / 2
```

## 3. Active Execution-Path Trace
1. `README.md:47` documents `python run_train.py` (default `--param_file params_SBM.json`).
2. `run_train.py:46-55` loads `parameter_files/params_SBM.json` (`"num_layers": 5`, `"temperature": 3`, `"n_pairs": 10000`, `"batch_size": 256`), builds `model = get_model(parameters, ...)` (`ulot/utils.py:286`, passing `temperature=3` into `ULOT_net(..., intialize_scale=3)` -> `GMN_layer` -> `matching_layer` where `temperature_value` is ignored), and calls `train(model, optimizer, loss, train_loader, device)` (`F1`, `F2`, `F3`).
3. Inside `train`, the unindented loop body executes a single update on the final batch per epoch (`F1`), computing `FUGW` (`ulot/losses.py:52-53`) with unstated `C / (10 * mean)` scaling (`F3`) and `matching_layer` (`ulot/architectures.py:68-72`) with valid $\operatorname{diag}(v_1) S_1 + S_2 \operatorname{diag}(v_2)$ (`F4`).

## 4. Innocent-Explanation Check
1. **Mathematical / Framework Equivalence:** Indentations placing `backward()`/`step()` outside `for graph_pair in dataloader:` cannot be mathematically equivalent to mini-batch SGD/Adam (`1` update/epoch over `256` pairs vs. `~24` batches/epoch over `6,000` training pairs). Hardcoding `self.a = 10.0` (`a^2 = 100`) instead of `temperature_value = 3` (`3^2 = 9`) changes softmax sharpness by `11.1x`. And Eq. (12)'s `S1 @ diag(v1)` is undefined whenever $n_1 \neq n_2$, whereas the code's $\operatorname{diag}(v_1) S_1$ and $S_2 \operatorname{diag}(v_2)$ are dimensionally valid for arbitrary unbalanced graphs.
2. **Appendix / Footnote / Config Disclosure:** Table 1 (p. 13) lists `N = 5` and `a = 3` (`params_SBM.json` matches), with no mention of `a = 10.0`, `C / (10 * mean(C))` (or `M / (10 * mean(M))`), or 1-batch-per-epoch training.
3. **Wrapper / Helper-Only Misuse:** `run_train.py` is the primary training entrypoint documented in `README.md`.
4. **Ambiguous-Provenance Training Defect Rationale:** Because the shipped SBM pretrained checkpoint (`results/ULOT/trained_model/*_tem=3_*.pt`) records `match.a = 3.30` (distinct from the pinned code's hardcoded `10.0`) and `in_audit_replayed` succeeded via the released checkpoint/eval scripts, there is genuine ambiguity over whether the published Table/Figure weights were produced by this buggy `train` script or an earlier commit—placing `C-04` in `Moderate Forward Drift` under the ambiguous-provenance training defect rule in `CODEBOOK.md` Section 3.

## 5. Three-Level Evidentiary Separation
- **(a) Deterministic Code Breach:**
  - `ulot/utils.py:38-88` performs only 1 optimization step per epoch on the final batch of `dataloader`.
  - `matching_layer.__init__` ignores `temperature_value` and hardcodes `self.a = 10.0`; `gw_loss` and `w_loss` divide cost matrices by `10 * mean` while leaving marginal regularization unscaled. *(The transport plan `P` uses exact 5 node-embedding layers $x^{(5)}$; the 6th call's `message`/`tail` output $x^{(6)}$ is discarded.)*
  - *Reverse Drift:* Eq. (12) swaps `diag(v_1)` and `diag(v_2)` onto the wrong matrix sides relative to valid `ulot/architectures.py:70-71`.
- **(b) Measured Invariant / Sensitivity Witness:**
  - Running `ulot.utils.train` over a 4-batch DataLoader performs exactly `1` `optimizer.step()` call (`n_batches == 1`) instead of `4`.
  - Loading the shipped SBM `.pt` checkpoint confirms `first_GMN_layer.match.a == 3.30` while freshly instantiated `ULOT_net(..., intialize_scale=3)` has `match.a == 10.0` (and `w_loss` scales `M` by `1 / (10 * mean(M))`).
  - On asymmetric graph sizes $(n_1, n_2) = (5, 7)$, `matching_layer.forward` produces a valid $(5, 7)$ plan whereas literal Eq. (12) raises a matrix shape mismatch.
  - *(RECLAIM attribution note: all 4 RECLAIM runs evaluated wall-clock inference speedup of the released checkpoint, skipping `train()` and overwriting `self.a = 10.0` with `3.30`; they are therefore classified **off-target**.)*
- **(c) Counterfactual Table-1 Status:**
  - **Replay Barrier: `None`.** Both SBM dataset generation (`SBM(10000)`) and `ULOT_net` training/testing run well inside 1 GPU and 2 hours using only released code. *Reverse-drift note:* A clean-room re-implementation written solely from Eq. (12) *could inherit* the swapped `diag(v_k)` matrix dimensions.
