"""Deterministic CPU witness test for C-04 (ULOT)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


def _make_pyg_stubs() -> dict[str, ModuleType]:
    pyg = ModuleType("torch_geometric")
    pyg_nn = ModuleType("torch_geometric.nn")
    pyg_utils = ModuleType("torch_geometric.utils")
    ot = ModuleType("ot")

    class _DummyGCN(nn.Module):
        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__()
            self.lin = nn.Linear(in_c, out_c)

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    class _DummySeq(nn.Sequential):
        def __init__(self, _sig: str, modules_list: list) -> None:
            mods = [m[0] if isinstance(m, tuple) else m for m in modules_list]
            super().__init__(*mods)

        def forward(self, x: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
            for m in self:
                if isinstance(m, _DummyGCN):
                    x = m(x, args[0])
                else:
                    x = m(x)
            return x

    pyg_nn.GCNConv = _DummyGCN
    pyg_nn.Linear = nn.Linear
    pyg_nn.Sequential = _DummySeq
    pyg_utils.to_dense_batch = lambda x, batch: (x.unsqueeze(0), torch.ones((1, x.shape[0]), dtype=torch.bool))
    ot.dist = lambda x1, x2: torch.cdist(x1, x2) ** 2
    return {
        "torch_geometric": pyg,
        "torch_geometric.nn": pyg_nn,
        "torch_geometric.utils": pyg_utils,
        "ot": ot,
    }


def test_c04_ulot_witness() -> None:
    verify_fixture_manifest(CASE_DIR)
    torch.manual_seed(0)

    # F1: AST verification that train() places backward()/step() outside batch for-loop
    utils_src = (FIXTURES / "ulot/utils.py").read_text(encoding="utf-8")
    tree = ast.parse(utils_src)
    train_fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "train")
    top_for = next(s for s in train_fn.body if isinstance(s, ast.For))
    for_end = top_for.end_lineno
    backward_lines = [
        n.lineno
        for n in ast.walk(train_fn)
        if isinstance(n, ast.Attribute) and n.attr in {"backward", "step"} and isinstance(n.value, ast.Name)
    ]
    assert for_end is not None and backward_lines
    assert all(ln > for_end for ln in backward_lines)

    # F2 & F3: Import real ulot/architectures.py
    stubs = _make_pyg_stubs()
    arch = import_fixture_module(FIXTURES / "ulot/architectures.py", "c04_arch", stubs=stubs)
    ml = arch.matching_layer(temperature_value=3.30, in_channels=4, d_alpha_enc=6)
    hardcoded_a = float(ml.a.item())
    assert hardcoded_a == 10.0

    # F3: Verify w_loss and gw_loss divide cost matrices by 10 * mean, and note that ULOT_net's 6th GMN_layer
    # call computes self.match on x^(5) BEFORE self.tail (so P uses exact 5 embedding layers, discarding x^(6)).
    losses_mod = import_fixture_module(FIXTURES / "ulot/losses.py", "c04_losses", stubs=stubs)
    losses_src = (FIXTURES / "ulot/losses.py").read_text(encoding="utf-8")
    gw_normalizes_by_10_mean = "C1 = C1 / (10 * mean1)" in losses_src and "C2 = C2 / (10 * mean2)" in losses_src
    assert gw_normalizes_by_10_mean

    x1 = torch.randn(3, 4)
    x2 = torch.randn(3, 4)
    P = torch.full((3, 3), 1.0 / 9.0)
    raw_M = torch.cdist(x1, x2) ** 2
    raw_w = float(torch.sum(raw_M * P).item())
    norm_w = float(losses_mod.w_loss(P, x1, x2, normalize_cost=True).item())
    ratio = raw_w / norm_w
    expected_scale = float((10.0 * raw_M.mean()).item())
    assert abs(ratio - expected_scale) < 1e-4

    # R1 (Eq. 12 reverse drift): matching_layer.forward succeeds on asymmetric (n1=5, n2=7) graphs
    # with valid diag(v1) S1 and S2 diag(v2), whereas literal Eq. 12 reverses dimensions.
    f1 = torch.randn(5, 4)
    f2 = torch.randn(7, 4)
    b1 = torch.zeros(5, dtype=torch.long)
    b2 = torch.zeros(7, dtype=torch.long)
    ra1 = torch.ones(5, 4 + 1 + 6)
    ra2 = torch.ones(7, 4 + 1 + 6)
    _, _, p_asym, _, _ = ml(f1, f2, b1, b2, ra1, ra2)
    assert tuple(p_asym.shape) == (1, 5, 7)

    C = torch.tensor([[1.0, 4.0], [2.0, 3.0]])
    u = torch.tensor([0.5, 2.0])
    swapped_side_diff = float((torch.diag(u) @ C - C @ torch.diag(u)).abs().max().item())
    assert swapped_side_diff > 0.0

    observed = {
        "dataloader_for_end_line": int(for_end),
        "backward_step_lines_after_loop": sorted(backward_lines),
        "hardcoded_matching_layer_a": hardcoded_a,
        "gw_loss_normalizes_by_10_mean_C": gw_normalizes_by_10_mean,
        "w_loss_normalization_ratio_matches_10_mean_M": abs(ratio - expected_scale) < 1e-4,
        "matching_layer_asymmetric_5x7_shape": list(p_asym.shape),
        "swapped_diag_side_max_diff": round(swapped_side_diff, 6),
    }
    assert_witness_output(CASE_DIR, observed)
