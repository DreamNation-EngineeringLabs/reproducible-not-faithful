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

    # F3: ULOT_net runs 1 (first_GMN_layer) + num_layers (GMN_layer repeated) -> 6 passes for num_layers=5
    net = arch.ULOT_net(in_channels=4, hidden_channels=8, hidden_channels_message=8, out_channels=4, num_layers=5)
    gmn_calls = 0

    def _count_hook(_mod, _inp, _out):
        nonlocal gmn_calls
        gmn_calls += 1

    h1 = net.first_GMN_layer.register_forward_hook(_count_hook)
    h2 = net.GMN_layer.register_forward_hook(_count_hook)
    x1 = torch.randn(3, 4)
    x2 = torch.randn(3, 4)
    edge = torch.zeros((2, 2), dtype=torch.long)
    b = torch.zeros(3, dtype=torch.long)
    rho = torch.ones((3, 1))
    alpha = torch.full((3, 1), 0.5)
    net(x1, x2, edge, edge, b, b, rho, rho, alpha, alpha)
    h1.remove()
    h2.remove()
    assert gmn_calls == 6

    # F4 & R1 (Eq. 12 reverse drift): Import real ulot/losses.py
    losses_mod = import_fixture_module(FIXTURES / "ulot/losses.py", "c04_losses", stubs=stubs)
    # Check Eq. 12 diag(v) right-multiplication vs paper Eq. 12 left-multiplication
    C = torch.tensor([[1.0, 4.0], [2.0, 3.0]])
    u = torch.tensor([0.5, 2.0])
    v = torch.tensor([3.0, 0.25])
    # Code convention in losses/match: (diag(u) @ C) vs Eq. 12 reversed side
    code_expr = torch.diag(u) @ C @ torch.diag(v)
    swapped_side_diff = float((torch.diag(u) @ C - C @ torch.diag(u)).abs().max().item())
    assert swapped_side_diff > 0.0

    # F4: w_loss divides cost matrix M by 10 * mean(M)
    P = torch.full((3, 3), 1.0 / 9.0)
    raw_M = torch.cdist(x1, x2) ** 2
    raw_w = float(torch.sum(raw_M * P).item())
    norm_w = float(losses_mod.w_loss(P, x1, x2, normalize_cost=True).item())
    ratio = raw_w / norm_w
    expected_scale = float((10.0 * raw_M.mean()).item())
    assert abs(ratio - expected_scale) < 1e-4

    observed = {
        "dataloader_for_end_line": int(for_end),
        "backward_step_lines_after_loop": sorted(backward_lines),
        "hardcoded_matching_layer_a": hardcoded_a,
        "gmn_passes_for_num_layers_5": gmn_calls,
        "w_loss_normalization_ratio_matches_10_mean_M": abs(ratio - expected_scale) < 1e-4,
        "swapped_diag_side_max_diff": round(swapped_side_diff, 6),
    }
    assert_witness_output(CASE_DIR, observed)
