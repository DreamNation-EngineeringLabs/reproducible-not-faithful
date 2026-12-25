"""Deterministic CPU witness test for C-17 (LinearPatch)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


class _IdentityLayer(nn.Module):
    def __init__(self, hidden: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("hidden", hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hidden


class _MockBackbone(nn.Module):
    """6-layer mock model producing controlled [B=1, L=16, C=32] layer-input activations."""

    def __init__(self, acts: list[torch.Tensor]) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_IdentityLayer(a) for a in acts])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.model.layers:
            h = layer(h)
        return h


class _InputMockBackbone(nn.Module):
    """6-layer mock model where layer[l] receives acts[l] directly as its forward hook input."""

    def __init__(self, acts: list[torch.Tensor]) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_IdentityLayer(acts[i + 1]) for i in range(len(acts) - 1)] + [_IdentityLayer(acts[-1])])
        self.first_input = acts[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.first_input
        for layer in self.model.layers:
            h = layer(h)
        return h


def _build_axis_separating_activations() -> list[torch.Tensor]:
    """Build 6 activations [1, 16, 32] where dim=-1 picks start_l=1 and dim=1 picks start_l=2."""
    torch.manual_seed(7)
    b, seq_len, channels = 1, 16, 32
    acts = [torch.randn(b, seq_len, channels) for _ in range(6)]

    # Pair (1, 3): strong channel-wise cosine similarity (dim=-1), low sequence-axis similarity (dim=1).
    # Create a constant vector along C modulated by an orthogonal sign pattern along L.
    base_c = torch.randn(b, 1, channels)
    seq_pos = torch.ones(b, seq_len, 1)
    seq_alt = torch.tensor([1.0 if t % 2 == 0 else -1.0 for t in range(seq_len)]).view(1, seq_len, 1)
    acts[1] = seq_pos * base_c + 0.05 * torch.randn(b, seq_len, channels)
    acts[3] = seq_alt * base_c + 0.05 * torch.randn(b, seq_len, channels)
    # Wait: negating entire token vectors flips dim=-1 cosine to -1. Use positive varying scales along L
    # with zero-mean difference along L so dim=-1 stays ~+1.0 while centered/varying dim=1 stays low.
    # Cleaner construction: rank-1 outer products with disjoint token envelopes for dim=-1 vs channel envelopes for dim=1.
    u_ch = torch.randn(1, 1, channels)
    # For (1, 3): every token points along +u_ch, but token magnitude varies orthogonally across L.
    t_env1 = torch.cat([torch.ones(seq_len // 2), torch.full((seq_len // 2,), 0.05)]).view(1, seq_len, 1)
    t_env3 = torch.cat([torch.full((seq_len // 2,), 0.05), torch.ones(seq_len // 2)]).view(1, seq_len, 1)
    acts[1] = t_env1 * u_ch
    acts[3] = t_env3 * u_ch

    # Pair (2, 4): every channel has the SAME positive profile along L (dim=1 cosine = +1.0),
    # while channel vectors at every token are nearly orthogonal along C (dim=-1 cosine = 0.0998).
    t_prof = torch.linspace(0.5, 1.5, seq_len).view(1, seq_len, 1)
    c_half1 = torch.cat([torch.ones(channels // 2), torch.full((channels // 2,), 0.05)]).view(1, 1, channels)
    c_half2 = torch.cat([torch.full((channels // 2,), 0.05), torch.ones(channels // 2)]).view(1, 1, channels)
    acts[2] = t_prof * c_half1
    acts[4] = t_prof * c_half2

    # Ensure layer 0 and 5 are orthogonal noise-like baselines (note code starts loop at i=1).
    acts[0] = torch.randn(b, seq_len, channels)
    acts[5] = torch.randn(b, seq_len, channels)
    return acts


def _make_stubs() -> dict[str, ModuleType]:
    tqdm_mod = ModuleType("tqdm")
    tqdm_mod.tqdm = lambda it, *args, **kwargs: it  # type: ignore[attr-defined]
    return {"tqdm": tqdm_mod}


def _check_main_distill_net_guard(src: str) -> dict[str, object]:
    tree = ast.parse(src)
    main_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    if_net_none_line = None
    pmodel_assigned_inside_guard = False
    pmodel_used_line = None
    for stmt in main_fn.body:
        if (
            isinstance(stmt, ast.If)
            and isinstance(stmt.test, ast.Compare)
            and isinstance(stmt.test.left, ast.Attribute)
            and stmt.test.left.attr == "net"
            and len(stmt.test.ops) == 1
            and isinstance(stmt.test.ops[0], ast.Is)
            and len(stmt.test.comparators) == 1
            and isinstance(stmt.test.comparators[0], ast.Constant)
            and stmt.test.comparators[0].value is None
        ):
            if_net_none_line = stmt.lineno
            for node in ast.walk(stmt):
                if (
                    isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "pmodel" for t in node.targets)
                ):
                    pmodel_assigned_inside_guard = True
        elif if_net_none_line is not None and pmodel_used_line is None:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name) and node.id == "pmodel" and isinstance(node.ctx, ast.Load):
                    pmodel_used_line = node.lineno
                    break
    return {
        "if_net_none_line": if_net_none_line,
        "pmodel_assigned_inside_guard": pmodel_assigned_inside_guard,
        "pmodel_first_use_outside_guard_line": pmodel_used_line,
    }


def test_c17_linearpatch_witness() -> None:
    verify_fixture_manifest(CASE_DIR)

    stubs = _make_stubs()
    rotate_pkg = ModuleType("rotate_utils")
    rotate_pkg.__path__ = [str(FIXTURES / "rotate_utils")]  # type: ignore[attr-defined]
    had_mod = import_fixture_module(
        FIXTURES / "rotate_utils/hadamard_utils.py",
        "rotate_utils.hadamard_utils",
        stubs={**stubs, "rotate_utils": rotate_pkg},
    )
    rotate_pkg.hadamard_utils = had_mod  # type: ignore[attr-defined]
    full_stubs = {**stubs, "rotate_utils": rotate_pkg, "rotate_utils.hadamard_utils": had_mod}

    layer_select = import_fixture_module(
        FIXTURES / "layer_select.py",
        "c17_layer_select",
        stubs=full_stubs,
    )
    block_scaling = import_fixture_module(
        FIXTURES / "block_scaling.py",
        "c17_block_scaling",
        stubs=full_stubs,
    )

    acts = _build_axis_separating_activations()
    model = _InputMockBackbone(acts)
    loader = [(torch.zeros(1, 16, 32),)]

    orig_empty_cache = torch.cuda.empty_cache
    torch.cuda.empty_cache = lambda: None
    try:
        # layer_select.py divides by hardcoded num_samples=128; ratio/argmax is unaffected.
        _, start_l_code, end_l_code, _ = layer_select.get_pruned_layer_with_cosine(
            model, loader, num_to_prune=2, device="cpu"
        )
    finally:
        torch.cuda.empty_cache = orig_empty_cache

    # Compare Eq. (2) dim=-1 (channel cosine) vs PyTorch default dim=1 (sequence-axis cosine).
    dim_neg1_scores = {
        i: float(torch.cosine_similarity(acts[i], acts[i + 2], dim=-1).mean())
        for i in range(1, 4)
    }
    dim_1_scores = {
        i: float(torch.cosine_similarity(acts[i], acts[i + 2], dim=1).mean())
        for i in range(1, 4)
    }
    eq2_best_start_l = max(dim_neg1_scores, key=dim_neg1_scores.get)  # type: ignore[arg-type]
    default_dim1_best_start_l = max(dim_1_scores, key=dim_1_scores.get)  # type: ignore[arg-type]
    assert eq2_best_start_l == 1
    assert default_dim1_best_start_l == 2
    assert start_l_code == 2 and end_l_code == 4
    assert start_l_code != eq2_best_start_l

    # Positive check: block_scaling.generate_symmetric_matrix matches Eq. (9) H diag(d) H^T.
    diag = torch.linspace(0.5, 2.0, 32, dtype=torch.float32)
    h_mat = had_mod.get_hadamard_matrix(32, torch.device("cpu")).to(torch.float32)
    orth_err = float((h_mat @ h_mat.T - torch.eye(32)).abs().max().item())
    p_mat = block_scaling.generate_symmetric_matrix(diag)
    sym_err = float((p_mat - p_mat.T).abs().max().item())
    eq9_err = float((p_mat - (h_mat @ torch.diag(diag) @ h_mat.T)).abs().max().item())
    assert orth_err < 1e-5
    assert sym_err < 1e-5
    assert eq9_err < 1e-5

    # Out-of-the-box launcher crash check: --net Llama-2 skips `if args.net is None:` leaving pmodel unbound.
    main_src = (FIXTURES / "main_distill.py").read_text(encoding="utf-8")
    guard_info = _check_main_distill_net_guard(main_src)
    assert guard_info["pmodel_assigned_inside_guard"] is True
    assert guard_info["if_net_none_line"] is not None
    assert guard_info["pmodel_first_use_outside_guard_line"] is not None

    s7b = (FIXTURES / "scripts/run_llama2-7b.sh").read_text(encoding="utf-8")
    s8b = (FIXTURES / "scripts/run_llama3-8b.sh").read_text(encoding="utf-8")
    active_7b_passes_net = any(
        "--net Llama-2" in ln and not ln.lstrip().startswith("#") for ln in s7b.splitlines()
    )
    active_8b_passes_net = any(
        "--net Llama-2" in ln and not ln.lstrip().startswith("#") for ln in s8b.splitlines()
    )
    assert active_7b_passes_net and active_8b_passes_net

    # F4: datautils_block.py:273 hardcodes K=50 instead of Sec. 3.4 stated K=100
    import tempfile

    ds_stub = ModuleType("datasets")
    ds_stub.load_dataset = lambda *a, **k: None  # type: ignore[attr-defined]
    tr_stub = ModuleType("transformers")
    tr_stub.AutoTokenizer = object  # type: ignore[attr-defined]
    du_mod = import_fixture_module(
        FIXTURES / "datautils_block.py",
        "c17_datautils_block",
        stubs={**full_stubs, "datasets": ds_stub, "transformers": tr_stub},
    )

    class _MockTeacher(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
            return (torch.randn(1, 4, 128),)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = str(Path(tmpdir) / "offline_cache")
        mock_loader = [(torch.zeros(1, 4, dtype=torch.long),)]
        offline_loader = du_mod.get_offline_dataset(
            model=_MockTeacher(),
            trainloader=mock_loader,
            source_layer=0,
            save_dir=save_dir,
            args=SimpleNamespace(batch_size=1),
            dev="cpu",
            cache_bs=500,
        )
        _inp, t_probs, topk_idx = next(iter(offline_loader))
        cached_k_probs = int(t_probs.shape[-1])
        cached_k_indices = int(topk_idx.shape[-1])
    assert cached_k_probs == 50 and cached_k_indices == 50

    observed = {
        "code_selected_start_l": start_l_code,
        "eq2_dim_neg1_best_start_l": eq2_best_start_l,
        "dim_neg1_pair13": round(dim_neg1_scores[1], 6),
        "dim_neg1_pair24": round(dim_neg1_scores[2], 6),
        "dim_1_pair13": round(dim_1_scores[1], 6),
        "dim_1_pair24": round(dim_1_scores[2], 6),
        "hadamard_orth_max_err": round(orth_err, 7),
        "linear_patch_sym_max_err": round(sym_err, 7),
        "linear_patch_eq9_max_err": round(eq9_err, 7),
        "if_net_none_line": guard_info["if_net_none_line"],
        "pmodel_first_use_outside_guard_line": guard_info["pmodel_first_use_outside_guard_line"],
        "launchers_pass_net_flag": active_7b_passes_net and active_8b_passes_net,
        "cached_topk_probs_dim": cached_k_probs,
        "cached_topk_indices_dim": cached_k_indices,
    }
    assert_witness_output(CASE_DIR, observed)
