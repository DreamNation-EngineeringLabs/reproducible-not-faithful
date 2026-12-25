"""Deterministic CPU witness test for C-07 (GeneFlow)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


def test_c07_geneflow_witness() -> None:
    verify_fixture_manifest(CASE_DIR)
    torch.manual_seed(0)

    unet_stub = ModuleType("src.unet")
    unet_stub.RNAConditionedUNet = nn.Identity
    src_pkg = ModuleType("src")
    src_pkg.unet = unet_stub

    single_mod = import_fixture_module(
        FIXTURES / "src/single_model.py",
        "c07_single_model",
        stubs={"src": src_pkg, "src.unet": unet_stub},
    )
    rf_mod = import_fixture_module(FIXTURES / "rectified/rectified_flow.py", "c07_rectified_flow")

    # F1: RNAEncoder puts nn.LayerNorm at encoder[0] when use_layer_norm=True (so rectified_train penalizes LayerNorm gain!)
    enc_ln = single_mod.RNAEncoder(input_dim=8, hidden_dims=[16], output_dim=8, use_gene_relations=False, use_layer_norm=True)
    enc_no_ln = single_mod.RNAEncoder(input_dim=8, hidden_dims=[16], output_dim=8, use_gene_relations=False, use_layer_norm=False)
    is_layernorm_at_0 = isinstance(enc_ln.encoder[0], nn.LayerNorm)
    enc0_weight_ndim_ln = int(enc_ln.encoder[0].weight.ndim)
    no_ln_has_weight = hasattr(enc_no_ln.encoder[0], "weight")
    assert is_layernorm_at_0 and enc0_weight_ndim_ln == 1 and not no_ln_has_weight

    # Autograd check: L1 penalty on encoder[0].weight places non-zero gradient exclusively on LayerNorm gain,
    # leaving the first linear projection weight W_1 (inside encoder[1]) with grad is None (0.0).
    enc_ln.zero_grad()
    l1_penalty = torch.sum(torch.abs(enc_ln.encoder[0].weight)) * 0.001
    l1_penalty.backward()
    ln_grad_nonzero = bool(enc_ln.encoder[0].weight.grad is not None and enc_ln.encoder[0].weight.grad.abs().sum().item() > 0.0)
    w1_param = next(p for p in enc_ln.encoder[1].parameters() if p.ndim == 2)
    w1_l1_grad_is_none = w1_param.grad is None
    assert ln_grad_nonzero and w1_l1_grad_is_none

    # Confirm rectified_train.py penalizes encoder[0].weight directly
    train_src = (FIXTURES / "rectified/rectified_train.py").read_text(encoding="utf-8")
    penalizes_encoder0 = "encoder[0].weight" in train_src and "l1_penalty" in train_src
    assert penalizes_encoder0

    # F2: RectifiedFlow.sample_path drops d(eps_t)/dt from Eq. (9) velocity and leaves self.noise_schedule(t) unused in x_t
    # (note: sigma=0.05 in x_t matches Eq. (8) text on p. 5; Eq. (9) velocity omits d(eps_t)/dt).
    rf = rf_mod.RectifiedFlow(sigma_min=0.002, sigma_max=80.0)
    x_1 = torch.ones((2, 4))
    t = torch.tensor([0.2, 0.8])
    noise = torch.zeros_like(x_1)
    torch.manual_seed(42)
    path_out = rf.sample_path(x_1, t, noise=noise)
    drops_deps_dt = (
        "* (math.pi / 2) * torch.cos" in (FIXTURES / "rectified/rectified_flow.py").read_text(encoding="utf-8")
        and "d_eps" not in (FIXTURES / "rectified/rectified_flow.py").read_text(encoding="utf-8")
        and "stochastic_noise" not in (FIXTURES / "rectified/rectified_flow.py").read_text(encoding="utf-8").split("velocity =")[1].split("\n")[0]
    )
    sigma_t_unused_in_xt = float(path_out["sigma_t"][0].item()) > 10.0  # ~64.0 vs 0.05 in Eq. (8)

    # F3: DOPRI5Solver stage 7 reuses a[5] instead of b -> |x_6 - x_7| == 0.0 (corrupting 4th-order error estimate)
    calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _spy_model(x: torch.Tensor, t_batch: torch.Tensor, _rna: torch.Tensor) -> torch.Tensor:
        calls.append((x.detach().clone(), t_batch.detach().clone()))
        return torch.ones_like(x) * 0.25

    solver = rf_mod.DOPRI5Solver(model=_spy_model, rectified_flow=rf)
    x0 = torch.zeros((1, 4))
    solver._dormand_prince_step(x0, t=0.0, dt=0.1, rna_expr=torch.zeros((1, 4)), batch_size=1, device="cpu")
    assert len(calls) == 7
    stage6_vs_7_diff = float((calls[5][0] - calls[6][0]).abs().max().item())
    assert stage6_vs_7_diff == 0.0

    # F4: Actually execute import of rectified_generate.py and confirm ModuleNotFoundError on rectified.rectified_utils
    gen_stubs: dict[str, ModuleType] = {}
    for mod_name in [
        "torchvision",
        "pandas",
        "matplotlib",
        "matplotlib.pyplot",
        "src",
        "src.single_model",
        "src.utils",
        "src.multi_model",
        "src.dataset",
        "src.single_model_deprecation",
        "src.multi_model_deprecation",
        "src.stain_normalization",
        "rectified",
        "rectified.rectified_flow",
    ]:
        gen_stubs[mod_name] = ModuleType(mod_name)
    gen_stubs["torchvision"].transforms = ModuleType("transforms")
    gen_stubs["src.single_model"].RNAtoHnEModel = object
    gen_stubs["src.utils"].setup_parser = lambda *a, **k: None
    gen_stubs["src.utils"].parse_adata = lambda *a, **k: None
    gen_stubs["src.multi_model"].MultiCellRNAtoHnEModel = object
    gen_stubs["src.multi_model"].prepare_multicell_batch = lambda *a, **k: None
    for attr in [
        "CellImageGeneDataset",
        "PatchImageGeneDataset",
        "patch_collate_fn",
        "load_preprocessed_hest1k_singlecell_data",
        "OnDemandMultiSampleHestXeniumDataset",
        "multi_sample_hest_xenium_collate_fn",
        "FastSeparatePatchDataset",
        "fast_separate_patch_collate_fn",
    ]:
        setattr(gen_stubs["src.dataset"], attr, object)
    gen_stubs["src.single_model_deprecation"].RNAtoHnEModel = object
    gen_stubs["src.multi_model_deprecation"].MultiCellRNAtoHnEModel = object
    gen_stubs["src.stain_normalization"].normalize_staining_rgb_skimage_hist_match = lambda *a, **k: None
    gen_stubs["rectified.rectified_flow"].RectifiedFlow = rf_mod.RectifiedFlow
    with pytest.raises(ModuleNotFoundError) as exc_info:
        import_fixture_module(FIXTURES / "rectified/rectified_generate.py", "c07_rectified_generate", stubs=gen_stubs)
    missing_mod_name = str(exc_info.value.name)
    assert missing_mod_name == "rectified.rectified_utils"

    observed = {
        "encoder0_is_layernorm_when_enabled": is_layernorm_at_0,
        "encoder0_weight_ndim": enc0_weight_ndim_ln,
        "ln_grad_nonzero": ln_grad_nonzero,
        "w1_l1_grad_is_none": w1_l1_grad_is_none,
        "rectified_train_penalizes_encoder0_weight": penalizes_encoder0,
        "dopri5_num_model_evals": len(calls),
        "dopri5_stage6_vs_stage7_max_diff": stage6_vs_7_diff,
        "sample_path_drops_d_eps_dt": drops_deps_dt,
        "noise_schedule_unused_in_xt": sigma_t_unused_in_xt,
        "rectified_generate_missing_module": missing_mod_name,
    }
    assert_witness_output(CASE_DIR, observed)
