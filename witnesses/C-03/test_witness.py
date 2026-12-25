"""Deterministic CPU witness test for C-03 (CLAMP)."""

from __future__ import annotations

import configparser
import sys
from pathlib import Path
from types import ModuleType

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


class _FakeResNet:
    conv1 = object()
    maxpool = object()
    fc = type("FC", (), {"in_features": 2048})()


def test_c03_clamp_witness() -> None:
    verify_fixture_manifest(CASE_DIR)
    torch.manual_seed(0)

    loss_mod = import_fixture_module(FIXTURES / "model/loss_module.py", "c03_loss_module")

    # Stub torchvision to verify BackboneNet._replace_conv1 and projection MLP
    tv_stub = ModuleType("torchvision")
    models_stub = ModuleType("torchvision.models")
    models_stub.resnet50 = lambda weights=None: _FakeResNet()
    tv_stub.models = models_stub
    models_mod = import_fixture_module(
        FIXTURES / "model/models.py",
        "c03_models",
        stubs={"torchvision": tv_stub, "torchvision.models": models_stub},
    )

    # F1: Active LogRepulsiveEllipsoidPackingLossUnitNorm clamps sum_radii at [1e-3, 1.5]
    # and divides trace by rank m = min(D, n_views) rather than Eq. 1 batch size b (Reverse Drift)
    criterion = loss_mod.LogRepulsiveEllipsoidPackingLossUnitNorm(n_views=4, batch_size=2, rs=2.0)
    assert criterion.min_margin == 1e-3
    assert criterion.max_range == 1.5

    preds = torch.randn(8, 16)
    loss_val = criterion(preds, labels=None)
    radii = criterion.record["radii"]
    assert torch.isfinite(loss_val)

    # Check exact code formula: rs * sqrt(trace / min(D, n_views))
    raw_sum_radii = float((radii[0] + radii[1] + 1e-6).item())
    assert raw_sum_radii > 1.5  # proves max_range=1.5 clamp is active on synthetic unit-norm views

    # Verify Reverse Drift: code uses m=min(D, V)=4, while Eq. 1 prints batch_size b=2
    # Create fixed normalized views to inspect radii ratio under m vs b
    v, b, d = 4, 2, 16
    p = preds.reshape(v, b, d)
    p = p - p.mean(dim=(0, 1))
    p = torch.nn.functional.normalize(p, dim=-1)
    p = p - p.mean(dim=0)
    traces = torch.sum(p.permute(1, 0, 2) ** 2, dim=(1, 2)) / (v - 1.0)
    expected_code_r = 2.0 * torch.sqrt(traces / min(d, v) + 1e-12)
    eq1_b_r = 2.0 * torch.sqrt(traces / b + 1e-12)
    assert torch.allclose(radii, expected_code_r, atol=1e-6)

    # F2: examples/imagenet100_8views/config.ini sets n_views=4
    ini = configparser.ConfigParser()
    ini.read(FIXTURES / "examples/imagenet100_8views/config.ini")
    imagenet_views = int(ini["DATA"]["n_views"])
    assert imagenet_views == 4

    # F3: BackboneNet uses 3x3 conv1 + config-driven projection MLP ([2048, 256] in default_config_cifar10.ini)
    # vs Sec. 3.2.2 prose stating 1x1 + [2048, 128] (note v1 Appendix table already printed [2048, 256]).
    cifar_ini = configparser.ConfigParser()
    cifar_ini.read(FIXTURES / "default_configs/default_config_cifar10.ini")
    cfg_proj_dim = [int(x.strip()) for x in cifar_ini["SSL"]["proj_dim"].strip("[]").split(",")]
    cfg_proj_out_dim = int(cifar_ini["SSL"]["proj_out_dim"])
    net = models_mod.BackboneNet(
        resnet_type="resnet50",
        prune=True,
        use_projection_head=True,
        proj_dim=cfg_proj_dim,
        proj_out_dim=cfg_proj_out_dim,
    )
    conv1_kernel = tuple(net.net.conv1.kernel_size)
    mlp_first_out = int(net.projection_head[0].out_features)
    mlp_second_out = int(net.projection_head[2].out_features)
    assert conv1_kernel == (3, 3)
    assert mlp_first_out == 2048 and mlp_second_out == 256

    observed = {
        "min_margin": float(criterion.min_margin),
        "max_range": float(criterion.max_range),
        "raw_sum_radii_exceeds_clamp": bool(raw_sum_radii > criterion.max_range),
        "radii_code_m_mean": round(float(radii.mean().item()), 6),
        "radii_eq1_b_mean": round(float(eq1_b_r.mean().item()), 6),
        "imagenet100_8views_n_views": imagenet_views,
        "conv1_kernel": list(conv1_kernel),
        "mlp_hidden_dims": [mlp_first_out, mlp_second_out],
    }
    assert_witness_output(CASE_DIR, observed)
