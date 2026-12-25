"""Deterministic CPU witness test for C-02 (MIA-audit-GNN)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


def _make_c02_stubs() -> dict[str, ModuleType]:
    stubs: dict[str, ModuleType] = {}
    for name in [
        "datasetup",
        "evaluation",
        "models",
        "trainer",
        "utils",
        "matplotlib",
        "matplotlib.pyplot",
        "sklearn",
        "sklearn.metrics",
        "sklearn.model_selection",
        "torch_geometric",
        "torch_geometric.nn",
        "torch_geometric.data",
        "torch_geometric.utils",
        "torchmetrics",
        "tqdm",
        "tqdm.auto",
        "laplace",
    ]:
        mod = ModuleType(name)
        stubs[name] = mod

    stubs["matplotlib.pyplot"].__dict__.update({"figure": lambda *a, **k: None})
    stubs["sklearn.metrics"].roc_auc_score = lambda *a, **k: 0.5
    stubs["sklearn.model_selection"].train_test_split = lambda *a, **k: ([], [])
    stubs["torch_geometric.nn"].MLP = object
    stubs["torch_geometric.data"].Data = object
    stubs["torch_geometric.utils"].__dict__.update(
        {k: (lambda *a, **k: None) for k in ["subgraph", "k_hop_subgraph", "degree", "index_to_mask", "mask_to_index"]}
    )
    stubs["torchmetrics"].Accuracy = lambda *a, **k: None
    stubs["tqdm.auto"].tqdm = lambda x, **k: x
    stubs["laplace"].Laplace = object
    return stubs


class _TinyLogitModel(nn.Module):
    def __init__(self, bias: float) -> None:
        super().__init__()
        self.bias = bias

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((x.shape[0], 2), dtype=torch.float32)
        out[:, 1] = x[:, 0] + self.bias
        return out


def test_c02_mia_audit_gnn_witness() -> None:
    verify_fixture_manifest(CASE_DIR)
    torch.manual_seed(0)

    attacks = import_fixture_module(
        FIXTURES / "src/attacks.py",
        "c02_attacks",
        stubs=_make_c02_stubs(),
    )

    # Check config.yaml declares 8 shadow models (1/6 datasets bundled/synthetic; Cora G-BASE config omitted)
    cfg_yaml = yaml.safe_load((FIXTURES / "config.yaml").read_text(encoding="utf-8"))
    assert cfg_yaml["cora-GCN"]["num_shadow_models"] == 8

    # F1: G_BASE.__init__ sets self.prior = 0.5 when config lacks .prior, then G_BASE.score reads config.prior -> AttributeError
    graph = SimpleNamespace(num_nodes=6, x=torch.randn(6, 3), y=torch.tensor([0, 1, 0, 1, 0, 1]))
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    target_model = _TinyLogitModel(0.2)
    shadow_models = [(_TinyLogitModel(0.1 * i), torch.tensor([True, False, True, False, True, False])) for i in range(4)]
    cfg_no_prior = SimpleNamespace(
        offline=False,
        sampling_strategy="model-independent",
        Z_frac=0.5,
        rmia_gamma=1.0,
        device="cpu",
    )
    gbase = attacks.G_BASE(
        target_model=target_model,
        graph=graph,
        loss_fn=loss_fn,
        config=cfg_no_prior,
        shadow_models=shadow_models,
    )
    gbase_init_prior = float(gbase.prior)
    assert gbase_init_prior == 0.5

    sub = SimpleNamespace(x=graph.x[:2], edge_index=torch.empty((2, 0), dtype=torch.long), y=graph.y[:2])
    score_raised_attr_error = False
    try:
        gbase.score(sub, sub, target_idx=0)
    except AttributeError:
        score_raised_attr_error = True
    assert score_raised_attr_error

    # F2: RMIA.run_attack leaves p_z 2D (K, num_z) unaveraged and sets interp_param=None when offline omitted
    rmia = attacks.RMIA(
        target_model=target_model,
        graph=graph,
        loss_fn=loss_fn,
        config=cfg_no_prior,
        shadow_models=shadow_models,
    )
    scores = rmia.run_attack(torch.tensor([0, 1, 2]))
    assert scores.shape == (3,)
    rmia_src = (FIXTURES / "src/attacks.py").read_text(encoding="utf-8")
    pz_not_meaned = "assert p_z.shape == (len(self.shadow_models), self.num_z)" in rmia_src
    assert pz_not_meaned
    assert rmia.interp_param is None

    observed = {
        "gbase_init_default_prior": gbase_init_prior,
        "gbase_score_missing_config_prior_raises": score_raised_attr_error,
        "rmia_pz_2d_unaveraged": pz_not_meaned,
        "rmia_interp_param_is_none": rmia.interp_param is None,
        "rmia_sample_scores": [round(float(x), 6) for x in scores.tolist()],
    }
    assert_witness_output(CASE_DIR, observed)
