"""Deterministic CPU witness test for C-06 (POCCO)."""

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


def test_c06_pocco_witness() -> None:
    verify_fixture_manifest(CASE_DIR)
    torch.manual_seed(0)

    # F1 & F2: Paper (Sec. 4.1 p. 9, App. E p. 20) states beta=3.5 for bi-objective tasks and beta=4.5
    # for tri-objective tasks (and states no MoE aux_loss in Eq. 5).
    # In POCCO-C, only tri-objective MOTSPTrainer_3obj.py contradicts the paper by hardcoding beta=3.5.
    motsp_src = (FIXTURES / "POCCO-C/MOTSP/POMO/MOTSPTrainer.py").read_text(encoding="utf-8")
    motsp3_src = (FIXTURES / "POCCO-C/MOTSP_3obj/POMO/MOTSPTrainer_3obj.py").read_text(encoding="utf-8")
    mokp_src = (FIXTURES / "POCCO-C/MOKP/POMO/MOKPTrainer.py").read_text(encoding="utf-8")
    mocvrp_src = (FIXTURES / "POCCO-C/MOCVRP/POMO/MOCVRPTrainer.py").read_text(encoding="utf-8")

    aux_commented = all("#     loss_mean = loss_mean + self.model.aux_loss" in s for s in [motsp_src, motsp3_src, mokp_src])
    motsp3_hardcodes_beta_3_5 = "F.sigmoid(3.5 * log_pair_pro" in motsp3_src
    assert aux_commented
    assert motsp3_hardcodes_beta_3_5

    # F3: MOKP and MOCVRP divide log_pair_pro by padded/batch-max token_num rather than per-trajectory length |pi|
    # Note: log_prob has shape (batch, pomo, 1) while padding adds zeros after done; batch-max token_num > |pi_i|
    # attenuates sigmoid(3.5 * delta / token_num). Measure exact attenuation ratio between |pi|=10 vs token_num=15.
    mokp_uses_token_num = "log_pair_pro / token_num" in mokp_src
    mocvrp_uses_token_num = "log_pair_pro / token_num" in mocvrp_src
    assert mokp_uses_token_num and mocvrp_uses_token_num
    delta = torch.tensor([1.0])
    loss_max_pad = float(-torch.log(torch.sigmoid(3.5 * delta / 15.0)).item())
    loss_true_len = float(-torch.log(torch.sigmoid(3.5 * delta / 10.0)).item())

    # F4: Import POCCO-W MOTSPModel with model_params from test_motsp_n100.py -> KeyError on 'num_experts' / 'topk'
    test_src = (FIXTURES / "POCCO-W/MOTSP/POMO/test_motsp_n100.py").read_text(encoding="utf-8")
    tree = ast.parse(test_src)
    mp_assign = next(
        n.value
        for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "model_params"
    )
    model_params = eval(compile(ast.Expression(mp_assign), "<test_motsp_n100>", "eval"), {"__builtins__": {}}, {})

    mod_stub = ModuleType("MoD")
    mod_stub.MoD = nn.Identity
    moe_stub = ModuleType("MOELayer")
    moe_stub.MoE = nn.Identity
    pocco_w_model = import_fixture_module(
        FIXTURES / "POCCO-W/MOTSP/POMO/MOTSPModel.py",
        "c06_pocco_w_motsp",
        stubs={"MoD": mod_stub, "MOELayer": moe_stub},
    )

    missing_key = None
    try:
        pocco_w_model.TSPModel(**model_params)
    except KeyError as exc:
        missing_key = str(exc.args[0])
    assert missing_key in {"num_experts", "topk"}

    observed = {
        "aux_loss_commented_out_in_pocco_c_trainers": aux_commented,
        "motsp3obj_hardcodes_beta_3_5_vs_4_5": motsp3_hardcodes_beta_3_5,
        "mokp_divides_by_batch_token_num": mokp_uses_token_num,
        "mocvrp_divides_by_batch_token_num": mocvrp_uses_token_num,
        "pref_loss_len15_vs_len10": [round(loss_max_pad, 6), round(loss_true_len, 6)],
        "test_motsp_n100_raises_keyerror": missing_key,
    }
    assert_witness_output(CASE_DIR, observed)
