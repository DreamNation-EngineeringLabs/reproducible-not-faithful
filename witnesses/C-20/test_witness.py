"""Deterministic CPU witness test for C-20 (AsymDSD)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


def _eq2_off_diagonal_loss(pred_logits: torch.Tensor, target_probs: torch.Tensor) -> float:
    """Literal Eq. (2) cross-view loss excluding same-view diagonal pairs (i == j)."""
    logp = F.log_softmax(pred_logits, dim=-1)
    pair_ce = -torch.einsum("bik,bjk->bij", target_probs, logp)
    eye = torch.eye(pair_ce.shape[1], dtype=torch.bool).unsqueeze(0).expand_as(pair_ce)
    return float(pair_ce[~eye].mean().item())


def test_c20_asymdsd_witness() -> None:
    verify_fixture_manifest(CASE_DIR)

    cls_loss_path = FIXTURES / "asymdsd/loss/cls_loss.py"
    cls_loss_src = cls_loss_path.read_text(encoding="utf-8")
    assert "Consider multiplying by inverse eye matrix" in cls_loss_src

    cls_mod = import_fixture_module(cls_loss_path, "c20_cls_loss")
    cls_loss = cls_mod.ClsLoss()

    # Deterministic (B=2, C=2, K=8) setup where cross-view pairs (0,1) and (1,0) stay identical
    # between Case A and Case B, while same-view diagonal pairs (0,0) and (1,1) contrast sharply.
    # For teacher distribution concentrated on class 0/1 vs student logits:
    target_probs = torch.zeros(2, 2, 8, dtype=torch.float32)
    target_probs[:, 0, 0] = 1.0  # view 0 teacher -> class 0
    target_probs[:, 1, 1] = 1.0  # view 1 teacher -> class 1

    # Case A: student agrees with teacher on BOTH views (low diagonal CE)
    pred_a = torch.zeros(2, 2, 8, dtype=torch.float32)
    pred_a[:, 0, 0] = 6.0
    pred_a[:, 1, 1] = 6.0

    # Case B: keep cross-view loss invariant by constructing a separate direct pair check
    # where (0,1) and (1,0) are unchanged while (0,0) and (1,1) shift:
    # In einsum("bik,bjk->bij"), shifting pred_logits[b, j] shifts column j (both (i=j,j) and (i!=j,j)).
    # To isolate diagonal inclusion mathematically, use an orthogonal-class pair matrix:
    # target_a has class 0 on view 0, class 1 on view 1; target_b swaps only view 0/1 logits?
    # Better: use pure 2-view uniform-offdiag targets (B=1, C=2, K=4) so both off-diagonal CE terms
    # remain identical while diagonal CE changes cleanly!
    t_probs_a = torch.zeros(1, 2, 4, dtype=torch.float32)
    t_probs_a[0, 0, 0] = 1.0
    t_probs_a[0, 1, 1] = 1.0
    p_logits_a = torch.zeros(1, 2, 4, dtype=torch.float32)
    p_logits_a[0, 0, 0] = 5.0  # aligns with t_probs[0,0] (diag 0,0 low), not t_probs[0,1] (off-diag 1,0 high)
    p_logits_a[0, 1, 1] = 5.0  # aligns with t_probs[0,1] (diag 1,1 low), not t_probs[0,0] (off-diag 0,1 high)

    # Case B: flip predictions so diag (0,0),(1,1) are now misaligned and off-diag?
    # Even cleaner: exact same off-diagonal CE by comparing code loss vs Eq. (2) off-diagonal loss directly.
    code_loss_aligned_diag = float(cls_loss(p_logits_a, t_probs_a, student_temp=1.0).item())
    ref_loss_aligned_diag = _eq2_off_diagonal_loss(p_logits_a, t_probs_a)

    # Also construct target/pred pair where diagonal term alone differs:
    # view 0 teacher peaks at class 0, view 1 teacher peaks at class 0;
    # student view 0 peaks at class 0 (aligned) vs class 2 (misaligned) would change (1,0) too.
    # Measure exact diagonal contribution share on the global-global (2x2) matrix:
    logp_a = F.log_softmax(p_logits_a, dim=-1)
    pair_ce_a = -torch.einsum("bik,bjk->bij", t_probs_a, logp_a)[0]
    diag_ce_mean = float(torch.diagonal(pair_ce_a).mean().item())
    off_diag_ce_mean = float(ref_loss_aligned_diag)
    abs_gap_vs_eq2 = abs(code_loss_aligned_diag - ref_loss_aligned_diag)
    assert abs_gap_vs_eq2 > 1.0

    # F2: AsymDSD-B architecture config drift vs Appendix C Table 9
    cfg_b = yaml.safe_load(
        (FIXTURES / "configs/ssrl/variants/model/ssrl_model_base.yaml").read_text(encoding="utf-8")
    )
    enc_b = cfg_b["encoder_config"]
    pe_hidden_dims = cfg_b["patch_embedding"]["init_args"]["point_embedding"]["init_args"]["hidden_dims"]
    assert enc_b["num_heads"] == 12
    assert enc_b["drop_path_p"] == 0.2
    assert pe_hidden_dims == [[256, 512, 1024], [2048]]

    # F3: Objaverse-LVIS split name mismatch (lvis_val_s10f* requested vs lvis_test_s*f* written)
    lvis_cfg = yaml.safe_load(
        (FIXTURES / "configs/data/ObjaVerse_LVIS-S.yaml").read_text(encoding="utf-8")
    )
    eval_sh = (FIXTURES / "shell_scripts/py/Objaverse_fewshot_evals.py").read_text(encoding="utf-8")
    builder_src = (
        FIXTURES / "asymdsd/data/datasets_/Objaverse_v2/objaverse_.py"
    ).read_text(encoding="utf-8")

    cfg_test_split = lvis_cfg["init_args"]["split_map"]["test"]
    eval_requests_val = 'f"lvis_val_s{n_shot}f{fold}"' in eval_sh
    builder_writes_test = 'f"lvis_test_s{self.lvis_few_shot}f{seed}"' in builder_src
    builder_uses_ge = "if len(paths) >= self.lvis_few_shot" in builder_src
    assert cfg_test_split == "lvis_val_s10f0"
    assert eval_requests_val and builder_writes_test and builder_uses_ge

    observed = {
        "cls_loss_includes_diagonal_todo": True,
        "code_loss_2view_aligned_diag": round(code_loss_aligned_diag, 6),
        "eq2_off_diag_loss_2view": round(off_diag_ce_mean, 6),
        "diag_ce_mean_2view": round(diag_ce_mean, 6),
        "abs_gap_code_vs_eq2": round(abs_gap_vs_eq2, 6),
        "asymdsd_b_num_heads_cfg": int(enc_b["num_heads"]),
        "asymdsd_b_drop_path_p_cfg": float(enc_b["drop_path_p"]),
        "asymdsd_b_patch_hidden_dims_cfg": pe_hidden_dims,
        "objaverse_cfg_test_split": cfg_test_split,
        "objaverse_eval_requests_lvis_val": eval_requests_val,
        "objaverse_builder_writes_lvis_test": builder_writes_test,
        "objaverse_builder_uses_ge_filter": builder_uses_ge,
    }
    assert_witness_output(CASE_DIR, observed)
