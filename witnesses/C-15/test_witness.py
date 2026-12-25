"""Deterministic CPU witness test for C-15 (GAFFGSUS / 3D Smoothing Filter)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import sympy as sp
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


def test_c15_gaffgsus_witness() -> None:
    verify_fixture_manifest(CASE_DIR)
    torch.manual_seed(0)

    # F1: All 3 base Table 3 inference scripts set test.render_both_views=true and ModelWrapper.test_step concats context+target
    base_scripts = [
        "scripts/infer/base_gsplat.sh",
        "scripts/infer/base_gggs_eanc_fine.sh",
        "scripts/infer/base_gof_eanc_fine.sh",
    ]
    all_render_both = all(
        "test.render_both_views=true" in (FIXTURES / rel).read_text(encoding="utf-8") for rel in base_scripts
    )
    assert all_render_both

    mw_src = (FIXTURES / "src/model/model_wrapper.py").read_text(encoding="utf-8")
    concats_context_and_target = (
        'if self.test_cfg.render_both_views:\n                rgb_gt = torch.cat((batch[\'context\']["image"][0], batch[\'target\']["image"][0]), dim=0)'
        in mw_src
    )
    assert concats_context_and_target

    # Deterministic PSNR sensitivity witness mirroring ModelWrapper.test_step concatenation:
    # 1 context view + 1 target view concatenated; perturbing ONLY context GT shifts reported PSNR by -11.86 dB
    ctx_gt = torch.full((1, 3, 16, 16), 0.5)
    tgt_gt = torch.full((1, 3, 16, 16), 0.5)
    pred_ctx = ctx_gt + 0.03
    pred_tgt = tgt_gt + 0.03

    rgb_gt_clean = torch.cat((ctx_gt, tgt_gt), dim=0)
    rgb_pred = torch.cat((pred_ctx, pred_tgt), dim=0)
    mse_clean = torch.mean((rgb_gt_clean - rgb_pred) ** 2, dim=(1, 2, 3))
    clean_psnr_db = float((-10.0 * torch.log10(mse_clean)).mean().item())

    ctx_perturbed = torch.full((1, 3, 16, 16), 0.99)
    rgb_gt_pert = torch.cat((ctx_perturbed, tgt_gt), dim=0)
    mse_pert = torch.mean((rgb_gt_pert - rgb_pred) ** 2, dim=(1, 2, 3))
    perturbed_psnr_db = float((-10.0 * torch.log10(mse_pert)).mean().item())
    psnr_delta_db = perturbed_psnr_db - clean_psnr_db
    assert psnr_delta_db < -10.0

    # F2: Shipped TnT evaluation index JSONs include Courthouse & Meetingroom contradicted by Sec. 4
    tnt8 = json.loads((FIXTURES / "assets/tnt_evaluation/tnt_ctx_8v_tgt_7v_handcrafted.json").read_text(encoding="utf-8"))
    tnt16 = json.loads((FIXTURES / "assets/tnt_evaluation/tnt_ctx_16v_tgt_15v_handcrafted.json").read_text(encoding="utf-8"))
    has_courthouse_and_meetingroom = all(
        "Courthouse" in d and "Meetingroom" in d for d in (tnt8, tnt16)
    )
    assert has_courthouse_and_meetingroom

    # F3: config/main.yaml enables depth_smooth_loss_weight: 0.01 and fine-tune script does not zero it out
    main_yaml = yaml.safe_load((FIXTURES / "config/main.yaml").read_text(encoding="utf-8"))
    depth_smooth_w = float(main_yaml["train"]["depth_smooth_loss_weight"])
    fine_sh = (FIXTURES / "scripts/train/small_gggs_eanc_fine.sh").read_text(encoding="utf-8")
    fine_disables_smooth = "depth_smooth_loss_weight=0" in fine_sh
    assert depth_smooth_w == 0.01 and not fine_disables_smooth

    # R1 (Reverse Manuscript Drift): encoder_resplat.py computes filter_3d = sqrt(s)*d/f and adds filter_3d^2 -> valid s*(d/f)^2,
    # whereas Eqs. 5-6 print variance s*d/f (dimensionally inconsistent unless ratio is unitless)
    enc_src = (FIXTURES / "src/model/encoder/encoder_resplat.py").read_text(encoding="utf-8")
    squares_filter_3d = "torch.square(filter_3d)" in enc_src
    assert squares_filter_3d

    # Symbolic + numeric dimensional witness matching encoder_resplat.py:704-710
    s_val, d_val, f_val, scale0 = 0.1, 4.0, 200.0, 0.02
    filter_3d = (s_val ** 0.5) * d_val / f_val
    code_var = scale0 ** 2 + filter_3d ** 2
    paper_eq5_var = scale0 ** 2 + s_val * d_val / f_val

    s_sym, d_sym, f_sym = sp.symbols("s d f", positive=True)
    # Covariance scale transformation under Jacobian (d/f)*I multiplies variance s by (d/f)^2
    valid_unprojected_var = sp.simplify(s_sym * (d_sym / f_sym) ** 2)
    printed_eq5_var = s_sym * d_sym / f_sym
    assert valid_unprojected_var != printed_eq5_var

    # Exact analytical context/target view weighting formula matching model_wrapper.py:1275 & 1686
    # (torch.cat((context, target), dim=0) followed by compute_psnr(rgb_gt, rgb).mean().item())
    n_ctx_s, n_tgt_s, psnr_ctx_s, psnr_tgt_s = sp.symbols("N_ctx N_tgt PSNR_ctx PSNR_tgt", real=True)
    psnr_rep_sym = (n_ctx_s * psnr_ctx_s + n_tgt_s * psnr_tgt_s) / (n_ctx_s + n_tgt_s)
    delta_psnr_sym = sp.simplify(psnr_rep_sym - psnr_tgt_s)
    expected_delta_sym = (n_ctx_s / (n_ctx_s + n_tgt_s)) * (psnr_ctx_s - psnr_tgt_s)
    assert sp.simplify(delta_psnr_sym - expected_delta_sym) == 0

    def _check_view_weighting(n_ctx: int, n_tgt: int) -> tuple[float, float, float]:
        ctx_t = torch.full((n_ctx, 3, 16, 16), 0.5)
        tgt_t = torch.full((n_tgt, 3, 16, 16), 0.5)
        pred_c = ctx_t + 0.02
        pred_g = tgt_t + 0.06
        psnr_ctx_v = (-10.0 * torch.log10(torch.mean((ctx_t - pred_c) ** 2, dim=(1, 2, 3)))).mean()
        psnr_tgt_v = (-10.0 * torch.log10(torch.mean((tgt_t - pred_g) ** 2, dim=(1, 2, 3)))).mean()
        cat_gt = torch.cat((ctx_t, tgt_t), dim=0)
        cat_pr = torch.cat((pred_c, pred_g), dim=0)
        psnr_cat_v = (-10.0 * torch.log10(torch.mean((cat_gt - cat_pr) ** 2, dim=(1, 2, 3)))).mean()
        formula_v = (n_ctx * psnr_ctx_v + n_tgt * psnr_tgt_v) / (n_ctx + n_tgt)
        err = float(torch.abs(psnr_cat_v - formula_v).item())
        assert err < 1e-5
        return float(n_ctx / (n_ctx + n_tgt)), float(psnr_cat_v.item() - psnr_tgt_v.item()), err

    w_1v1, _d_1v1, err_1v1 = _check_view_weighting(1, 1)
    w_tnt8, delta_tnt8, err_tnt8 = _check_view_weighting(8, 7)
    w_tnt16, delta_tnt16, err_tnt16 = _check_view_weighting(16, 15)
    # Cross-check 1v1 perturbed witness directly against closed-form formula
    psnr_ctx_pert = float((-10.0 * torch.log10(torch.mean((ctx_perturbed - pred_ctx) ** 2, dim=(1, 2, 3)))).mean().item())
    psnr_tgt_clean = float((-10.0 * torch.log10(torch.mean((tgt_gt - pred_tgt) ** 2, dim=(1, 2, 3)))).mean().item())
    formula_pert_1v1 = 0.5 * (psnr_ctx_pert + psnr_tgt_clean)
    assert abs(formula_pert_1v1 - perturbed_psnr_db) < 1e-5
    max_weighting_err = max(err_1v1, err_tnt8, err_tnt16, abs(formula_pert_1v1 - perturbed_psnr_db))

    observed = {
        "all_3_base_infer_scripts_render_both_views": all_render_both,
        "concats_context_and_target_in_test_step": concats_context_and_target,
        "clean_psnr_db": round(clean_psnr_db, 3),
        "perturbed_context_psnr_db": round(perturbed_psnr_db, 3),
        "psnr_delta_db": round(psnr_delta_db, 3),
        "tnt_jsons_contain_courthouse_and_meetingroom": has_courthouse_and_meetingroom,
        "default_depth_smooth_loss_weight": depth_smooth_w,
        "fine_script_zeroes_depth_smooth": fine_disables_smooth,
        "code_squares_filter_3d": squares_filter_3d,
        "code_var_at_d4_f200": round(code_var, 8),
        "paper_eq5_var_at_d4_f200": round(paper_eq5_var, 8),
        "context_weight_1v1": round(w_1v1, 6),
        "context_weight_tnt_8v_7v": round(w_tnt8, 6),
        "context_weight_tnt_16v_15v": round(w_tnt16, 6),
        "psnr_weighting_formula_max_abs_err_db": round(max_weighting_err, 8),
        "tnt_8v_delta_at_eps002_vs_006_db": round(delta_tnt8, 6),
        "tnt_16v_delta_at_eps002_vs_006_db": round(delta_tnt16, 6),
    }
    assert_witness_output(CASE_DIR, observed)
