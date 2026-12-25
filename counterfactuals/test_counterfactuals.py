"""Offline CPU verification tests for the counterfactuals (3 CPU cases: C-10, C-11, C-13; logged GPU records: C-08, C-14)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

CF_DIR = Path(__file__).resolve().parent
REPO_ROOT = CF_DIR.parent
sys.path.insert(0, str(CF_DIR))
from run_all import build_summary  # noqa: E402


def _assert_close(expected: Any, observed: Any, path: str, rtol: float = 1e-4, atol: float = 1e-5) -> None:
    if isinstance(expected, bool) or isinstance(observed, bool):
        assert type(expected) is type(observed) and expected == observed, f"{path}: {expected!r} != {observed!r}"
        return
    if isinstance(expected, (int, float)) and isinstance(observed, (int, float)):
        assert math.isclose(float(observed), float(expected), rel_tol=rtol, abs_tol=atol), (
            f"{path}: expected {expected}, got {observed}"
        )
        return
    if isinstance(expected, dict):
        assert set(expected.keys()) == set(observed.keys()), f"{path}: key mismatch"
        for k in expected:
            _assert_close(expected[k], observed[k], f"{path}.{k}", rtol=rtol, atol=atol)
        return
    if isinstance(expected, list):
        assert len(expected) == len(observed), f"{path}: list length mismatch"
        for i, (e, o) in enumerate(zip(expected, observed)):
            _assert_close(e, o, f"{path}[{i}]", rtol=rtol, atol=atol)
        return
    assert expected == observed, f"{path}: {expected!r} != {observed!r}"


def _verify_manifest(manifest_path: Path, base_dir: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        target = base_dir / entry["path"]
        raw = target.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        assert len(raw) == entry["bytes"]


def test_c10_counterfactual_manifest() -> None:
    _verify_manifest(REPO_ROOT / "witnesses/C-10/fixtures/MANIFEST.json", REPO_ROOT / "witnesses/C-10/fixtures")


def test_c11_counterfactual_manifest() -> None:
    _verify_manifest(CF_DIR / "C-11/fixtures/MANIFEST.json", CF_DIR / "C-11/fixtures")


def test_c08_external_gpu_counterfactual_record() -> None:
    results_path = CF_DIR / "C-08/results.json"
    patch_path = CF_DIR / "C-08/fix.patch"
    script_path = CF_DIR / "C-08/run_c08_gpu.sh"
    assert results_path.is_file() and patch_path.is_file() and script_path.is_file()

    c08 = json.loads(results_path.read_text(encoding="utf-8"))
    assert c08["case_id"] == "C-08"
    assert c08["commit_sha"] == "aa8817ace9f53120d5d205b9e4cafb3cdaa47803"
    assert len(c08["seeds"]) >= 3
    assert c08["variants"]["original"]["fused_param_fraction"] < 0.20
    assert c08["variants"]["patched"]["fused_param_fraction"] == 1.0
    assert c08["runtime"]["total_gpu_hours"] > 0.0

    # Verify Task 0 (trained from scratch) matches identically between original and patched on every seed
    for o_seed, p_seed in zip(c08["variants"]["original"]["per_seed"], c08["variants"]["patched"]["per_seed"]):
        assert o_seed["tasks"][0]["eval_return_mean"] == p_seed["tasks"][0]["eval_return_mean"]

    summary = json.loads((CF_DIR / "summary.json").read_text(encoding="utf-8"))
    gpu_rec = next(x for x in summary["gpu_major_counterfactual_cases"] if x["case_id"] == "C-08")
    assert gpu_rec["status"] == "completed_external_1gpu"
    _assert_close(
        c08["paired_delta_patched_minus_original"],
        gpu_rec["paired_delta_patched_minus_original"],
        "summary.gpu_major.C-08.paired_delta",
    )


def test_c14_external_gpu_counterfactual_record() -> None:
    results_path = CF_DIR / "C-14/results.json"
    patch_path = CF_DIR / "C-14/fix.patch"
    script_path = CF_DIR / "C-14/run_c14_gpu.sh"
    assert results_path.is_file() and patch_path.is_file() and script_path.is_file()

    c14 = json.loads(results_path.read_text(encoding="utf-8"))
    assert c14["case_id"] == "C-14"
    assert c14["commit_sha"] == "0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2"
    assert len(c14["seeds"]) == 5
    assert c14["runtime"]["all_rc_zero"] is True and c14["runtime"]["any_nan"] is False
    assert c14["runtime"]["total_gpu_hours"] > 0.0

    # beta_frozen & both_fixed keep final_beta == 0.05 bit-for-bit; original & eig_init drift
    for v in ("beta_frozen", "both_fixed"):
        assert all(p["final_beta"] == 0.05 for p in c14["variants"][v]["per_seed"])
    for v in ("original", "eig_init"):
        assert all(p["final_beta"] != 0.05 for p in c14["variants"][v]["per_seed"])
    for v in ("eig_init", "both_fixed"):
        assert c14["variants"][v]["init_lambda_min_n128"] >= 0.5
        assert c14["variants"][v]["init_lambda_max_n128"] <= 1.0

    bf_vs_ei = c14["paired_contrasts"]["both_fixed_minus_eig_init"]
    assert bf_vs_ei["excludes_zero"] is True
    assert bf_vs_ei["mean_delta"] < -0.01
    assert bf_vs_ei["wins_out_of_5"] == 0

    summary = json.loads((CF_DIR / "summary.json").read_text(encoding="utf-8"))
    gpu_rec = next(x for x in summary["gpu_major_counterfactual_cases"] if x["case_id"] == "C-14")
    assert gpu_rec["status"] == "completed_external_1gpu"
    _assert_close(
        c14["paired_contrasts"],
        gpu_rec["paired_contrasts"],
        "summary.gpu_major.C-14.paired_contrasts",
    )


def test_cpu_counterfactuals_end_to_end() -> None:
    update = os.environ.get("UPDATE_COUNTERFACTUALS") == "1"
    summary = build_summary(write_outputs=update)

    assert summary["active_cpu_counterfactual_cases"] == ["C-10", "C-11", "C-13"]
    assert [x["case_id"] for x in summary["gpu_major_counterfactual_cases"]] == ["C-08", "C-14"]

    # C-10 invariants: chained fancy indexing leaves 0 NaNs & locks n_comp=2; np.ix_ masks >0 & unlocks CV
    c10_orig_diag = summary["cases"]["C-10"]["original_cv_diagnostics"]
    c10_patch_diag = summary["cases"]["C-10"]["patched_cv_diagnostics"]
    assert c10_orig_diag["cv_masked_nan_count_max"] == 0
    assert c10_orig_diag["selected_n_comp_counts"] == {"2": 10}
    assert c10_patch_diag["cv_masked_nan_count_min"] > 0
    assert c10_patch_diag["selected_n_comp_counts"] != {"2": 10}

    # C-11 4-way factorial ablation invariants
    c11 = summary["cases"]["C-11"]
    assert set(c11["variants"].keys()) == {"original", "sync_only", "config_only", "full"}
    assert set(c11["paired_deltas_vs_original"].keys()) == {"sync_only", "config_only", "full"}
    mut = c11["prev_buffer_mutation_diagnostic"]
    assert mut["original"]["mean"] > 100.0
    assert mut["config_only"]["mean"] > 100.0
    assert mut["sync_only"]["mean"] == 0.0 and mut["sync_only"]["max"] == 0.0
    assert mut["full"]["mean"] == 0.0 and mut["full"]["max"] == 0.0
    assert c11["variants"]["full"]["summary"]["graph_connectivity"]["mean"] < c11["variants"]["original"]["summary"]["graph_connectivity"]["mean"]

    # C-13 invariants
    c13_sat = summary["cases"]["C-13"]["sweep_comparison"][-1]
    assert c13_sat["rho"] == 1.0
    assert c13_sat["edge_null_original"] < 0.75 and c13_sat["edge_null_patched"] == 1.0
    assert c13_sat["path_null_original"] < 0.55 and c13_sat["path_null_patched"] == 1.0

    if not update:
        expected = json.loads((CF_DIR / "summary.json").read_text(encoding="utf-8"))
        # elapsed_seconds is wall-clock timing; compare deterministic quantitative payloads only
        _assert_close(expected["cases"], summary["cases"], "counterfactuals.summary.cases")
        _assert_close(expected["scope_note"], summary["scope_note"], "counterfactuals.summary.scope_note")
        _assert_close(expected["gpu_spend_usd"], summary["gpu_spend_usd"], "counterfactuals.summary.gpu_spend_usd")
        _assert_close(
            expected["active_cpu_counterfactual_cases"],
            summary["active_cpu_counterfactual_cases"],
            "counterfactuals.summary.active_cpu_counterfactual_cases",
        )
        _assert_close(
            expected["gpu_major_counterfactual_cases"],
            summary["gpu_major_counterfactual_cases"],
            "counterfactuals.summary.gpu_major_counterfactual_cases",
        )
