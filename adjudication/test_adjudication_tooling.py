"""Unit tests for the blinded packets, 4-tier N=20 CSV schemas, and Cohen's kappa calculation."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compute_kappa import (  # noqa: E402
    ENUMS,
    EXPECTED_CASES,
    EXPECTED_CASES_S1B,
    STRATUM_1_CASES,
    STRATUM_2_CASES,
    cohen_kappa,
    compute_pairwise_report,
    load_rating_sheet,
)
from generate_blinded_packets import BLINDING_FORBIDDEN_RE  # noqa: E402


def test_blinded_packets_complete_and_unleaked() -> None:
    packets_dir = ROOT / "adjudication/blinded_packets"
    for cid in EXPECTED_CASES:
        p = packets_dir / f"{cid}.md"
        assert p.is_file(), f"Missing blinded packet: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "## 1. Manuscript Obligation" in txt
        assert "## 2. Pinned Code Coordinates" in txt
        assert "## 3. Active Execution-Path Trace" in txt
        assert "## 4. Innocent-Explanation Check" in txt
        assert "## 5. Three-Level Evidentiary Separation" in txt
        assert "## 6. Deterministic CPU Witness Output" in txt
        match = BLINDING_FORBIDDEN_RE.search(txt)
        assert match is None, f"Blinding leak in {p}: {match.group(0)!r}"


def test_rating_templates_and_primary_baseline() -> None:
    tmpl = ROOT / "adjudication/rating_sheet_template.csv"
    with tmpl.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert "borderline_upgrade_rationale" not in (reader.fieldnames or [])
        rows = list(reader)
    assert [r["case_id"] for r in rows] == EXPECTED_CASES
    for r in rows:
        assert r["forward_fidelity"] == ""

    s1b_tmpl = ROOT / "adjudication/rating_sheet_s1b_template.csv"
    with s1b_tmpl.open(newline="", encoding="utf-8") as f:
        s1b_rows = list(csv.DictReader(f))
    assert [r["case_id"] for r in s1b_rows] == EXPECTED_CASES_S1B
    for r in s1b_rows:
        assert r["forward_fidelity"] == ""

    primary = load_rating_sheet(ROOT / "adjudication/ratings_primary_audit.csv", expected_cases=EXPECTED_CASES)
    cohort = json.loads((ROOT / "data/cohort_n20.json").read_text(encoding="utf-8"))["repositories"]
    assert len(primary) == len(cohort) == 20
    assert primary["C-10"]["forward_fidelity"] == "Moderate"
    assert primary["C-10"]["replay_barrier"] == "None"
    assert primary["C-12"]["forward_fidelity"] == "Minor"
    assert primary["C-04"]["forward_fidelity"] == "Moderate"
    assert primary["C-16"]["forward_fidelity"] == "Moderate"
    assert primary["C-09"]["forward_fidelity"] == "Conforming"
    assert primary["C-17"]["forward_fidelity"] == "Major"
    assert primary["C-18"]["forward_fidelity"] == "Moderate"
    assert primary["C-19"]["forward_fidelity"] == "Major"
    assert primary["C-20"]["forward_fidelity"] == "Moderate"


def test_linear_weighted_and_unweighted_kappa_4tier(tmp_path: Path) -> None:
    cats_fwd = ENUMS["forward_fidelity"]
    assert cats_fwd == ["Conforming", "Minor", "Moderate", "Major"]

    # Exact agreement with non-degenerate prevalence -> kappa = 1.0
    a_exact = ["Major"] * 6 + ["Moderate"] * 8 + ["Minor"] + ["Conforming"]
    res_exact = cohen_kappa(a_exact, a_exact, cats_fwd, linear_weighted=True)
    assert res_exact["raw_agreement"] == 1.0
    assert res_exact["cohen_kappa"] == 1.0
    assert res_exact["prevalence_degenerate"] is False

    # Prevalence-degenerate all-positive agreement -> None / "N/A (p_e = 1.0)"
    res_deg = cohen_kappa(["Yes"] * 20, ["Yes"] * 20, ENUMS["active_breach_confirmed"], linear_weighted=False)
    assert res_deg["raw_agreement"] == 1.0
    assert res_deg["expected_agreement"] == 1.0
    assert res_deg["cohen_kappa"] is None
    assert res_deg["cohen_kappa_display"] == "N/A (p_e = 1.0)"
    assert res_deg["prevalence_degenerate"] is True

    # 1-step ordinal disagreement weighs 2/3 vs 0 for unweighted
    b_1step = list(a_exact)
    b_1step[6] = "Major"
    b_1step[14] = "Moderate"
    k_lin_1 = cohen_kappa(a_exact, b_1step, cats_fwd, linear_weighted=True)
    k_unw_1 = cohen_kappa(a_exact, b_1step, cats_fwd, linear_weighted=False)
    assert 0.0 < k_unw_1["cohen_kappa"] < k_lin_1["cohen_kappa"] < 1.0

    # 2-step ordinal disagreement (Minor -> Major) drops linear kappa more than 1-step
    b_2step = list(a_exact)
    b_2step[6] = "Major"
    b_2step[14] = "Major"
    k_lin_2 = cohen_kappa(a_exact, b_2step, cats_fwd, linear_weighted=True)
    assert k_lin_2["cohen_kappa"] < k_lin_1["cohen_kappa"]

    # End-to-end pairwise report with simulated 4-tier disagreement on C-12
    primary_path = ROOT / "adjudication/ratings_primary_audit.csv"
    primary = load_rating_sheet(primary_path, expected_cases=EXPECTED_CASES)
    rater_b_path = tmp_path / "ratings_rater_B.csv"
    with primary_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["case_id"] == "C-12":
            r["forward_fidelity"] = "Moderate"
            r["notes"] = "Simulated 4-tier disagreement."
    with rater_b_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    rater_b = load_rating_sheet(rater_b_path, expected_cases=EXPECTED_CASES)
    report = compute_pairwise_report({"Primary Audit": primary, "Rater B": rater_b})
    assert len(report["pre_consensus_disagreements"]) == 1
    assert report["pre_consensus_disagreements"][0]["case_id"] == "C-12"


def test_completed_4tier_kappa_and_adjudicated_n20() -> None:
    rater_a = load_rating_sheet(ROOT / "adjudication/ratings_rater_a.csv", expected_cases=EXPECTED_CASES)
    assert len(rater_a) == 20
    assert rater_a["C-10"]["forward_fidelity"] == "Moderate"
    assert rater_a["C-10"]["replay_barrier"] == "None"
    assert rater_a["C-12"]["forward_fidelity"] == "Minor"
    assert rater_a["C-18"]["forward_fidelity"] == "Major"

    kappa = json.loads((ROOT / "adjudication/kappa_report.json").read_text(encoding="utf-8"))
    assert kappa["status"] == "completed_4tier_adjudication"
    assert kappa["schema_version"] == "4-tier"
    assert kappa["raters"] == ["Primary Audit", "Rater A"]
    assert kappa["n_cases"] == 20
    metrics = kappa["pairwise_agreement"][0]["metrics"]
    assert metrics["active_breach_confirmed"]["cohen_kappa"] is None
    assert metrics["active_breach_confirmed"]["cohen_kappa_display"] == "N/A (p_e = 1.0)"
    assert metrics["active_breach_confirmed"]["prevalence_degenerate"] is True
    assert metrics["forward_fidelity"]["cohen_kappa"] == 0.710145
    assert metrics["reverse_drift"]["cohen_kappa"] == 1.0
    assert metrics["replay_barrier"]["cohen_kappa"] == 0.789474
    assert len(kappa["pre_consensus_disagreements"]) == 6

    s1_metrics = kappa["stratified_agreement"]["stratum_1_n16"]["pairwise_agreement"][0]["metrics"]
    assert s1_metrics["active_breach_confirmed"]["cohen_kappa_display"] == "N/A (p_e = 1.0)"
    assert s1_metrics["forward_fidelity"]["cohen_kappa"] == 0.648352
    assert s1_metrics["reverse_drift"]["cohen_kappa"] == 1.0
    assert s1_metrics["replay_barrier"]["cohen_kappa"] == 0.722543

    recon = kappa["reconciliation_summary"]
    assert recon["total_reconciled_cases"] == 10
    assert recon["disagreement_resolutions"] == ["C-03", "C-04", "C-08", "C-09", "C-18"]
    assert recon["unanimous_consensus_overrides"] == ["C-02", "C-11", "C-12", "C-13", "C-15"]

    adj = json.loads((ROOT / "data/adjudicated_n20.json").read_text(encoding="utf-8"))
    assert adj["adjudication_status"] == "completed_4tier_adjudication"
    assert adj["status"] == "completed_4tier_adjudication_n20"
    repos = adj["repositories"]
    assert len(repos) == 20
    assert [r["id"] for r in repos] == EXPECTED_CASES
    for r in repos:
        assert "borderline_major" not in r
        cid = r["id"]
        assert r["audit_status"] == "adjudicated_n20"
        assert r["second_rater_ratings"]["Rater A"] == {k: rater_a[cid][k] for k in ENUMS}
    reconciled_ids = {r["id"] for r in repos if "reconciliation_note" in r}
    assert reconciled_ids == {"C-02", "C-03", "C-04", "C-08", "C-09", "C-11", "C-12", "C-13", "C-15", "C-18"}

    assert adj["summary_counts"]["full_n20"] == {
        "n": 20,
        "forward_fidelity": {"major_violation": 7, "moderate_drift": 9, "minor_drift": 3, "conforming": 1},
        "reverse_drift": {"yes": 4, "no": 16},
        "replay_barrier": {"none": 5, "script_crash": 4, "retrain_or_data": 10, "cache_or_scorer": 1},
    }
    assert adj["summary_counts"]["stratum_1_n16"] == {
        "n": 16,
        "forward_fidelity": {"major_violation": 5, "moderate_drift": 7, "minor_drift": 3, "conforming": 1},
        "reverse_drift": {"yes": 3, "no": 13},
        "replay_barrier": {"none": 5, "script_crash": 4, "retrain_or_data": 7, "cache_or_scorer": 0},
    }
    assert adj["summary_counts"]["stratum_2_n4"] == {
        "n": 4,
        "forward_fidelity": {"major_violation": 2, "moderate_drift": 2, "minor_drift": 0, "conforming": 0},
        "reverse_drift": {"yes": 1, "no": 3},
        "replay_barrier": {"none": 0, "script_crash": 0, "retrain_or_data": 3, "cache_or_scorer": 1},
    }
    assert set(STRATUM_1_CASES).isdisjoint(STRATUM_2_CASES)
    assert len(STRATUM_1_CASES) + len(STRATUM_2_CASES) == 20
