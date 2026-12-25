"""Validate the rating sheets, compute Cohen's kappa, and lock adjudicated verdicts."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_CASES_N16 = [f"C-{i:02d}" for i in range(1, 17)]
EXPECTED_CASES_N15_EXISTING = [f"C-{i:02d}" for i in range(1, 17) if i != 10]
EXPECTED_CASES_S1B = ["C-10", "C-17", "C-18", "C-19", "C-20"]
STRATUM_1_CASES = [f"C-{i:02d}" for i in range(1, 13)] + ["C-17", "C-18", "C-19", "C-20"]
STRATUM_2_CASES = ["C-13", "C-14", "C-15", "C-16"]
EXPECTED_CASES = [f"C-{i:02d}" for i in range(1, 21)]

ENUMS = {
    "active_breach_confirmed": ["Yes", "No", "Disputed"],
    "forward_fidelity": ["Conforming", "Minor", "Moderate", "Major"],  # Ordinal: 0, 1, 2, 3
    "reverse_drift": ["No", "Yes"],
    "replay_barrier": ["None", "Cache/Scorer", "Script Crash", "Retrain/Data"],
}

INV_FWD_MAP = {
    "Major": "major_violation",
    "Moderate": "moderate_drift",
    "Minor": "minor_drift",
    "Conforming": "conforming",
}
INV_BARRIER_MAP = {
    "None": "none",
    "Cache/Scorer": "cache_or_scorer",
    "Script Crash": "script_crash",
    "Retrain/Data": "retrain_or_data",
}


def load_rating_sheet(path: Path, expected_cases: list[str] | None = None) -> dict[str, dict[str, str]]:
    """Load and strictly validate a rater CSV against expected case IDs."""
    target_cases = EXPECTED_CASES if expected_cases is None else expected_cases
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    got_cases = [r["case_id"].strip() for r in rows]
    assert got_cases == target_cases, f"{path}: expected cases {target_cases}, got {got_cases}"
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        cid = row["case_id"].strip()
        clean: dict[str, str] = {}
        for field, allowed in ENUMS.items():
            val = row[field].strip()
            assert val in allowed, f"{path} {cid} field {field}: invalid value {val!r}; allowed={allowed}"
            clean[field] = val
        clean["borderline_upgrade_rationale"] = row.get("borderline_upgrade_rationale", "").strip()
        clean["notes"] = row.get("notes", "").strip()
        out[cid] = clean
    return out


def cohen_kappa(
    labels_a: list[str],
    labels_b: list[str],
    categories: list[str],
    linear_weighted: bool = False,
) -> dict[str, Any]:
    """Compute raw agreement and unweighted or linear-weighted Cohen's kappa.

    When expected agreement p_e == 1.0 (prevalence-degenerate field), returns
    cohen_kappa=None and cohen_kappa_display="N/A (p_e = 1.0)" rather than a
    degenerate 1.000.
    """
    n = len(labels_a)
    assert n == len(labels_b) and n > 0
    idx = {cat: i for i, cat in enumerate(categories)}
    k = len(categories)
    conf = np.zeros((k, k), dtype=np.float64)
    for a, b in zip(labels_a, labels_b):
        conf[idx[a], idx[b]] += 1.0

    raw_agree = float(np.trace(conf) / n)
    weights = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            if linear_weighted:
                weights[i, j] = 1.0 - abs(i - j) / float(max(1, k - 1))
            else:
                weights[i, j] = 1.0 if i == j else 0.0

    p_o = float(np.sum(weights * conf) / n)
    row_m = conf.sum(axis=1) / n
    col_m = conf.sum(axis=0) / n
    expected = np.outer(row_m, col_m)
    p_e = float(np.sum(weights * expected))

    if abs(1.0 - p_e) < 1e-12:
        kappa_val: float | None = None
        kappa_display = "N/A (p_e = 1.0)"
        degenerate = True
    else:
        kappa_val = round(float((p_o - p_e) / (1.0 - p_e)), 6)
        kappa_display = f"{kappa_val:.6f}"
        degenerate = False

    return {
        "n": n,
        "raw_agreement": round(raw_agree, 6),
        "weighted_agreement" if linear_weighted else "observed_agreement": round(p_o, 6),
        "expected_agreement": round(p_e, 6),
        "cohen_kappa": kappa_val,
        "cohen_kappa_display": kappa_display,
        "prevalence_degenerate": degenerate,
        "weighting": "linear" if linear_weighted else "unweighted",
        "confusion_matrix": conf.astype(int).tolist(),
        "categories": categories,
    }


def bootstrap_kappa_ci(
    labels_a: list[str],
    labels_b: list[str],
    categories: list[str],
    linear_weighted: bool = False,
    n_boot: int = 10000,
    seed: int = 42,
) -> list[float] | None:
    """Compute percentile bootstrap 95% CI for Cohen's kappa (seed-locked)."""
    n = len(labels_a)
    rng = np.random.default_rng(seed)
    idx = {cat: i for i, cat in enumerate(categories)}
    a_arr = np.array([idx[x] for x in labels_a], dtype=np.int64)
    b_arr = np.array([idx[x] for x in labels_b], dtype=np.int64)
    k = len(categories)
    weights = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            weights[i, j] = (1.0 - abs(i - j) / float(max(1, k - 1))) if linear_weighted else (1.0 if i == j else 0.0)
    vals: list[float] = []
    for _ in range(n_boot):
        draw = rng.integers(0, n, size=n)
        conf = np.zeros((k, k), dtype=np.float64)
        np.add.at(conf, (a_arr[draw], b_arr[draw]), 1.0)
        p_o = float(np.sum(weights * conf) / n)
        p_e = float(np.sum(weights * np.outer(conf.sum(axis=1) / n, conf.sum(axis=0) / n)))
        if abs(1.0 - p_e) >= 1e-12:
            vals.append((p_o - p_e) / (1.0 - p_e))
    if not vals:
        return None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _compute_subset_metrics(
    sheets: dict[str, dict[str, dict[str, str]]],
    case_ids: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []

    for name_a, name_b in combinations(sheets.keys(), 2):
        sa, sb = sheets[name_a], sheets[name_b]
        field_metrics: dict[str, Any] = {}
        for field, cats in ENUMS.items():
            la = [sa[cid][field] for cid in case_ids]
            lb = [sb[cid][field] for cid in case_ids]
            lw = field == "forward_fidelity"
            res = cohen_kappa(la, lb, cats, linear_weighted=lw)
            res["bootstrap_ci_95"] = None if res["prevalence_degenerate"] else bootstrap_kappa_ci(la, lb, cats, linear_weighted=lw)
            field_metrics[field] = res

            for cid in case_ids:
                if sa[cid][field] != sb[cid][field]:
                    disagreements.append(
                        {
                            "pair": f"{name_a} vs {name_b}",
                            "case_id": cid,
                            "field": field,
                            "rater_a_value": sa[cid][field],
                            "rater_b_value": sb[cid][field],
                            "rater_a_rationale": sa[cid]["borderline_upgrade_rationale"] or sa[cid]["notes"],
                            "rater_b_rationale": sb[cid]["borderline_upgrade_rationale"] or sb[cid]["notes"],
                        }
                    )

        pairs.append(
            {
                "rater_a": name_a,
                "rater_b": name_b,
                "metrics": field_metrics,
            }
        )
    return pairs, disagreements


def compute_pairwise_report(
    sheets: dict[str, dict[str, dict[str, str]]],
    expected_cases: list[str] | None = None,
    reconciliation_path: Path | None = None,
) -> dict[str, Any]:
    """Compute full and stratified pairwise kappa statistics plus reconciliation summary."""
    cases = EXPECTED_CASES if expected_cases is None else expected_cases
    pairs, disagreements = _compute_subset_metrics(sheets, cases)

    report: dict[str, Any] = {
        "status": "completed_4tier_adjudication",
        "schema_version": "4-tier",
        "raters": list(sheets.keys()),
        "n_cases": len(cases),
        "pairwise_agreement": pairs,
        "pre_consensus_disagreements": disagreements,
    }

    if cases == EXPECTED_CASES:
        s1_pairs, s1_dis = _compute_subset_metrics(sheets, STRATUM_1_CASES)
        s2_pairs, s2_dis = _compute_subset_metrics(sheets, STRATUM_2_CASES)
        report["stratified_agreement"] = {
            "stratum_1_n16": {
                "n_cases": len(STRATUM_1_CASES),
                "case_ids": STRATUM_1_CASES,
                "pairwise_agreement": s1_pairs,
                "pre_consensus_disagreements": s1_dis,
            },
            "stratum_2_n4": {
                "n_cases": len(STRATUM_2_CASES),
                "case_ids": STRATUM_2_CASES,
                "pairwise_agreement": s2_pairs,
                "pre_consensus_disagreements": s2_dis,
            },
        }

    if reconciliation_path is not None and reconciliation_path.is_file():
        overrides = json.loads(reconciliation_path.read_text(encoding="utf-8"))
        disagreement_cids = {d["case_id"] for d in disagreements}
        disagreement_resolutions = sorted(cid for cid in overrides if cid in disagreement_cids)
        unanimous_overrides = sorted(cid for cid in overrides if cid not in disagreement_cids)
        report["reconciliation_summary"] = {
            "total_reconciled_cases": len(overrides),
            "reconciled_case_ids": sorted(overrides.keys()),
            "disagreement_resolutions": disagreement_resolutions,
            "unanimous_consensus_overrides": unanimous_overrides,
            "pre_consensus_disagreement_case_count": len(disagreement_cids),
            "pre_consensus_disagreement_field_count": len(disagreements),
        }

    return report


def _summarize_counts(repos: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(repos),
        "forward_fidelity": {
            k: sum(1 for r in repos if r["forward_fidelity"] == k)
            for k in ("major_violation", "moderate_drift", "minor_drift", "conforming")
        },
        "reverse_drift": {
            "yes": sum(1 for r in repos if r["reverse_drift"]),
            "no": sum(1 for r in repos if not r["reverse_drift"]),
        },
        "replay_barrier": {
            k: sum(1 for r in repos if r["replay_barrier"] == k)
            for k in ("none", "script_crash", "retrain_or_data", "cache_or_scorer")
        },
    }


def build_adjudicated_json(
    cohort_path: Path,
    primary: dict[str, dict[str, str]],
    raters: dict[str, dict[str, dict[str, str]]],
    reconciliation_path: Path | None = None,
) -> dict[str, Any]:
    """Compile data/adjudicated_n20.json from the cohort, the second rater's sheet, and the reconciliation notes."""
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    overrides = json.loads(reconciliation_path.read_text(encoding="utf-8")) if reconciliation_path else {}

    out_repos = []
    for rec in cohort["repositories"]:
        cid = rec["id"]
        entry = dict(rec)
        ov = overrides.get(cid, {})
        if "forward_fidelity" in ov:
            entry["forward_fidelity"] = INV_FWD_MAP.get(ov["forward_fidelity"], ov["forward_fidelity"])
        if "reverse_drift" in ov:
            entry["reverse_drift"] = bool(ov["reverse_drift"])
        if "replay_barrier" in ov:
            entry["replay_barrier"] = INV_BARRIER_MAP.get(ov["replay_barrier"], ov["replay_barrier"])
        entry["audit_status"] = "adjudicated_n20"
        entry["second_rater_ratings"] = {
            rname: {k: rsheet[cid][k] for k in ENUMS}
            for rname, rsheet in raters.items()
        }
        if cid in overrides:
            entry["reconciliation_note"] = overrides[cid].get("note", "")
        out_repos.append(entry)

    s1_repos = [r for r in out_repos if r["id"] in STRATUM_1_CASES]
    s2_repos = [r for r in out_repos if r["id"] in STRATUM_2_CASES]

    out = dict(cohort)
    out["status"] = "completed_4tier_adjudication_n20"
    out["repositories"] = out_repos
    out["adjudication_status"] = "completed_4tier_adjudication"
    out["summary_counts"] = {
        "full_n20": _summarize_counts(out_repos),
        "stratum_1_n16": _summarize_counts(s1_repos),
        "stratum_2_n4": _summarize_counts(s2_repos),
    }
    out["adjudication_note"] = (
        "Completed 4-tier blinded adjudication under CODEBOOK.md "
        "(Major / Moderate / Minor / Conforming) across all N=20 original-author repositories "
        "(Stratum 1 N=16 and Stratum 2 N=4 reported separately). Pre-consensus agreement is "
        "scored in adjudication/kappa_report.json (Primary Audit vs. Rater A), and consensus "
        "overrides/notes are recorded in adjudication/reconciliation.json."
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute inter-rater agreement (Cohen's kappa) for N=20 audit.")
    parser.add_argument("--primary", type=Path, required=True, help="Primary audit CSV baseline.")
    parser.add_argument("--rater", action="append", required=True, help="Rater spec as 'Label=path/to/csv'.")
    parser.add_argument("--out", type=Path, default=Path("adjudication/kappa_report.json"))
    parser.add_argument("--cohort", type=Path, default=Path("data/cohort_n20.json"))
    parser.add_argument("--reconciliation", type=Path, default=None)
    parser.add_argument("--write-adjudicated", type=Path, default=None)
    args = parser.parse_args()

    sheets: dict[str, dict[str, dict[str, str]]] = {"Primary Audit": load_rating_sheet(args.primary)}
    rater_sheets: dict[str, dict[str, dict[str, str]]] = {}
    for spec in args.rater:
        assert "=" in spec, f"Invalid --rater format {spec!r}; use 'Label=path.csv'"
        label, raw_path = spec.split("=", 1)
        loaded = load_rating_sheet(Path(raw_path))
        sheets[label.strip()] = loaded
        rater_sheets[label.strip()] = loaded

    report = compute_pairwise_report(sheets, reconciliation_path=args.reconciliation)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote kappa report: {args.out}")

    if args.write_adjudicated is not None:
        adj = build_adjudicated_json(args.cohort, sheets["Primary Audit"], rater_sheets, args.reconciliation)
        args.write_adjudicated.write_text(json.dumps(adj, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote adjudicated N=20 JSON: {args.write_adjudicated}")


if __name__ == "__main__":
    main()
