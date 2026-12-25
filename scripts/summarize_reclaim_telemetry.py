#!/usr/bin/env python3
"""Summarize and verify the standalone 61-run Stratum-1 RECLAIM telemetry ledger.

Uses Python 3.9+ stdlib only so it executes cleanly in any host environment.
Computes aggregate totals and per-run mean/median/IQR overall, by stratum group,
by reproduced status, by RECLAIM run verdict, and by Stage-1 forward-fidelity
verdict. Fails with a non-zero exit code if any ground-truth invariant drifts.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = ROOT / "data" / "reclaim_runs_s1.json"

VERDICT_ORDER = ("reproduced", "partial", "disqualified", "not_reproduced")
STAGE1_ORDER = ("major_violation", "moderate_drift", "minor_drift", "conforming", "pending")


def percentile(values: list[float], p: float) -> float:
    """Compute linear-interpolation percentile (p in [0, 100])."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(xs[lo])
    frac = pos - lo
    return float(xs[lo] * (1.0 - frac) + xs[hi] * frac)


def dist_stats(values: list[float]) -> dict[str, float]:
    """Return mean, median, Q1, Q3, IQR, min, and max for a numeric list."""
    if not values:
        return {
            "mean": 0.0,
            "median": 0.0,
            "q1": 0.0,
            "q3": 0.0,
            "iqr": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    q1 = percentile(values, 25.0)
    q3 = percentile(values, 75.0)
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "min": min(values),
        "max": max(values),
    }


def summarize_group(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate and per-run distribution stats for a subset of runs."""
    spent = [float(r["spent_h100"]) for r in runs]
    dur_h = [float(r["duration_s"]) / 3600.0 for r in runs]
    tok_total = [int(r["tokens"]["total"]) for r in runs]
    tok_m = [t / 1e6 for t in tok_total]
    repro_runs = [r for r in runs if r["reproduced"]]
    repro_spent = [float(r["spent_h100"]) for r in repro_runs]
    n_runs = len(runs)
    n_repro = len(repro_runs)
    return {
        "n_runs": n_runs,
        "n_reproduced": n_repro,
        "repro_rate": (n_repro / n_runs) if n_runs else 0.0,
        "spent_h100_total": sum(spent),
        "repro_spent_h100_total": sum(repro_spent),
        "wall_clock_h_total": sum(dur_h),
        "tokens_total": sum(tok_total),
        "tokens_m_total": sum(tok_m),
        "spent_h100_per_run": dist_stats(spent),
        "repro_spent_h100_per_run": dist_stats(repro_spent),
        "wall_clock_h_per_run": dist_stats(dur_h),
        "tokens_m_per_run": dist_stats(tok_m),
    }


def load_stage1_verdicts(papers: list[dict[str, Any]]) -> dict[str, str]:
    """Join Stage-1 forward-fidelity verdicts from adjudicated_n20/n16 if present."""
    verdicts = {
        p["case_id"]: str(p.get("stage1_forward_fidelity") or "pending")
        for p in papers
    }
    pending_ids = {p["case_id"] for p in papers if p.get("stratum_group") == "stratum_1b"}
    adj_n20 = ROOT / "data" / "adjudicated_n20.json"
    adj_n16 = ROOT / "data" / "adjudicated_n16.json"
    if adj_n20.is_file():
        adj = json.loads(adj_n20.read_text(encoding="utf-8"))
        for repo in adj.get("repositories", []):
            cid = repo.get("id")
            fwd = repo.get("forward_fidelity")
            if cid in verdicts and fwd:
                verdicts[cid] = str(fwd)
    elif adj_n16.is_file():
        adj = json.loads(adj_n16.read_text(encoding="utf-8"))
        for repo in adj.get("repositories", []):
            cid = repo.get("id")
            fwd = repo.get("forward_fidelity")
            # Do not inherit retired third-party C-10 verdict onto reassigned S1-051
            if cid in verdicts and cid not in pending_ids and fwd:
                verdicts[cid] = str(fwd)
    return verdicts


def run_assertions(
    papers: list[dict[str, Any]],
    runs: list[dict[str, Any]],
    overall: dict[str, Any],
    s1a: dict[str, Any],
    s1b: dict[str, Any],
    sum_case_2dp: float,
) -> None:
    """Assert exact ground-truth totals against the verified 61-run RECLAIM ledger."""
    assert len(papers) == 16, f"Expected 16 papers, got {len(papers)}"
    assert len(runs) == 61, f"Expected 61 runs, got {len(runs)}"
    assert s1a["n_runs"] == 41, f"Expected 41 S1a runs, got {s1a['n_runs']}"
    assert s1b["n_runs"] == 20, f"Expected 20 S1b runs, got {s1b['n_runs']}"

    for r in runs:
        expected_bool = r["verdict"] == "reproduced"
        assert bool(r["reproduced"]) == expected_bool, (
            f"Run {r['run_id']} verdict/reproduced mismatch: {r['verdict']} vs {r['reproduced']}"
        )

    assert overall["n_reproduced"] == 37, f"Expected 37 reproduced runs, got {overall['n_reproduced']}"
    assert s1a["n_reproduced"] == 23, f"Expected 23 S1a reproduced runs, got {s1a['n_reproduced']}"
    assert s1b["n_reproduced"] == 14, f"Expected 14 S1b reproduced runs, got {s1b['n_reproduced']}"

    assert abs(overall["spent_h100_total"] - 280.7116) < 1e-4, (
        f"spent_h100_total drift: {overall['spent_h100_total']:.6f}"
    )
    assert round(sum_case_2dp, 2) == 280.70, (
        f"sum of per-case 2-dp rounded spent_h100 drift: {sum_case_2dp:.2f}"
    )
    assert abs(s1a["spent_h100_total"] - 247.4533) < 1e-4, (
        f"S1a spent_h100_total drift: {s1a['spent_h100_total']:.6f}"
    )
    assert abs(s1b["spent_h100_total"] - 33.2583) < 1e-4, (
        f"S1b spent_h100_total drift: {s1b['spent_h100_total']:.6f}"
    )
    assert abs(overall["repro_spent_h100_total"] - 165.6742) < 1e-4, (
        f"repro_spent_h100_total drift: {overall['repro_spent_h100_total']:.6f}"
    )
    assert round(overall["repro_spent_h100_total"], 2) == 165.67
    assert abs(overall["wall_clock_h_total"] - 300.3825) < 1e-4, (
        f"wall_clock_h_total drift: {overall['wall_clock_h_total']:.6f}"
    )
    assert round(overall["wall_clock_h_total"], 2) == 300.38
    assert abs(overall["tokens_m_total"] - 368.437131) < 1e-4, (
        f"tokens_m_total drift: {overall['tokens_m_total']:.6f}"
    )
    assert round(overall["tokens_m_total"], 2) == 368.44

    pred_c01_c08 = sum(float(p["predicted_h100"]) for p in papers if p["case_id"] <= "C-08")
    assert abs(pred_c01_c08 - 56.38) < 1e-4, f"C-01..C-08 predicted_h100 sum drift: {pred_c01_c08:.4f}"


def fmt_row(label: str, s: dict[str, Any]) -> str:
    sp = s["spent_h100_per_run"]
    dur = s["wall_clock_h_per_run"]
    tok = s["tokens_m_per_run"]
    return (
        f"{label:<22} | {s['n_runs']:>4} ({s['n_reproduced']:>2}) | "
        f"{s['spent_h100_total']:>8.2f} ({s['repro_spent_h100_total']:>6.2f}) | "
        f"{sp['mean']:>5.2f} / {sp['median']:>5.2f} [{sp['q1']:>5.2f}, {sp['q3']:>5.2f}] | "
        f"{s['wall_clock_h_total']:>6.2f} ({dur['median']:>4.2f}) | "
        f"{s['tokens_m_total']:>6.2f} ({tok['median']:>4.2f})"
    )


def build_summary(ledger_path: Path) -> dict[str, Any]:
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    papers = ledger["papers"]
    runs = ledger["runs"]
    stage1_verdicts = load_stage1_verdicts(papers)

    overall = summarize_group(runs)
    s1a = summarize_group([r for r in runs if r["stratum_group"] == "stratum_1a"])
    s1b = summarize_group([r for r in runs if r["stratum_group"] == "stratum_1b"])

    by_case_runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        by_case_runs[r["case_id"]].append(r)

    per_case: list[dict[str, Any]] = []
    sum_case_2dp = 0.0
    for p in papers:
        cid = p["case_id"]
        rs = by_case_runs[cid]
        cs = summarize_group(rs)
        sum_case_2dp += round(cs["spent_h100_total"], 2)
        per_case.append({
            "case_id": cid,
            "stratum_group": p["stratum_group"],
            "arxiv_id": p["arxiv_id"],
            "tier": p["tier"],
            "predicted_h100": float(p["predicted_h100"]),
            "stage1_forward_fidelity": stage1_verdicts[cid],
            **cs,
        })

    run_assertions(papers, runs, overall, s1a, s1b, sum_case_2dp)

    by_reproduced = {
        "reproduced_true": summarize_group([r for r in runs if r["reproduced"]]),
        "reproduced_false": summarize_group([r for r in runs if not r["reproduced"]]),
    }

    by_verdict: dict[str, dict[str, Any]] = {}
    for v in VERDICT_ORDER:
        subset = [r for r in runs if r["verdict"] == v]
        if subset:
            by_verdict[v] = summarize_group(subset)

    by_stage1: dict[str, dict[str, Any]] = {}
    for sv in STAGE1_ORDER:
        subset = [r for r in runs if stage1_verdicts[r["case_id"]] == sv]
        if subset:
            by_stage1[sv] = summarize_group(subset)

    return {
        "source": ledger["source"],
        "overall": overall,
        "rounding_reconciliation": {
            "raw_spent_h100_total": round(overall["spent_h100_total"], 4),
            "rounded_raw_spent_h100_total": round(overall["spent_h100_total"], 2),
            "sum_of_per_case_2dp_rounded": round(sum_case_2dp, 2),
            "s1a_raw_spent_h100_total": round(s1a["spent_h100_total"], 4),
            "s1a_sum_of_case_2dp_rounded": round(
                sum(round(c["spent_h100_total"], 2) for c in per_case if c["stratum_group"] == "stratum_1a"),
                2,
            ),
            "s1b_raw_spent_h100_total": round(s1b["spent_h100_total"], 4),
            "s1b_sum_of_case_2dp_rounded": round(
                sum(round(c["spent_h100_total"], 2) for c in per_case if c["stratum_group"] == "stratum_1b"),
                2,
            ),
            "c01_c08_predicted_h100_sum": round(
                sum(float(p["predicted_h100"]) for p in papers if p["case_id"] <= "C-08"),
                4,
            ),
        },
        "by_stratum_group": {
            "stratum_1a": s1a,
            "stratum_1b": s1b,
        },
        "by_reproduced": by_reproduced,
        "by_reclaim_verdict": by_verdict,
        "by_stage1_verdict": by_stage1,
        "per_case": per_case,
    }


def print_report(summary: dict[str, Any]) -> None:
    hdr = (
        f"{'Group':<22} | {'Runs (R)':>9} | {'Spent (Repro)':>17} | "
        f"{'Mean / Med [Q1, Q3] H100':>28} | {'Wall h (Med)':>13} | {'Tok M (Med)':>13}"
    )
    sep = "-" * len(hdr)

    print("RECLAIM Stratum-1 Telemetry Summary (arXiv:2609.28850, N=16 repos, 61 runs)")
    print(sep)
    print(hdr)
    print(sep)
    print(fmt_row("Stratum 1 (All)", summary["overall"]))
    print(fmt_row("Stratum 1a (11 repos)", summary["by_stratum_group"]["stratum_1a"]))
    print(fmt_row("Stratum 1b (5 repos)", summary["by_stratum_group"]["stratum_1b"]))
    print(sep)
    print("Stratified by Reproduced Status:")
    print(fmt_row("reproduced=True", summary["by_reproduced"]["reproduced_true"]))
    print(fmt_row("reproduced=False", summary["by_reproduced"]["reproduced_false"]))
    print(sep)
    print("Stratified by RECLAIM Run Verdict:")
    for k, v in summary["by_reclaim_verdict"].items():
        print(fmt_row(k, v))
    print(sep)
    print("Stratified by Stage-1 Forward-Fidelity Verdict:")
    for k, v in summary["by_stage1_verdict"].items():
        print(fmt_row(k, v))
    print(sep)

    rr = summary["rounding_reconciliation"]
    print(
        "Rounding & Prediction Check: "
        f"raw spent_h100={rr['raw_spent_h100_total']:.4f} (rounds to {rr['rounded_raw_spent_h100_total']:.2f}; "
        f"sum of 16 case 2-dp totals={rr['sum_of_per_case_2dp_rounded']:.2f}) | "
        f"C01-C08 predicted_h100 sum={rr['c01_c08_predicted_h100_sum']:.2f}"
    )
    print("\nPer-Case Breakdown:")
    chdr = (
        f"{'Case':<5} | {'ArXiv':<10} | {'Tier':<7} | {'Pred':>5} | {'R/N':>4} | "
        f"{'Spent':>6} | {'Repro$':>6} | {'Wall h':>6} | {'Tok M':>6} | {'Stage-1 Verdict'}"
    )
    print("-" * len(chdr))
    print(chdr)
    print("-" * len(chdr))
    for c in summary["per_case"]:
        print(
            f"{c['case_id']:<5} | {c['arxiv_id']:<10} | {c['tier']:<7} | {c['predicted_h100']:>5.2f} | "
            f"{c['n_reproduced']:>1}/{c['n_runs']:<2} | {c['spent_h100_total']:>6.2f} | "
            f"{c['repro_spent_h100_total']:>6.2f} | {c['wall_clock_h_total']:>6.2f} | "
            f"{c['tokens_m_total']:>6.2f} | {c['stage1_forward_fidelity']}"
        )
    print("\nALL RECLAIM TELEMETRY ASSERTIONS PASSED.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--json", action="store_true", help="Print structured JSON summary.")
    args = parser.parse_args()

    summary = build_summary(args.ledger)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print_report(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
