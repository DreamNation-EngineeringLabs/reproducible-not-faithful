#!/usr/bin/env python3
"""Rebuild the paper's 5 figures + captions.json from the committed N=20 data files.

    python3 scripts/build_figures.py                              # vector PDFs
    python3 scripts/build_figures.py --format png --out-dir figures

Needs matplotlib, which the test container does not install.

Sources:
  - data/adjudicated_n20.json
  - data/reclaim_runs_s1.json
  - data/reclaim_run_audit_61.json  (run-level on-target / off-target flags)
  - data/docker_runtime_n20.json
  - counterfactuals/summary.json
  - counterfactuals/C-10/results.json
  - counterfactuals/C-08/results.json
  - counterfactuals/C-13/results.json
  - witnesses/C-*/evidence.md  (Mode [A-D] tokens on the 'Structural Modes' line)

Outputs (in submission/figures/ when this tree holds the manuscript, otherwise in figures/):
  1. protocol_overview
  2. reclaim_compute_by_grade
  3. modes_and_barriers
  4. counterfactuals
  5. c13_null_sweep
  6. captions.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath
import numpy as np

# ---------------------------------------------------------------------------
# Paths & global publication style
# ---------------------------------------------------------------------------

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "submission" / "figures" if (ROOT / "submission").is_dir() else ROOT / "figures"
FIG_FORMAT = "pdf"  # main() replaces OUT_DIR, FIG_FORMAT and FIG_DPI from the command line
FIG_DPI = 200  # raster formats only
FIGURE_STEMS = [
    "protocol_overview",
    "reclaim_compute_by_grade",
    "modes_and_barriers",
    "counterfactuals",
    "c13_null_sweep",
]

# Colorblind-safe Okabe-Ito-inspired semantic palette
C_MAJOR = "#C62828"
C_MOD = "#E65100"
C_MINOR = "#C99700"
C_CONF = "#1B7A43"
C_BLUE = "#1F5A99"
C_BLUE_LIGHT = "#EDF4FC"
C_BLUE_MID = "#4A86C8"
C_SLATE = "#546E7A"
C_SLATE_DARK = "#37474F"
C_SLATE_LIGHT = "#ECEFF1"
C_PURPLE = "#6A1B9A"
C_BG_GRAY = "#F7F8FA"
C_BORDER = "#CFD8DC"
C_TEXT = "#1F2933"
C_MUTED = "#52606D"

# Exact Student t critical values for 95% two-sided CI
T_CRIT_95 = {
    2: 12.7062,
    3: 4.3027,
    4: 3.1824,
    5: 2.7764,
    6: 2.5706,
    7: 2.4469,
    8: 2.3646,
    9: 2.3060,
    10: 2.2622,
}

FWD_ORDER = ["major_violation", "moderate_drift", "minor_drift", "conforming"]
FWD_LABEL = {
    "major_violation": "Major",
    "moderate_drift": "Moderate",
    "minor_drift": "Minor",
    "conforming": "Conforming",
}
FWD_COLOR = {
    "major_violation": C_MAJOR,
    "moderate_drift": C_MOD,
    "minor_drift": C_MINOR,
    "conforming": C_CONF,
}

BAR_ORDER = ["retrain_or_data", "cache_or_scorer", "script_crash", "none"]
BAR_LABEL = {
    "retrain_or_data": "Retrain / Data",
    "cache_or_scorer": "Cache / Scorer",
    "script_crash": "Script Crash",
    "none": "None (Executable)",
}


def setup_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.8,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.9,
            "axes.edgecolor": "#B0BEC5",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#E0E6EA",
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )


def save_figure(fig, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.{FIG_FORMAT}", format=FIG_FORMAT, dpi=FIG_DPI)


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def load_run_tiers() -> Dict[str, float]:
    """Run-level attribution totals for the 61 Stratum-1 RECLAIM runs.

    The per-run flags come from data/reclaim_run_audit_61.json and the H100-hours from the ledger in
    data/reclaim_runs_s1.json. "lo" excludes the two C-07 checkpoint-evaluation runs; "hi" includes them.
    """
    runs = load_json("data/reclaim_run_audit_61.json")["runs"]
    ledger = {r["run_id"]: r for r in load_json("data/reclaim_runs_s1.json")["runs"]}
    assert len(runs) == 61 and len(ledger) == 61

    def hours(sel: List[dict]) -> float:
        return sum(ledger[r["run_id"]]["spent_h100"] for r in sel)

    total = hours(runs)
    major_lo = [r for r in runs if r["on_target_major_train_loop"]]
    major_hi = [r for r in runs if r["on_target_major_incl_dopri5_ckpt"]]
    modmaj_hi = [r for r in runs if r["on_target_modmaj_incl_c07ckpt"]]
    modmaj_lo = [r for r in runs if r["on_target_modmaj_excl_c07ckpt"]]
    mod_hi = [r for r in modmaj_hi if r not in major_hi]
    mod_lo = list(mod_hi)
    passed = [r for r in runs if r["repo_fidelity"] in ("minor_drift", "conforming")]
    off = [r for r in runs if r not in modmaj_hi and r not in passed]
    assert len(modmaj_hi) + len(off) + len(passed) == len(runs)

    tiers: Dict[str, float] = {"total_h": total}
    for key, sel in (
        ("major_lo", major_lo),
        ("major_hi", major_hi),
        ("mod_lo", mod_lo),
        ("mod_hi", mod_hi),
        ("modmaj_lo", modmaj_lo),
        ("modmaj_hi", modmaj_hi),
        ("off", off),
        ("pass", passed),
    ):
        tiers[f"{key}_n"] = len(sel)
        tiers[f"{key}_h"] = hours(sel)
        tiers[f"{key}_pct"] = 100.0 * hours(sel) / total
    return tiers


def parse_structural_modes() -> Dict[str, List[str]]:
    """Parse Mode [A-D] tags verbatim from each witnesses/C-*/evidence.md."""
    modes: Dict[str, List[str]] = {}
    for p in sorted((ROOT / "witnesses").glob("C-*/evidence.md")):
        txt = p.read_text(encoding="utf-8")
        m = re.search(r"Structural Modes.*", txt)
        if not m:
            raise ValueError(f"Missing 'Structural Modes' line in {p}")
        found = sorted(set(re.findall(r"Mode\s+([A-D])\b", m.group(0))))
        modes[p.parent.name] = found
    return modes


def mean_and_ci95(values: Sequence[float]) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mu = float(np.mean(arr))
    if n < 2:
        return mu, mu, mu
    sd = float(np.std(arr, ddof=1))
    t = T_CRIT_95.get(n, 1.96)
    half = t * sd / math.sqrt(n)
    return mu, mu - half, mu + half


def bezier_ribbon(
    ax: plt.Axes,
    x0: float,
    y0_bot: float,
    y0_top: float,
    x1: float,
    y1_bot: float,
    y1_top: float,
    color: str,
    alpha: float = 0.45,
    zorder: int = 2,
) -> None:
    dx = (x1 - x0) * 0.48
    verts = [
        (x0, y0_bot),
        (x0 + dx, y0_bot),
        (x1 - dx, y1_bot),
        (x1, y1_bot),
        (x1, y1_top),
        (x1 - dx, y1_top),
        (x0 + dx, y0_top),
        (x0, y0_top),
        (x0, y0_bot),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    patch = PathPatch(
        MplPath(verts, codes),
        facecolor=color,
        edgecolor="white",
        linewidth=0.35,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str = "white",
    edgecolor: str = C_BORDER,
    lw: float = 1.0,
    radius: float = 0.018,
    linestyle: str = "-",
    zorder: int = 3,
) -> FancyBboxPatch:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(box)
    return box


def draw_arrow(
    ax: plt.Axes,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: str = C_SLATE_DARK,
    lw: float = 1.4,
    rad: float = 0.0,
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(arr)


# ---------------------------------------------------------------------------
# Figure 1: Two-Stage Shift-Left Verification Protocol Overview
# ---------------------------------------------------------------------------


def build_fig1(adj: dict, docker: dict, tiers: Dict[str, float]) -> str:
    s1 = [r for r in adj["repositories"] if r["reclaim_pool_member"]]
    total_h = sum(r["reclaim_spent_h100_hours"] for r in s1)
    by_fwd_n = defaultdict(int)
    by_fwd_h = defaultdict(float)
    for r in s1:
        f = r["forward_fidelity"]
        by_fwd_n[f] += 1
        by_fwd_h[f] += r["reclaim_spent_h100_hours"]

    n_major, h_major = by_fwd_n["major_violation"], by_fwd_h["major_violation"]
    n_mod, h_mod = by_fwd_n["moderate_drift"], by_fwd_h["moderate_drift"]
    n_pass = by_fwd_n["minor_drift"] + by_fwd_n["conforming"]
    h_pass = by_fwd_h["minor_drift"] + by_fwd_h["conforming"]
    # Run-level on-target ranges (data/reclaim_run_audit_61.json)
    major_rng = f"{tiers['major_lo_h']:.2f}–{tiers['major_hi_h']:.2f} h ({tiers['major_lo_pct']:.1f}%–{tiers['major_hi_pct']:.1f}%)"
    modmaj_pct_rng = f"{tiers['modmaj_lo_pct']:.1f}%–{tiers['modmaj_hi_pct']:.1f}%"

    witness_sec = docker["witness_total_call_seconds"]
    suite_sec = docker["subprocess_wall_clock_seconds"]

    fig, ax = plt.subplots(figsize=(11.4, 4.15))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Title strip
    ax.text(
        0.5,
        0.955,
        "Two-Stage Shift-Left Verification: CPU Checks Before GPU Replay",
        ha="center",
        va="center",
        fontsize=11.4,
        fontweight="bold",
        color=C_TEXT,
    )

    # Column 1: Pinned Inputs
    draw_box(ax, 0.012, 0.25, 0.142, 0.56, facecolor=C_BG_GRAY, edgecolor=C_SLATE, lw=1.15, radius=0.016)
    ax.text(0.083, 0.765, "Pinned Inputs", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_SLATE_DARK)
    draw_box(ax, 0.025, 0.525, 0.116, 0.185, facecolor="white", edgecolor="#90A4AE", lw=0.9, radius=0.012)
    ax.text(0.083, 0.642, "Paper PDF", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_TEXT)
    ax.text(0.083, 0.580, "Verbatim quotes,\neqs., PDF SHA-256", ha="center", va="center", fontsize=6.8, color=C_MUTED, linespacing=1.28)
    draw_box(ax, 0.025, 0.29, 0.116, 0.185, facecolor="white", edgecolor="#90A4AE", lw=0.9, radius=0.012)
    ax.text(0.083, 0.407, "Author Repo", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_TEXT)
    ax.text(0.083, 0.345, "Official source,\npinned commit SHA", ha="center", va="center", fontsize=6.8, color=C_MUTED, linespacing=1.28)

    # Column 2: Stage 1 Container
    draw_box(ax, 0.185, 0.15, 0.435, 0.72, facecolor=C_BLUE_LIGHT, edgecolor=C_BLUE, lw=1.8, radius=0.020)
    # Header pill inside Stage 1
    draw_box(ax, 0.200, 0.785, 0.405, 0.064, facecolor=C_BLUE, edgecolor=C_BLUE, lw=0.8, radius=0.012, zorder=4)
    ax.text(
        0.4025,
        0.817,
        "STAGE 1  •  Zero-GPU CPU Specification Gate  ($0 GPU)",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="white",
        zorder=5,
    )

    # 2x2 sub-steps inside Stage 1
    steps = [
        (
            0.202,
            0.545,
            "1. Active-Path Trace",
            "Follow main launcher & CLI\nflags to executed code;\nrecord exact file:line ranges.",
        ),
        (
            0.415,
            0.545,
            "2. Innocent Explanations",
            "Equivalence/ranking constants,\nexplicit disclosure, helper-only\nmisuse, & <1% det. offsets.",
        ),
        (
            0.202,
            0.315,
            "3. Bidirectional Witnesses",
            "Executable offline CPU tests:\nForward (code misses spec)\n& Reverse (paper drifts).",
        ),
        (
            0.415,
            0.315,
            "4. Barrier Classification",
            "Strict precedence (1-GPU/2-h):\nScript Crash > Retrain/Data >\nCache/Scorer > None.",
        ),
    ]
    for sx, sy, stitle, sbody in steps:
        draw_box(ax, sx, sy, 0.188, 0.20, facecolor="white", edgecolor="#90B4DC", lw=1.0, radius=0.013, zorder=4)
        ax.text(sx + 0.094, sy + 0.160, stitle, ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_BLUE, zorder=5)
        ax.text(sx + 0.094, sy + 0.078, sbody, ha="center", va="center", fontsize=6.6, color=C_TEXT, linespacing=1.32, zorder=5)

    # Internal flow arrows between steps (clean horizontal only)
    draw_arrow(ax, (0.391, 0.645), (0.414, 0.645), color=C_BLUE, lw=1.25, zorder=6)
    draw_arrow(ax, (0.391, 0.415), (0.414, 0.415), color=C_BLUE, lw=1.25, zorder=6)

    # Cost banner at bottom of Stage 1
    draw_box(ax, 0.200, 0.182, 0.405, 0.098, facecolor="white", edgecolor=C_BLUE_MID, lw=0.95, radius=0.012, linestyle="--", zorder=4)
    ax.text(
        0.4025,
        0.244,
        f"Offline Docker (N=20):  {witness_sec:.2f} s witness calls  •  {suite_sec:.2f} s full suite ($0 GPU)",
        ha="center",
        va="center",
        fontsize=6.05,
        fontweight="bold",
        color=C_BLUE,
        zorder=5,
    )
    ax.text(
        0.4025,
        0.207,
        "Offline rerun of finished witnesses (authoring time unlogged)",
        ha="center",
        va="center",
        fontsize=6.2,
        color=C_MUTED,
        zorder=5,
    )

    # Column 3: Decision Gate pill
    draw_box(ax, 0.642, 0.435, 0.072, 0.19, facecolor="#FFF8E1", edgecolor="#B28704", lw=1.3, radius=0.014, zorder=4)
    ax.text(0.678, 0.53, "Forward\nGrade", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#7A5B00", linespacing=1.25, zorder=5)

    # Column 4: 3 Outcome cards
    outcomes = [
        (
            0.742,
            0.665,
            0.254,
            0.218,
            "#FDECEC",
            C_MAJOR,
            "Halt & Patch  (Major Discrep.)",
            f"On-target: {major_rng}\nRepo ({n_major}/16 incl. C-08): {h_major:.2f} h ({100*h_major/total_h:.1f}%)",
            "Could have flagged on-target\ndiscrepancies before committing replay GPUs.",
        ),
        (
            0.742,
            0.418,
            0.254,
            0.218,
            "#FFF1E6",
            C_MOD,
            "Annotate / Optional Patch (Mod.)",
            f"On-target runs: {tiers['mod_hi_h']:.2f} h ({tiers['mod_hi_pct']:.1f}%)\nRepo ({n_mod}/16): {h_mod:.2f} h ({100*h_mod/total_h:.1f}%)",
            f"On-target Mod+Maj: {modmaj_pct_rng}.\nProceed with caveats or config alignment.",
        ),
        (
            0.742,
            0.171,
            0.254,
            0.218,
            "#EAF6EE",
            C_CONF,
            "STAGE 2: GPU Replay  (Pass)",
            f"{n_pass}/16 repo pass: {h_pass:.2f} h ({100*h_pass/total_h:.1f}%)\n+{tiers['off_n']} off-target runs: {tiers['off_h']:.2f} h ({tiers['off_pct']:.1f}%)",
            "Target-scoped gate passes when\nexecuted target path conforms.",
        ),
    ]
    for ox, oy, ow, oh, bg, col, otitle, ostat, onote in outcomes:
        draw_box(ax, ox, oy, ow, oh, facecolor=bg, edgecolor=col, lw=1.45, radius=0.015, zorder=4)
        ax.text(ox + 0.011, oy + 0.182, otitle, ha="left", va="center", fontsize=7.15, fontweight="bold", color=col, zorder=5)
        ax.text(ox + 0.011, oy + 0.112, ostat, ha="left", va="center", fontsize=5.75, fontweight="bold", color=C_TEXT, linespacing=1.34, zorder=5)
        ax.text(ox + 0.011, oy + 0.040, onote, ha="left", va="center", fontsize=5.75, color=C_MUTED, linespacing=1.26, zorder=5)

    # Connecting arrows across columns
    draw_arrow(ax, (0.155, 0.53), (0.183, 0.53), color=C_SLATE_DARK, lw=1.6)
    draw_arrow(ax, (0.621, 0.53), (0.640, 0.53), color=C_BLUE, lw=1.6)
    draw_arrow(ax, (0.715, 0.565), (0.740, 0.774), color=C_MAJOR, lw=1.55, rad=-0.08)
    draw_arrow(ax, (0.715, 0.530), (0.740, 0.527), color=C_MOD, lw=1.55, rad=0.0)
    draw_arrow(ax, (0.715, 0.495), (0.740, 0.280), color=C_CONF, lw=1.55, rad=0.08)

    # Leave clean bottom whitespace without redundant embedded caption
    ax.set_xlim(0.0, 1.008)
    ax.set_ylim(0.11, 1.0)
    save_figure(fig, "protocol_overview")
    plt.close(fig)
    return (
        "Two-stage shift-left verification protocol overview. Stage 1 executes active-path tracing, "
        "four innocent-explanation exclusions (equivalence/ranking constants, explicit disclosure, helper-only misuse, <1% deterministic offsets), "
        "bidirectional CPU witnesses (forward fidelity and reverse drift), and strict-precedence 1-GPU/2-h replay-barrier classification "
        "(Script Crash > Retrain/Data > Cache/Scorer > None) at $0 GPU cost before committing Stage 2 replay compute. "
        f"Retrospectively across Stratum 1 (61 runs, {total_h:.2f} H100-h), "
        f"target-path Major runs accounted for {tiers['major_lo_h']:.2f} H100-h ({tiers['major_lo_pct']:.1f}%, training/active-loop only) to {tiers['major_hi_h']:.2f} H100-h ({tiers['major_hi_pct']:.1f}%, incl. two C-07 ckpt-eval runs executing the discrepant DOPRI5 sampler) "
        f"that a pre-replay gate could have flagged before replay; substantive target-path divergence spans {modmaj_pct_rng}. "
        f"At the repository level (which also counts the {tiers['off_n']} off-target runs), Major covers {n_major}/16 repos ({h_major:.2f} h, {100*h_major/total_h:.1f}%) and Mod+Maj covers {n_major+n_mod}/16 ({h_major+h_mod:.2f} h, {100*(h_major+h_mod)/total_h:.1f}%). "
        f"Rerunning all 20 already-authored locked witnesses offline takes {witness_sec:.2f} s ({suite_sec:.2f} s full suite; one-time authoring effort unlogged)."
    )


# ---------------------------------------------------------------------------
# Figure 2: Exhaustive Stratum-1 RECLAIM 280.71 H100-h Sankey + Stratum-2 Panel
# ---------------------------------------------------------------------------


def build_fig2(adj: dict, rec: dict, tiers: Dict[str, float]) -> str:
    s1 = [r for r in adj["repositories"] if r["reclaim_pool_member"]]
    s2 = [r for r in adj["repositories"] if not r["reclaim_pool_member"]]

    total_runs = len(rec["runs"])
    total_h_raw = sum(r["reclaim_spent_h100_hours"] for r in s1)
    assert abs(total_h_raw - 280.7116) < 0.01, f"Unexpected Stratum-1 total H100-h: {total_h_raw}"

    # Aggregate repository-level flows by (fwd, barrier). Run-level on-target ranges come from `tiers`.
    fwd_n = defaultdict(int)
    fwd_h = defaultdict(float)
    bar_n = defaultdict(int)
    bar_h = defaultdict(float)
    fb_n = defaultdict(int)
    fb_h = defaultdict(float)
    for r in s1:
        f = r["forward_fidelity"]
        b = r["replay_barrier"]
        h = r["reclaim_spent_h100_hours"]
        fwd_n[f] += 1
        fwd_h[f] += h
        bar_n[b] += 1
        bar_h[b] += h
        fb_n[(f, b)] += 1
        fb_h[(f, b)] += h
    major_h_rng = f"{tiers['major_lo_h']:.2f}–{tiers['major_hi_h']:.2f} h"
    major_pct_rng = f"{tiers['major_lo_pct']:.1f}%–{tiers['major_hi_pct']:.1f}%"
    mod_h_rng = (
        f"{tiers['mod_lo_h']:.2f} h"
        if abs(tiers["mod_lo_h"] - tiers["mod_hi_h"]) < 1e-6
        else f"{tiers['mod_lo_h']:.2f}–{tiers['mod_hi_h']:.2f} h"
    )
    modmaj_h_rng = f"{tiers['modmaj_lo_h']:.2f}–{tiers['modmaj_hi_h']:.2f} h"
    modmaj_pct_rng = f"{tiers['modmaj_lo_pct']:.1f}%–{tiers['modmaj_hi_pct']:.1f}%"

    # Display height floor so Minor (0.37 h) & Conforming (0.68 h) are readable
    FLOOR_H = 6.5

    def disp_h(val: float) -> float:
        return max(val, FLOOR_H) if val > 0 else 0.0

    # Build display heights per (fwd, bar) pair with proportional scaling inside each fwd bucket
    fb_disp: Dict[Tuple[str, str], float] = {}
    fwd_disp: Dict[str, float] = {}
    for f in FWD_ORDER:
        active_bs = [b for b in BAR_ORDER if fb_h[(f, b)] > 0]
        raw_sum = sum(fb_h[(f, b)] for b in active_bs)
        d_total = disp_h(raw_sum)
        fwd_disp[f] = d_total
        for b in active_bs:
            fb_disp[(f, b)] = d_total * (fb_h[(f, b)] / raw_sum)

    # Action buckets (Col 3)
    action_map = {
        "major_violation": "halt",
        "moderate_drift": "patch",
        "minor_drift": "proceed",
        "conforming": "proceed",
    }
    act_order = ["halt", "patch", "proceed"]
    act_label = {"halt": "Halt & Patch", "patch": "Annotate / Optional Patch", "proceed": "Proceed to Replay"}
    act_color = {"halt": C_MAJOR, "patch": C_MOD, "proceed": C_CONF}
    act_n = defaultdict(int)
    act_h = defaultdict(float)
    act_disp = defaultdict(float)
    for f in FWD_ORDER:
        a = action_map[f]
        act_n[a] += fwd_n[f]
        act_h[a] += fwd_h[f]
        act_disp[a] += fwd_disp[f]

    # Barrier display heights from stacked pairs
    bar_order_used = ["retrain_or_data", "script_crash", "none"]
    bar_disp = {b: sum(fb_disp.get((f, b), 0.0) for f in FWD_ORDER) for b in bar_order_used}

    # Layout helper: stack nodes top-to-bottom within [y_bot, y_top]
    GAP = 14.0
    MAX_STACK = max(
        sum(fwd_disp.values()) + GAP * (len(FWD_ORDER) - 1),
        sum(bar_disp.values()) + GAP * (len(bar_order_used) - 1),
        sum(act_disp.values()) + GAP * (len(act_order) - 1),
    )
    Y_TOP = MAX_STACK

    def stack_nodes(keys: List[str], heights: Dict[str, float], gap: float = GAP) -> Dict[str, Tuple[float, float]]:
        total = sum(heights[k] for k in keys) + gap * max(0, len(keys) - 1)
        cursor = (Y_TOP + total) / 2.0
        pos: Dict[str, Tuple[float, float]] = {}
        for k in keys:
            h = heights[k]
            pos[k] = (cursor - h, cursor)
            cursor -= h + gap
        return pos

    # Pool node has exact sum of fwd_disp so Col0->Col1 ribbons match seamlessly
    pool_total_disp = sum(fwd_disp.values())
    p_bot = (Y_TOP - pool_total_disp) / 2.0
    pool_pos = {"pool": (p_bot, p_bot + pool_total_disp)}
    fwd_pos = stack_nodes(FWD_ORDER, fwd_disp)
    bar_pos = stack_nodes(bar_order_used, bar_disp)
    act_pos = stack_nodes(act_order, act_disp)

    fig = plt.figure(figsize=(12.6, 5.75))
    fig.subplots_adjust(bottom=0.11)
    gs = GridSpec(1, 2, width_ratios=[3.35, 1.18], wspace=0.14)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Column x-positions
    W = 0.042
    X = [0.09, 0.35, 0.63, 0.88]

    # Ribbons: Col 0 -> Col 1
    p_cur = pool_pos["pool"][1]
    for f in FWD_ORDER:
        h = fwd_disp[f]
        bezier_ribbon(ax, X[0] + W, p_cur - h, p_cur, X[1], fwd_pos[f][0], fwd_pos[f][1], FWD_COLOR[f], alpha=0.45)
        p_cur -= h

    # Ribbons: Col 1 -> Col 2 (ordered cleanly top-to-bottom)
    f_cur = {f: fwd_pos[f][1] for f in FWD_ORDER}
    b_cur = {b: bar_pos[b][1] for b in bar_order_used}
    for f in FWD_ORDER:
        for b in bar_order_used:
            h = fb_disp.get((f, b), 0.0)
            if h <= 0:
                continue
            bezier_ribbon(ax, X[1] + W, f_cur[f] - h, f_cur[f], X[2], b_cur[b] - h, b_cur[b], FWD_COLOR[f], alpha=0.44)
            f_cur[f] -= h
            b_cur[b] -= h

    # Ribbons: Col 2 -> Col 3 (re-order inside each barrier node by action)
    b_cur2 = {b: bar_pos[b][1] for b in bar_order_used}
    a_cur = {a: act_pos[a][1] for a in act_order}
    for a in act_order:
        for f in [ff for ff in FWD_ORDER if action_map[ff] == a]:
            for b in bar_order_used:
                h = fb_disp.get((f, b), 0.0)
                if h <= 0:
                    continue
                bezier_ribbon(ax, X[2] + W, b_cur2[b] - h, b_cur2[b], X[3], a_cur[a] - h, a_cur[a], FWD_COLOR[f], alpha=0.44)
                b_cur2[b] -= h
                a_cur[a] -= h

    # Draw node rectangles
    def draw_node(x: float, yb: float, yt: float, color: str) -> None:
        ax.add_patch(mpatches.Rectangle((x, yb), W, yt - yb, facecolor=color, edgecolor="white", linewidth=0.9, zorder=5))

    draw_node(X[0], *pool_pos["pool"], C_BLUE)
    for f in FWD_ORDER:
        draw_node(X[1], *fwd_pos[f], FWD_COLOR[f])
    bar_colors = {"retrain_or_data": "#6D4C41", "script_crash": "#546E7A", "none": "#37474F"}
    for b in bar_order_used:
        draw_node(X[2], *bar_pos[b], bar_colors[b])
    for a in act_order:
        draw_node(X[3], *act_pos[a], act_color[a])

    # Node labels (clean, non-overlapping)
    py_mid = sum(pool_pos["pool"]) / 2
    ax.text(
        X[0] - 0.012,
        py_mid,
        f"Stratum-1\nPool\n\n16 repos\n{total_runs} runs\n{total_h_raw:.2f} h",
        ha="right",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=C_TEXT,
        linespacing=1.22,
    )

    for f in FWD_ORDER:
        yb, yt = fwd_pos[f]
        ym = (yb + yt) / 2
        pct = 100 * fwd_h[f] / total_h_raw
        if f == "major_violation":
            lbl = f"Major ({fwd_n[f]} repos)\n{fwd_h[f]:.2f} h repo ({pct:.1f}%)\n{major_h_rng} on-target"
        elif f == "moderate_drift":
            lbl = f"Moderate ({fwd_n[f]} repos)\n{fwd_h[f]:.2f} h repo ({pct:.1f}%)\n{mod_h_rng} on-target*"
        else:
            lbl = f"{FWD_LABEL[f]} ({fwd_n[f]}) • {fwd_h[f]:.2f} h*"
        ax.text(
            X[1] + W / 2,
            ym,
            lbl,
            ha="center",
            va="center",
            fontsize=5.85 if fwd_h[f] >= 10 else 5.8,
            fontweight="bold",
            color=C_TEXT,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=FWD_COLOR[f], alpha=0.95, lw=0.85),
            zorder=7,
            linespacing=1.18,
        )

    for b in bar_order_used:
        yb, yt = bar_pos[b]
        ym = (yb + yt) / 2
        pct = 100 * bar_h[b] / total_h_raw
        b_short = {"retrain_or_data": "Retrain / Data", "script_crash": "Script Crash", "none": "None\n(Executable)"}[b]
        if yt - yb < 40:
            # A short node cannot hold four lines: use two so the label stays on the node.
            b_text = f"{b_short.replace(chr(10), ' ')}\n{bar_n[b]} repos, {bar_h[b]:.2f} h ({pct:.1f}%)"
        else:
            b_text = f"{b_short}\n{bar_n[b]} repos\n{bar_h[b]:.2f} h ({pct:.1f}%)"
        ax.text(
            X[2] + W / 2,
            ym,
            b_text,
            ha="center",
            va="center",
            fontsize=6.25,
            fontweight="bold",
            color=C_TEXT,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=bar_colors[b], alpha=0.94, lw=0.85),
            zorder=7,
            linespacing=1.18,
        )

    for a in act_order:
        yb, yt = act_pos[a]
        ym = (yb + yt) / 2
        pct = 100 * act_h[a] / total_h_raw
        if a == "halt":
            label_str = (
                f"{act_label[a]}\n"
                f"{tiers['major_lo_n']}–{tiers['major_hi_n']} runs: {major_h_rng}\n"
                f"({major_pct_rng}) [repo: {act_h[a]:.2f} h]"
            )
        elif a == "patch":
            mod_runs_str = (
                f"{tiers['mod_lo_n']} runs"
                if tiers["mod_lo_n"] == tiers["mod_hi_n"]
                else f"{tiers['mod_lo_n']}–{tiers['mod_hi_n']} runs"
            )
            label_str = (
                f"{act_label[a]}\n"
                f"{mod_runs_str}: {mod_h_rng} ({tiers['mod_lo_pct']:.1f}%)*\n"
                f"[{act_n[a]} repos: {act_h[a]:.2f} h]"
            )
        else:
            label_str = f"{act_label[a]}\n{act_n[a]} repos\n{act_h[a]:.2f} h ({pct:.1f}%)"
        ax.text(
            X[3] + W + 0.011,
            ym,
            label_str,
            ha="left",
            va="center",
            fontsize=6.6,
            fontweight="bold",
            color=act_color[a],
            linespacing=1.20,
        )

    # Column headers
    col_headers = [
        (X[0] + W / 2, "Pool"),
        (X[1] + W / 2, "Stage-1 CPU Gate\n(Repo-Level Grade)"),
        (X[2] + W / 2, "1-GPU / 2-h\nReplay Barrier"),
        (X[3] + W / 2, "Shift-Left\nAction"),
    ]
    for cx, ctxt in col_headers:
        ax.text(cx, Y_TOP + 21, ctxt, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_SLATE_DARK, linespacing=1.18)

    ax.text(
        0.54,
        -24,
        f"*On-target Mod+Maj: {modmaj_h_rng} ({modmaj_pct_rng}, dep. on C-07 ckpt-eval); "
        f"{tiers['off_n']} off-target runs = {tiers['off_h']:.2f} h ({tiers['off_pct']:.1f}%). Minor/Conf. expanded for legibility.",
        ha="center",
        va="center",
        fontsize=6.1,
        color=C_MUTED,
        style="italic",
    )

    ax.set_xlim(-0.04, 1.24)
    ax.set_ylim(-36, Y_TOP + 54)
    ax.axis("off")
    ax.set_title(
        f"(a)  Stratum-1 RECLAIM Compute Flow  (N = 16 repos, {total_runs} runs, {total_h_raw:.2f} H100-h)",
        loc="left",
        fontsize=9.8,
        pad=10,
        color=C_TEXT,
    )

    # --- Panel (b): Visually separated Stratum-2 Companion (N=4) ---
    ax2.set_facecolor(C_SLATE_LIGHT)
    for spine in ax2.spines.values():
        spine.set_visible(True)
        spine.set_color("#90A4AE")
        spine.set_linewidth(1.0)

    s2_fwd = defaultdict(int)
    s2_rev = defaultdict(int)
    s2_bar = defaultdict(int)
    for r in s2:
        s2_fwd[r["forward_fidelity"]] += 1
        s2_rev[bool(r["reverse_drift"])] += 1
        s2_bar[r["replay_barrier"]] += 1

    categories = [
        ("Forward\nGrade", [(f"Major ({s2_fwd['major_violation']})", s2_fwd["major_violation"], C_MAJOR), (f"Mod. ({s2_fwd['moderate_drift']})", s2_fwd["moderate_drift"], C_MOD)]),
        ("Reverse\nDrift", [(f"Yes ({s2_rev[True]})", s2_rev[True], C_PURPLE), (f"No ({s2_rev[False]})", s2_rev[False], "#90A4AE")]),
        ("Replay\nBarrier", [(f"Retrain/Data ({s2_bar['retrain_or_data']})", s2_bar["retrain_or_data"], "#6D4C41"), (f"Cache/\nScorer ({s2_bar['cache_or_scorer']})", s2_bar["cache_or_scorer"], "#78909C")]),
    ]

    y_positions = [2.30, 1.38, 0.46]
    bar_h_px = 0.48
    for y, (cat_lbl, segs) in zip(y_positions, categories):
        left = 0.0
        for seg_lbl, cnt, col in segs:
            if cnt <= 0:
                continue
            width = 100.0 * cnt / len(s2)
            ax2.barh(y, width, left=left, height=bar_h_px, color=col, edgecolor="white", linewidth=1.1, zorder=3)
            ax2.text(
                left + width / 2,
                y,
                seg_lbl,
                ha="center",
                va="center",
                fontsize=6.5 if width >= 30 else 5.8,
                fontweight="bold",
                color="white",
                zorder=4,
            )
            left += width
        ax2.text(0, y + 0.31, cat_lbl.replace("\n", " "), ha="left", va="bottom", fontsize=7.6, fontweight="bold", color=C_SLATE_DARK)

    # Bottom callout box inside panel (b) using axes-fraction bbox (avoids aspect-ratio corner spikes)
    ax2.text(
        0.5,
        0.12,
        f"No RECLAIM compute\n0/4 pass 1-GPU / 2-h replay\n{s2_fwd['major_violation']}/4 Major (Stage-1 gate)",
        transform=ax2.transAxes,
        ha="center",
        va="center",
        fontsize=6.85,
        fontweight="bold",
        color=C_SLATE_DARK,
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor=C_SLATE, lw=0.95),
        zorder=4,
    )

    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.78, 3.05)
    ax2.set_yticks([])
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.2, color=C_MUTED)
    ax2.set_title(
        "(b)  Stratum-2 Companion\n(N = 4 cross-venue, separate)",
        loc="left",
        fontsize=9.2,
        pad=10,
        color=C_SLATE_DARK,
    )

    save_figure(fig, "reclaim_compute_by_grade")
    plt.close(fig)
    return (
        f"(a) Flow of all {total_h_raw:.2f} raw H100-hours ({total_runs} runs) across Stratum 1 (N=16) "
        f"from Stage-1 CPU gate repository-level grades through strict-precedence 1-GPU/2-h replay barriers to shift-left gate actions. "
        f"At the run level (Appendix D), on-target Major runs total {tiers['major_lo_h']:.2f} h ({tiers['major_lo_pct']:.1f}%, {tiers['major_lo_n']} training/active-loop runs) to {tiers['major_hi_h']:.2f} h ({tiers['major_hi_pct']:.1f}%, incl. two C-07 ckpt-eval runs executing the discrepant DOPRI5 sampler); "
        f"on-target Mod+Maj spans {modmaj_h_rng} ({modmaj_pct_rng}). "
        f"Repository-level upper bounds: 5/16 Major (139.63 h, 49.7%), {fwd_n['major_violation']+fwd_n['moderate_drift']}/16 Mod+Maj ({fwd_h['major_violation']+fwd_h['moderate_drift']:.2f} h, {100*(fwd_h['major_violation']+fwd_h['moderate_drift'])/total_h_raw:.1f}%). "
        f"Minor ({fwd_h['minor_drift']:.2f} h) and Conforming ({fwd_h['conforming']:.2f} h) ribbons are expanded visually for readability. "
        f"(b) Visually separated Stratum-2 cross-venue companion (N=4, no RECLAIM compute): {s2_fwd['major_violation']} Major / {s2_fwd['moderate_drift']} Moderate, {s2_rev[True]} Reverse Drift, {s2_bar['retrain_or_data']} Retrain/Data and {s2_bar['cache_or_scorer']} Cache/Scorer barrier."
    )


# ---------------------------------------------------------------------------
# Figure 3: Structural Modes (A-D) & Replay Barriers (Strata Separated)
# ---------------------------------------------------------------------------


def build_fig3(adj: dict, modes: Dict[str, List[str]]) -> str:
    s1 = [r for r in adj["repositories"] if r["reclaim_pool_member"]]
    s2 = [r for r in adj["repositories"] if not r["reclaim_pool_member"]]
    n1, n2 = len(s1), len(s2)

    mode_defs = [
        ("A", "Mode A: Unstated\nObjectives / Config"),
        ("B", "Mode B: Absent / Disabled /\nBroken Mechanism"),
        ("C", "Mode C: Eval Leak /\nBroken Control"),
        ("D", "Mode D: Reverse\nManuscript Drift"),
    ]

    s1_mode_pct = [100.0 * sum(1 for r in s1 if m in modes[r["id"]]) / n1 for m, _ in mode_defs]
    s1_mode_k = [sum(1 for r in s1 if m in modes[r["id"]]) for m, _ in mode_defs]
    s2_mode_pct = [100.0 * sum(1 for r in s2 if m in modes[r["id"]]) / n2 for m, _ in mode_defs]
    s2_mode_k = [sum(1 for r in s2 if m in modes[r["id"]]) for m, _ in mode_defs]

    s1_bar_k = [sum(1 for r in s1 if r["replay_barrier"] == b) for b in BAR_ORDER]
    s1_bar_pct = [100.0 * k / n1 for k in s1_bar_k]
    s2_bar_k = [sum(1 for r in s2 if r["replay_barrier"] == b) for b in BAR_ORDER]
    s2_bar_pct = [100.0 * k / n2 for k in s2_bar_k]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.15))
    fig.subplots_adjust(wspace=0.40, bottom=0.15, top=0.80, left=0.18, right=0.97)

    y = np.arange(len(mode_defs))[::-1]
    bh = 0.34

    # Panel (a): Modes A-D
    b1 = ax1.barh(y + bh / 2, s1_mode_pct, height=bh, color=C_BLUE, label=f"Stratum 1: RECLAIM (N={n1})", edgecolor="white", lw=0.7, zorder=3)
    b2 = ax1.barh(y - bh / 2, s2_mode_pct, height=bh, color=C_SLATE, label=f"Stratum 2: Cross-venue (N={n2})", edgecolor="white", lw=0.7, zorder=3)

    for rect, k, pct in zip(b1, s1_mode_k, s1_mode_pct):
        ax1.text(pct + 1.8, rect.get_y() + rect.get_height() / 2, f"{k}/{n1} ({pct:.1f}%)", va="center", ha="left", fontsize=7.9, color=C_BLUE, fontweight="bold")
    for rect, k, pct in zip(b2, s2_mode_k, s2_mode_pct):
        ax1.text(pct + 1.8, rect.get_y() + rect.get_height() / 2, f"{k}/{n2} ({pct:.1f}%)", va="center", ha="left", fontsize=7.9, color=C_SLATE_DARK, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in mode_defs], fontsize=8.6, color=C_TEXT)
    ax1.set_xlim(0, 140)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.0)
    ax1.grid(axis="x", zorder=0)
    ax1.set_xlabel("% of stratum (overlapping tags)", fontsize=8.6)
    ax1.set_title("(a)  Overlapping Discrepancy Modes (A–D)", loc="left", pad=9, fontsize=9.8)

    # Panel (b): Replay Barriers
    yb = np.arange(len(BAR_ORDER))[::-1]
    c1 = ax2.barh(yb + bh / 2, s1_bar_pct, height=bh, color=C_BLUE, edgecolor="white", lw=0.7, zorder=3)
    c2 = ax2.barh(yb - bh / 2, s2_bar_pct, height=bh, color=C_SLATE, edgecolor="white", lw=0.7, zorder=3)

    for rect, k, pct in zip(c1, s1_bar_k, s1_bar_pct):
        ax2.text(pct + 1.8, rect.get_y() + rect.get_height() / 2, f"{k}/{n1} ({pct:.1f}%)", va="center", ha="left", fontsize=7.9, color=C_BLUE, fontweight="bold")
    for rect, k, pct in zip(c2, s2_bar_k, s2_bar_pct):
        ax2.text(pct + 1.8, rect.get_y() + rect.get_height() / 2, f"{k}/{n2} ({pct:.1f}%)", va="center", ha="left", fontsize=7.9, color=C_SLATE_DARK, fontweight="bold")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([BAR_LABEL[b] for b in BAR_ORDER], fontsize=8.6, color=C_TEXT)
    ax2.set_xlim(0, 120)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.0)
    ax2.grid(axis="x", zorder=0)
    ax2.set_xlabel("% of stratum (mutually exclusive)", fontsize=8.6)
    ax2.set_title("(b)  1-GPU / 2-h Replay Barriers", loc="left", pad=9, fontsize=9.8)

    # Single shared legend centered above both panels; NO oversized embedded footer
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.96),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=C_BORDER,
        fontsize=8.4,
    )

    save_figure(fig, "modes_and_barriers")
    plt.close(fig)
    return (
        "Stratum-separated discrepancy modes and replay barriers across all N=20 audited repositories. "
        f"(a) Overlapping discrepancy modes parsed from evidence files for Stratum 1 (N={n1}) vs. Stratum 2 (N={n2}): "
        f"Mode A ({s1_mode_k[0]}/{n1}, {s2_mode_k[0]}/{n2}), Mode B ({s1_mode_k[1]}/{n1}, {s2_mode_k[1]}/{n2}), "
        f"Mode C ({s1_mode_k[2]}/{n1}, {s2_mode_k[2]}/{n2}), and Mode D ({s1_mode_k[3]}/{n1}, {s2_mode_k[3]}/{n2}). "
        f"(b) Mutually exclusive strict-precedence 1-GPU/2-h replay barriers: Retrain/Data ({s1_bar_k[0]}/{n1}, {s2_bar_k[0]}/{n2}), "
        f"Cache/Scorer ({s1_bar_k[1]}/{n1}, {s2_bar_k[1]}/{n2}), Script Crash ({s1_bar_k[2]}/{n1}, {s2_bar_k[2]}/{n2}), "
        f"and None ({s1_bar_k[3]}/{n1}, {s2_bar_k[3]}/{n2})."
    )


# ---------------------------------------------------------------------------
# Figure 4: 2x2 Counterfactual Grid (C-13 CPU, C-10 CPU, C-14 GPU, C-08 GPU)
# ---------------------------------------------------------------------------


def build_fig4(c13: dict, c10: dict, c14: dict, c08: dict) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(11.9, 8.2))
    fig.subplots_adjust(hspace=0.40, wspace=0.26)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # Colorblind-safe Okabe-Ito pair
    cb_orig = "#D55E00"
    cb_patch = "#0072B2"

    # --- Panel (a): C-13 (UnivCircuits) Null Jaccard Density Sweep (10 seeds) ---
    rhos = np.array(c13["densities"], dtype=float)

    def _c13_series(branch: str, field: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ms, ls, hs = [], [], []
        for entry in c13[branch]["densities"]:
            mu, lo, hi = mean_and_ci95([s[field] for s in entry["per_seed"]])
            ms.append(mu)
            ls.append(lo)
            hs.append(hi)
        return np.array(ms), np.array(ls), np.array(hs)

    orig_e, orig_e_lo, orig_e_hi = _c13_series("original", "j_null_edge")
    pat_e, pat_e_lo, pat_e_hi = _c13_series("patched", "j_null_edge")
    orig_p, orig_p_lo, orig_p_hi = _c13_series("original", "j_null_path")
    pat_p, pat_p_lo, pat_p_hi = _c13_series("patched", "j_null_path")

    ax_a.axvspan(0.05, 0.25, color="#FFF3E0", alpha=0.85, zorder=0)
    ax_a.text(0.15, 0.96, "Sparse\nregime", transform=ax_a.get_xaxis_transform(), ha="center", va="top", fontsize=6.4, color="#8D4E00", style="italic")
    for m, lo, hi, lbl, col, ls, mk in [
        (orig_e, orig_e_lo, orig_e_hi, "Edge null (Original)", C_MAJOR, "-", "o"),
        (pat_e, pat_e_lo, pat_e_hi, "Edge null (Patched)", C_CONF, "--", "s"),
        (orig_p, orig_p_lo, orig_p_hi, "Path null (Original)", C_BLUE, "-", "^"),
        (pat_p, pat_p_lo, pat_p_hi, "Path null (Patched)", C_PURPLE, "--", "D"),
    ]:
        ax_a.plot(rhos, m, color=col, linestyle=ls, marker=mk, markersize=3.8, lw=1.5, label=lbl, zorder=4)
        ax_a.fill_between(rhos, lo, hi, color=col, alpha=0.14, zorder=2)

    ax_a.text(
        0.56,
        0.03,
        f"ρ = 0.2: Edge {orig_e[2]:.3f} vs. {pat_e[2]:.3f} (1.04×)\n"
        f"ρ = 1.0: Edge {orig_e[-1]:.3f}, Path {orig_p[-1]:.3f} vs. {pat_e[-1]:.3f}",
        transform=ax_a.transAxes,
        fontsize=6.1,
        color=C_TEXT,
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFFBF5", edgecolor=C_BORDER, lw=0.8),
        zorder=5,
    )
    ax_a.set_xlim(0.03, 1.03)
    ax_a.set_xticks([0.05, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylim(0, 1.09)
    ax_a.set_xlabel("Subgraph density ρ")
    ax_a.set_ylabel("Null Jaccard baseline (mean ± 95% CI)")
    ax_a.grid(True, linestyle="--", alpha=0.65, zorder=1)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.84), frameon=True, facecolor="white", edgecolor=C_BORDER, fontsize=6.4)
    ax_a.set_title("(a)  C-13 (UnivCircuits): Null-Control Sweep", loc="left", pad=8)

    # --- Panel (b): C-10 (BenchPred) 10-Seed Synthetic CPU PCA CV Fix ---
    metrics_c10 = [("target_estimation_gap", "Target Estimation Gap"), ("target_rmse", "Target RMSE")]
    xc = np.arange(len(metrics_c10))
    bw = 0.34
    rng = np.random.default_rng(7)

    for idx_v, (vkey, vlbl, vcol) in enumerate([("original", "Original (chained fancy-index)", cb_orig), ("patched", "Patched (np.ix_ mask)", cb_patch)]):
        offset = -bw / 2 if idx_v == 0 else bw / 2
        vals = [c10[vkey]["summary"][mk]["mean"] for mk, _ in metrics_c10]
        lo = [vals[i] - c10[vkey]["summary"][mk]["ci95_low"] for i, (mk, _) in enumerate(metrics_c10)]
        hi = [c10[vkey]["summary"][mk]["ci95_high"] - vals[i] for i, (mk, _) in enumerate(metrics_c10)]
        ax_b.bar(xc + offset, vals, yerr=[lo, hi], width=bw, capsize=3.5, color=vcol, alpha=0.88, edgecolor="white", lw=0.8, label=vlbl, error_kw=dict(ecolor=C_TEXT, lw=1.0), zorder=3)
        for i, (mk, _) in enumerate(metrics_c10):
            pts = [s[mk] for s in c10[vkey]["per_seed"]]
            jitter = rng.uniform(-0.07, 0.07, size=len(pts))
            ax_b.scatter(np.full(len(pts), xc[i] + offset) + jitter, pts, s=16, color=C_TEXT, alpha=0.55, linewidths=0, zorder=4)
            ax_b.text(xc[i] + offset, max(vals[i] + hi[i], max(pts)) + 0.00022, f"{vals[i]:.4f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=vcol)

    d_gap = c10["paired_delta_patched_minus_original"]["target_estimation_gap"]
    ax_b.text(
        0.50,
        0.97,
        "Original: 0 NaNs masked, 10/10 locked at n_comp = 2\n"
        "Patched: 1,200 NaNs masked, 10/10 recover rank = 10\n"
        f"Paired Δ Gap = {d_gap['mean']:.5f}  (95% CI [{d_gap['ci95_low']:.5f}, {d_gap['ci95_high']:.5f}])",
        transform=ax_b.transAxes,
        va="top",
        ha="center",
        fontsize=6.4,
        color=C_TEXT,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F4FAF6", edgecolor=C_BORDER, lw=0.85),
        linespacing=1.28,
        zorder=5,
    )

    ax_b.set_xticks(xc)
    ax_b.set_xticklabels([lbl for _, lbl in metrics_c10], fontsize=8.0)
    ax_b.set_ylim(0, 0.0096)
    ax_b.set_ylabel("Error (mean ± 95% CI, n=10 seeds)")
    ax_b.grid(axis="y", zorder=0)
    ax_b.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, facecolor="white", edgecolor=C_BORDER, fontsize=6.7)
    ax_b.set_title("(b)  C-10 (BenchPred): Synthetic PCA CV Masking Fix", loc="left", pad=8)

    # --- Panel (c): C-14 (Echo Learning, Major) Full 5-Seed Copy-Paste 2x2 (NVIDIA L4) ---
    c14_order = ["original", "beta_frozen", "eig_init", "both_fixed"]
    c14_labels = [
        "Original\n(β free,\nWᵀW init)",
        "Beta-Frozen\n(β=0.05,\nWᵀW init)",
        "Eig-Init\n(β free,\n[0.5,1] eigs)",
        "Both-Fixed\n(β=0.05,\n[0.5,1] eigs)",
    ]
    c14_colors = [C_MAJOR, "#5C8AB8", C_MOD, C_CONF]
    x14 = np.arange(len(c14_order))
    c14_means = [c14["variants"][v]["summary"]["mean"] * 100.0 for v in c14_order]
    c14_sds = [c14["variants"][v]["summary"]["sd"] * 100.0 for v in c14_order]

    bars14 = ax_c.bar(x14, c14_means, yerr=c14_sds, capsize=4.0, color=c14_colors, alpha=0.88, width=0.58, edgecolor="white", lw=0.8, error_kw=dict(ecolor=C_TEXT, lw=1.05), zorder=3)
    rng14 = np.random.default_rng(14)
    for i, v in enumerate(c14_order):
        pts = [p["final_test_metric"] * 100.0 for p in c14["variants"][v]["per_seed"]]
        jit = rng14.uniform(-0.10, 0.10, size=len(pts))
        ax_c.scatter(np.full(len(pts), x14[i]) + jit, pts, s=22, color=C_TEXT, edgecolor="white", lw=0.4, zorder=4)
        top_y = min(max(c14_means[i] + c14_sds[i], max(pts)), 99.0)
        lbl_y = 100.2 if i == 0 else max(c14_means[i] + c14_sds[i], max(pts)) + 1.0
        if i == 0:
            lbl_y = 97.5
        ax_c.text(x14[i], lbl_y, f"{c14_means[i]:.1f}±{c14_sds[i]:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_TEXT)

    ax_c.annotate(
        "seed 1 collapse\n(50.8%, β=0.125)",
        xy=(0.0, 50.8),
        xytext=(0.36, 61.5),
        fontsize=6.3,
        color=C_MAJOR,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_MAJOR, lw=1.0),
        ha="left",
        va="center",
        zorder=5,
    )

    bf_ei = c14["paired_contrasts"]["both_fixed_minus_eig_init"]
    ax_c.text(
        0.98,
        0.04,
        f"Pure β fix (Both-Fixed − Eig-Init, 5/5 seeds):\n"
        f"Δ = {bf_ei['mean_delta']*100:+.2f} pp  (95% CI [{bf_ei['ci95_paired_t'][0]*100:+.2f}, {bf_ei['ci95_paired_t'][1]*100:+.2f}] pp)\n"
        f"t = {bf_ei['t_stat_df4']:.2f} (p < 0.0005)  •  SD cut 29×–87× vs. Original",
        transform=ax_c.transAxes,
        va="bottom",
        ha="right",
        fontsize=6.2,
        color=C_TEXT,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FDECEC", edgecolor=C_MAJOR, lw=0.85),
        linespacing=1.28,
        zorder=5,
    )

    ax_c.set_xticks(x14)
    ax_c.set_xticklabels(c14_labels, fontsize=7.1)
    ax_c.set_ylim(42, 108)
    ax_c.set_ylabel("Copy-Paste Test Accuracy (%, mean ± SD)")
    ax_c.set_xlabel(
        f"Table 1 full 50-ep Copy-Paste • NVIDIA L4 ({c14['runtime']['total_gpu_hours']:.2f} GPU-h, 0 NaNs)",
        fontsize=6.5,
        color=C_MUTED,
        style="italic",
        labelpad=5,
    )
    ax_c.grid(axis="y", zorder=0)
    ax_c.set_title("(c)  C-14 (Echo Learning, Major): 5-Seed Copy-Paste 2×2", loc="left", pad=8)

    # --- Panel (d): C-08 (CKA-RL) 3-Seed 1-GPU Major Smoke Check (Tesla T4) ---
    m_c08 = [
        ("all_tasks_mean_return", "All Tasks\n(t0–t3)"),
        ("transfer_tasks_mean_return", "Transfer\n(t1–t3)"),
        ("task3_merged_pool_return", "Merged Pool\n(t3)"),
    ]
    xd = np.arange(len(m_c08))
    bwd = 0.34

    def seed_metric(vkey: str, mkey: str) -> List[float]:
        out = []
        for s in c08["variants"][vkey]["per_seed"]:
            ts = [t["eval_return_mean"] for t in s["tasks"]]
            if mkey == "all_tasks_mean_return":
                out.append(float(np.mean(ts)))
            elif mkey == "transfer_tasks_mean_return":
                out.append(float(np.mean(ts[1:])))
            else:
                out.append(float(ts[3]))
        return out

    for idx_v, (vkey, vlbl, vcol) in enumerate([
        ("original", f"Default ({100*c08['variants']['original']['fused_param_fraction']:.1f}% fused)", cb_orig),
        ("patched", f"Optional fusion ({100*c08['variants']['patched']['fused_param_fraction']:.0f}% fused)", cb_patch),
    ]):
        offset = -bwd / 2 if idx_v == 0 else bwd / 2
        vals = [c08["variants"][vkey]["summary"][mk]["mean"] for mk, _ in m_c08]
        lo = [vals[i] - c08["variants"][vkey]["summary"][mk]["ci95_low"] for i, (mk, _) in enumerate(m_c08)]
        hi = [c08["variants"][vkey]["summary"][mk]["ci95_high"] - vals[i] for i, (mk, _) in enumerate(m_c08)]
        ax_d.bar(xd + offset, vals, yerr=[lo, hi], width=bwd, capsize=3.5, color=vcol, alpha=0.88, edgecolor="white", lw=0.8, label=vlbl, error_kw=dict(ecolor=C_TEXT, lw=1.0), zorder=3)
        for i, (mk, _) in enumerate(m_c08):
            pts = seed_metric(vkey, mk)
            ax_d.scatter(np.full(len(pts), xd[i] + offset) + np.array([-0.045, 0.0, 0.045]), pts, s=22, color=C_TEXT, edgecolor="white", lw=0.4, zorder=4)

    delta_txts = [
        f"Δ = {c08['paired_delta_patched_minus_original']['all_tasks_mean_return']['mean']:+.2f}\nCI [-45.5, +44.2]",
        f"Δ = {c08['paired_delta_patched_minus_original']['transfer_tasks_mean_return']['mean']:+.2f}\nCI [-60.7, +59.0]",
        f"Δ = {c08['paired_delta_patched_minus_original']['task3_merged_pool_return']['mean']:+.1f} (n.s.)\nCI [-71.8, +135.2]",
    ]
    for i, dtxt in enumerate(delta_txts):
        ax_d.text(xd[i], 282, dtxt, ha="center", va="bottom", fontsize=6.45, fontweight="bold", color=C_TEXT, linespacing=1.18,
                  bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_BORDER, lw=0.75))

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lbl for _, lbl in m_c08], fontsize=7.9)
    ax_d.set_ylim(0, 392)
    ax_d.set_ylabel("Eval Return (mean ± 95% CI, 20 ep/task)")
    ax_d.set_xlabel(
        f"25k steps/task smoke diagnostic • Tesla T4 ({c08['runtime']['total_gpu_hours']:.2f} GPU-h) • t0 exact; t1=-17.3, t2=-17.0",
        fontsize=6.5,
        color=C_MUTED,
        style="italic",
        labelpad=5,
    )
    ax_d.grid(axis="y", zorder=0)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=True, facecolor="white", edgecolor=C_BORDER, fontsize=6.9)
    ax_d.set_title("(d)  C-08 (CKA-RL, Major): 3-Seed 25k-Step GPU Smoke Check", loc="left", pad=8)

    save_figure(fig, "counterfactuals")
    plt.close(fig)
    return (
        "Paired counterfactual ablations on CPU (C-13, C-10), a full-scale 5-seed GPU 2x2 factorial on a Major discrepancy (C-14), and a 25k-step smoke-scale GPU check (C-08). "
        f"(a) C-13 (UnivCircuits) 10-seed null Jaccard density sweep: in the sparse regime (ρ ∈ [0.05, 0.25]), sampling with replacement barely shifts the null baseline (ρ = 0.2: Edge {orig_e[2]:.3f} vs. {pat_e[2]:.3f}); at saturation (ρ = 1.0), Original reaches Edge {orig_e[-1]:.3f} / Path {orig_p[-1]:.3f} vs. 1.000. "
        f"(b) C-10 (BenchPred) 10-seed synthetic planted-rank (60x120, rank 10) CPU PCA CV fix: np.ix_ masks 1,200 NaNs, recovers rank 10 in 10/10 seeds, cuts estimation gap by {abs(d_gap['mean']):.5f}. "
        f"(c) C-14 (Echo Learning, Major) full 50-epoch, 5-seed Copy-Paste 2x2 factorial (NVIDIA L4, {c14['runtime']['total_gpu_hours']:.2f} GPU-h, 0 NaNs): "
        f"Original (86.0±19.7%) collapses on seed 1 (50.8%, β=0.125; 1/5 vs. 0/5, Fisher p=1.0); within the factorial, freezing undisclosed β (Both-Fixed minus Eig-Init) drops accuracy "
        f"{bf_ei['mean_delta']*100:+.2f} pp (95% CI [{bf_ei['ci95_paired_t'][0]*100:+.2f}, {bf_ei['ci95_paired_t'][1]*100:+.2f}] pp, t={bf_ei['t_stat_df4']:.2f}, 5/5 seeds; contrasts vs. Original are n.s.). "
        f"(d) C-08 (CKA-RL, Major) 3-seed 25k-step/task smoke-scale Tesla T4 check ({c08['runtime']['total_gpu_hours']:.2f} GPU-h): underpowered (overall -0.65, CI [-45.5, +44.2]; t1=-17.3, t2=-17.0, t3=+31.7, CI [-71.8, +135.2])."
    )


# ---------------------------------------------------------------------------
# Figure A1 (Appendix): C-13 Null Jaccard Density Sweep
# ---------------------------------------------------------------------------


def build_figA1(c13: dict) -> str:
    rhos = np.array(c13["densities"], dtype=float)

    def extract_series(branch: str, field: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        means, lows, highs = [], [], []
        for entry in c13[branch]["densities"]:
            vals = [s[field] for s in entry["per_seed"]]
            mu, lo, hi = mean_and_ci95(vals)
            means.append(mu)
            lows.append(lo)
            highs.append(hi)
        return np.array(means), np.array(lows), np.array(highs)

    orig_e, orig_e_lo, orig_e_hi = extract_series("original", "j_null_edge")
    pat_e, pat_e_lo, pat_e_hi = extract_series("patched", "j_null_edge")
    orig_p, orig_p_lo, orig_p_hi = extract_series("original", "j_null_path")
    pat_p, pat_p_lo, pat_p_hi = extract_series("patched", "j_null_path")

    orig_er, orig_er_lo, orig_er_hi = extract_series("original", "edge_ratio")
    pat_er, pat_er_lo, pat_er_hi = extract_series("patched", "edge_ratio")
    orig_pr, orig_pr_lo, orig_pr_hi = extract_series("original", "path_ratio")
    pat_pr, pat_pr_lo, pat_pr_hi = extract_series("patched", "path_ratio")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    fig.subplots_adjust(wspace=0.25)

    for ax in (ax1, ax2):
        ax.axvspan(0.05, 0.25, color="#FFF3E0", alpha=0.85, zorder=0)
        ax.text(0.15, 0.96, "Sparse circuit\nregime", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.7, color="#8D4E00", style="italic")
        ax.grid(True, linestyle="--", alpha=0.65, zorder=1)
        ax.set_xlabel("Subgraph density  ρ")
        ax.set_xlim(0.03, 1.03)
        ax.set_xticks([0.05, 0.2, 0.4, 0.6, 0.8, 1.0])

    # Panel (a): Null Jaccard
    for m, lo, hi, lbl, col, ls, mk in [
        (orig_e, orig_e_lo, orig_e_hi, "Edge null (Original)", C_MAJOR, "-", "o"),
        (pat_e, pat_e_lo, pat_e_hi, "Edge null (Patched)", C_CONF, "--", "s"),
        (orig_p, orig_p_lo, orig_p_hi, "Path null (Original)", C_BLUE, "-", "^"),
        (pat_p, pat_p_lo, pat_p_hi, "Path null (Patched)", C_PURPLE, "--", "D"),
    ]:
        ax1.plot(rhos, m, color=col, linestyle=ls, marker=mk, markersize=4.2, lw=1.6, label=lbl, zorder=4)
        ax1.fill_between(rhos, lo, hi, color=col, alpha=0.14, zorder=2)

    ax1.text(
        0.61,
        0.025,
        f"At ρ = 1.0 (saturated):\nOriginal: Edge ≈ {orig_e[-1]:.3f}, Path ≈ {orig_p[-1]:.3f}\nPatched (no-repl.): Edge = Path = {pat_e[-1]:.3f}",
        fontsize=6.3,
        color=C_TEXT,
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_BORDER, lw=0.8),
        zorder=6,
    )
    ax1.set_ylim(0, 1.09)
    ax1.set_ylabel("Null Jaccard baseline (mean ± 95% CI, n=10)")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.86), frameon=True, facecolor="white", edgecolor=C_BORDER, fontsize=6.9)
    ax1.set_title("(a)  Null Jaccard Baseline vs. Graph Density", loc="left", pad=8)

    # Panel (b): Observed / Null ratio (log scale)
    for m, lo, hi, lbl, col, ls, mk in [
        (orig_er, orig_er_lo, orig_er_hi, "Edge ratio (Original)", C_MAJOR, "-", "o"),
        (pat_er, pat_er_lo, pat_er_hi, "Edge ratio (Patched)", C_CONF, "--", "s"),
        (orig_pr, orig_pr_lo, orig_pr_hi, "Path ratio (Original)", C_BLUE, "-", "^"),
        (pat_pr, pat_pr_lo, pat_pr_hi, "Path ratio (Patched)", C_PURPLE, "--", "D"),
    ]:
        ax2.plot(rhos, m, color=col, linestyle=ls, marker=mk, markersize=4.2, lw=1.6, label=lbl, zorder=4)
        ax2.fill_between(rhos, np.maximum(lo, 1.0), hi, color=col, alpha=0.14, zorder=2)

    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 90.0)
    ax2.set_yticks([1, 2, 5, 10, 20, 50])
    ax2.set_yticklabels(["1×", "2×", "5×", "10×", "20×", "50×"])
    ax2.set_ylabel(r"Observed / Null ratio ($J_{\mathrm{obs}} / J_{\mathrm{null}}$, log scale)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_BORDER, fontsize=6.9)
    ax2.set_title("(b)  Signal-to-Null Inflation vs. Density", loc="left", pad=8)

    save_figure(fig, "c13_null_sweep")
    plt.close(fig)
    return (
        "Case C-13 (UnivCircuits) null Jaccard density sweep across ρ ∈ [0.05, 1.0] (10 seeds, shaded 95% t-CIs). "
        f"(a) In the sparse circuit regime (ρ ∈ [0.05, 0.25], shaded), the random-baseline null Jaccard stays small; "
        f"at full saturation (ρ = 1.0), Original baselines reach Edge ≈ {orig_e[-1]:.3f} and Path ≈ {orig_p[-1]:.3f}, "
        f"while Patched sampling without replacement reaches {pat_e[-1]:.3f} for both. "
        f"(b) Corresponding edge observed-to-null ratio (log scale) collapses from ~{orig_er[0]:.0f}× at ρ = 0.05 to ~{orig_er[-1]:.2f}× (Original) and {pat_er[-1]:.2f}× (Patched) at saturation."
    )


def main() -> None:
    global OUT_DIR, FIG_FORMAT, FIG_DPI
    parser = argparse.ArgumentParser(description="Rebuild the paper's figures from the committed data files.")
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR, help=f"output folder (default: {OUT_DIR})")
    parser.add_argument("--format", choices=["pdf", "png", "svg"], default=FIG_FORMAT, help="output format (default: pdf)")
    parser.add_argument("--dpi", type=int, default=FIG_DPI, help="resolution of png output (default: 200)")
    args = parser.parse_args()
    OUT_DIR, FIG_FORMAT, FIG_DPI = args.out_dir.resolve(), args.format, args.dpi

    setup_rcparams()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    adj = load_json("data/adjudicated_n20.json")
    rec = load_json("data/reclaim_runs_s1.json")
    docker = load_json("data/docker_runtime_n20.json")
    _cf_summary = load_json("counterfactuals/summary.json")
    c10 = load_json("counterfactuals/C-10/results.json")
    c14 = load_json("counterfactuals/C-14/results.json")
    c08 = load_json("counterfactuals/C-08/results.json")
    c13 = load_json("counterfactuals/C-13/results.json")
    modes = parse_structural_modes()
    tiers = load_run_tiers()

    texts = [
        build_fig1(adj, docker, tiers),
        build_fig2(adj, rec, tiers),
        build_fig3(adj, modes),
        build_fig4(c13, c10, c14, c08),
        build_figA1(c13),
    ]
    captions = {f"{stem}.{FIG_FORMAT}": text for stem, text in zip(FIGURE_STEMS, texts)}

    cap_path = OUT_DIR / "captions.json"
    cap_path.write_text(json.dumps(captions, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(captions)} {FIG_FORMAT.upper()} figures + captions.json to {OUT_DIR}")
    for name in captions:
        p = OUT_DIR / name
        print(f"  {name}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
