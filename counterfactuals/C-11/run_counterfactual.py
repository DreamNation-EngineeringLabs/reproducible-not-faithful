"""Paired 4-way factorial CPU counterfactual runner for C-11 (RobustGossip / GoTrim)."""

from __future__ import annotations

import json
import random
import shutil
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import yaml
from scipy.stats import trim_mean

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "witnesses"))
sys.path.insert(0, str(REPO_ROOT / "counterfactuals"))

from _harness import import_fixture_module  # noqa: E402
from _patch import apply_unified_patch, summarize_seeds  # noqa: E402

CASE_DIR = Path(__file__).resolve().parent
ORIG_FIXTURES = REPO_ROOT / "witnesses/C-11/fixtures"
RANK_FIXTURE_SRC = CASE_DIR / "fixtures/src/rank.py"
SEEDS = list(range(10))

STOCHASTIC_METRICS = (
    "graph_connectivity",
    "gotrim_gorank_mse",
    "gotrim_gorank_mae",
    "gotrim_baseline_mse",
    "gotrim_baseline_mae",
    "gorank_rank_mae",
)


def _split_patch_by_file(patch_text: str) -> dict[str, str]:
    """Split a multi-file unified diff into per-relative-path patch chunks."""
    chunks: dict[str, str] = {}
    current_lines: list[str] = []
    current_key: str | None = None
    lines = patch_text.splitlines(keepends=True)
    idx = 0
    while idx < len(lines):
        if lines[idx].startswith("--- "):
            if current_key is not None and current_lines:
                chunks[current_key] = "".join(current_lines)
            current_lines = [lines[idx]]
            if idx + 1 < len(lines) and lines[idx + 1].startswith("+++ "):
                new_raw = lines[idx + 1][4:].strip().split("\t")[0]
                current_key = new_raw[2:] if new_raw.startswith("b/") else new_raw
                current_lines.append(lines[idx + 1])
                idx += 2
                continue
        elif current_key is not None:
            current_lines.append(lines[idx])
        idx += 1
    if current_key is not None and current_lines:
        chunks[current_key] = "".join(current_lines)
    return chunks


def _load_c11_modules(workdir: Path, tag: str) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    utils_mod = import_fixture_module(workdir / "src/utils.py", f"m4_c11_utils_{tag}")
    src_pkg = ModuleType("src")
    src_pkg.utils = utils_mod
    stubs = {"src": src_pkg, "src.utils": utils_mod}

    graph_mod = import_fixture_module(workdir / "src/graph.py", f"m4_c11_graph_{tag}", stubs=stubs)
    trim_mod = import_fixture_module(workdir / "src/trim.py", f"m4_c11_trim_{tag}", stubs=stubs)
    rank_mod = import_fixture_module(workdir / "src/rank.py", f"m4_c11_rank_{tag}", stubs=stubs)
    cfg = yaml.safe_load((workdir / "configs/exp14.yaml").read_text(encoding="utf-8"))
    return utils_mod, graph_mod, trim_mod, rank_mod, cfg


def _run_variant(workdir: Path, tag: str) -> dict[str, Any]:
    utils_mod, graph_mod, trim_mod, rank_mod, cfg = _load_c11_modules(workdir, tag)
    n = int(cfg["data"]["n"])
    eps = float(cfg["data"]["eps"])
    outlier_shift = float(cfg["data"]["outlier"])
    alpha = float(cfg["trimming"]["alpha"])
    horizon = 1500
    n_outliers = int(eps * n)

    per_seed = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        py_rng = random.Random(seed)

        # Synthetic temperature-like readings around 15 C +/- 3 C, corrupted on floor(eps*n) nodes
        data = rng.normal(loc=15.0, scale=3.0, size=n)
        true_trimmed_mean = float(trim_mean(data, alpha))
        corrupt_idx = rng.choice(n, size=n_outliers, replace=False)
        data[corrupt_idx] = data[corrupt_idx] + outlier_shift
        rng.shuffle(data)
        true_ranks = np.argsort(np.argsort(data))

        graph = graph_mod.generate_graph(n=n, type="Watts-Strogatz", seed=seed)
        connectivity = float(utils_mod.compute_connectivity(graph))
        edges = list(graph.edges())

        est_gorank = trim_mod.MeanEstimate(horizon, n, data, alpha, rank_mod.GoRankEstimate)
        est_base = trim_mod.MeanEstimate(horizon, n, data, alpha, rank_mod.ImprovedBaselineEstimate)

        max_prev_mutation = 0.0
        for t in range(1, horizon):
            i, j = py_rng.choice(edges)
            for est in (est_gorank, est_base):
                est.rank.update(t, i, j)
                prev_snapshot = est.historical_z[t - 1].copy()
                est.update_mean(t, i, j)
                mut = float(np.max(np.abs(est.historical_z[t - 1] - prev_snapshot)))
                if mut > max_prev_mutation:
                    max_prev_mutation = mut

        mse_gorank = float(np.mean((est_gorank.historical_z[-1] - true_trimmed_mean) ** 2))
        mae_gorank = float(np.mean(np.abs(est_gorank.historical_z[-1] - true_trimmed_mean)))
        mse_base = float(np.mean((est_base.historical_z[-1] - true_trimmed_mean) ** 2))
        mae_base = float(np.mean(np.abs(est_base.historical_z[-1] - true_trimmed_mean)))
        rank_mae = float(
            np.mean(np.abs(est_gorank.rank.historical_ranking[-1] * est_gorank.rank.weight - true_ranks / n))
        )

        per_seed.append(
            {
                "seed": seed,
                "n_sensors": n,
                "graph_connectivity": round(connectivity, 6),
                "gotrim_gorank_mse": round(mse_gorank, 6),
                "gotrim_gorank_mae": round(mae_gorank, 6),
                "gotrim_baseline_mse": round(mse_base, 6),
                "gotrim_baseline_mae": round(mae_base, 6),
                "gorank_rank_mae": round(rank_mae, 6),
                "prev_buffer_max_mutation": round(max_prev_mutation, 6),
            }
        )

    mut_vals = [r["prev_buffer_max_mutation"] for r in per_seed]
    return {
        "n_sensors": n,
        "per_seed": per_seed,
        "summary": {m: summarize_seeds([r[m] for r in per_seed]) for m in STOCHASTIC_METRICS},
        "prev_buffer_mutation_summary": {
            "deterministic_invariant": True,
            "mean": round(float(np.mean(mut_vals)), 6),
            "min": round(float(np.min(mut_vals)), 6),
            "max": round(float(np.max(mut_vals)), 6),
            "note": "Deterministic state-mutation diagnostic; kept separate from MSE/MAE inference without significance markers.",
        },
    }


def _paired_deltas(variant_res: dict[str, Any], orig_res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in STOCHASTIC_METRICS:
        deltas = [
            float(v_row[m]) - float(o_row[m])
            for v_row, o_row in zip(variant_res["per_seed"], orig_res["per_seed"])
        ]
        out[m] = summarize_seeds(deltas)
    return out


def run_counterfactual(write_output: bool = True) -> dict[str, Any]:
    patch_text = (CASE_DIR / "fix.patch").read_text(encoding="utf-8")
    file_patches = _split_patch_by_file(patch_text)
    assert set(file_patches.keys()) == {"src/graph.py", "configs/exp14.yaml", "src/trim.py"}

    variant_specs = {
        "original": ("async", 0.4, 100, []),
        "sync_only": ("sync", 0.4, 100, [file_patches["src/trim.py"]]),
        "config_only": ("async", 0.2, 105, [file_patches["src/graph.py"], file_patches["configs/exp14.yaml"]]),
        "full": ("sync", 0.2, 105, [patch_text]),
    }

    variants: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for name, (update_mode, ws_p, n_val, patches) in variant_specs.items():
            workdir = tmp_path / name
            shutil.copytree(ORIG_FIXTURES, workdir)
            shutil.copy2(RANK_FIXTURE_SRC, workdir / "src/rank.py")
            for p_txt in patches:
                apply_unified_patch(workdir, p_txt)
            res = _run_variant(workdir, name)
            res["spec"] = {"update_mode": update_mode, "ws_p": ws_p, "n_sensors": n_val}
            variants[name] = res

    orig_res = variants["original"]
    paired_deltas = {
        name: _paired_deltas(variants[name], orig_res)
        for name in ("sync_only", "config_only", "full")
    }
    mutation_diag = {
        name: variants[name]["prev_buffer_mutation_summary"]
        for name in ("original", "sync_only", "config_only", "full")
    }

    result = {
        "case_id": "C-11",
        "seeds": SEEDS,
        "config": {"horizon": 1500, "graph": "Watts-Strogatz", "k": 4, "eps": 0.1, "alpha": 0.2},
        "variants": variants,
        "paired_deltas_vs_original": paired_deltas,
        "prev_buffer_mutation_diagnostic": mutation_diag,
        "original": variants["original"],
        "patched": variants["full"],
    }
    if write_output:
        (CASE_DIR / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    run_counterfactual(write_output=True)
