"""Paired CPU counterfactual runner for C-13 (Universal Circuits null rewiring)."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch  # noqa: F401  # import before temporary uc.* stubs

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "witnesses"))
sys.path.insert(0, str(REPO_ROOT / "counterfactuals"))

from _harness import import_fixture_module  # noqa: E402
from _patch import apply_unified_patch, summarize_seeds  # noqa: E402

CASE_DIR = Path(__file__).resolve().parent
ORIG_FIXTURES = REPO_ROOT / "witnesses/C-13/fixtures"
SEEDS = list(range(10))
DENSITIES = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0]


class _WildStub(ModuleType):
    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


def _load_c13_module(workdir: Path) -> Any:
    stubs = {
        name: _WildStub(name)
        for name in [
            "uc",
            "uc.circuits",
            "uc.circuits.class_circuits",
            "uc.circuits.graph",
            "uc.clt",
            "uc.clt.adapter",
            "uc.clt.training",
            "uc.data",
            "uc.data.datasets",
            "uc.paths",
            "uc.registry",
        ]
    }
    return import_fixture_module(
        workdir / "experiments/edge_and_path_agreement.py",
        f"m4_c13_ep_{workdir.name}",
        stubs=stubs,
    )


def _sweep_variant(ep_mod: Any) -> dict[str, Any]:
    features_per_layer = 12
    by_layer = {0: list(range(features_per_layer)), 1: list(range(features_per_layer)), 2: list(range(features_per_layer))}
    S = {(l, f) for l in (0, 1, 2) for f in range(features_per_layer)}
    logit_srcs = {(2, f) for f in range(features_per_layer)}
    all_stratum_edges = {
        sl: [(sl, sf, sl + 1, tf) for sf in range(features_per_layer) for tf in range(features_per_layer)]
        for sl in (0, 1)
    }

    density_results = []
    for rho in DENSITIES:
        per_seed = []
        edges_per_stratum = max(1, int(round(rho * features_per_layer * features_per_layer)))
        for seed in SEEDS:
            rng_graph = np.random.default_rng(1000 * int(round(rho * 100)) + seed)
            obs_edges = set()
            for sl in (0, 1):
                pool = all_stratum_edges[sl]
                chosen_idx = rng_graph.choice(len(pool), size=edges_per_stratum, replace=False)
                for idx in chosen_idx:
                    obs_edges.add(pool[int(idx)])

            # Identical matched graphs (J_obs = 1.000) to isolate null distortion J_null(rho) and ratio = J_obs / J_null
            j_obs_edge = float(ep_mod._jaccard(obs_edges, obs_edges))
            rng_e = np.random.default_rng(seed)
            null_edge_jaccards = [
                float(ep_mod._jaccard(obs_edges, ep_mod.shared_node_rewire(list(obs_edges), by_layer, by_layer, rng_e)))
                for _ in range(10)
            ]
            j_null_edge = float(np.mean(null_edge_jaccards))

            rng_p = np.random.default_rng(seed)
            path_row = ep_mod._image_path_stats(obs_edges, logit_srcs, obs_edges, logit_srcs, S, rng=rng_p, n_null=10)
            j_null_path = float(path_row["null_jaccard"])

            per_seed.append(
                {
                    "seed": seed,
                    "j_obs_edge": round(j_obs_edge, 6),
                    "j_null_edge": round(j_null_edge, 6),
                    "edge_ratio": round(j_obs_edge / max(j_null_edge, 1e-9), 6),
                    "j_null_path": round(j_null_path, 6),
                    "path_ratio": round(1.0 / max(j_null_path, 1e-9), 6),
                }
            )

        density_results.append(
            {
                "rho": rho,
                "edges_per_stratum": edges_per_stratum,
                "per_seed": per_seed,
                "summary": {
                    "j_null_edge": summarize_seeds([r["j_null_edge"] for r in per_seed]),
                    "edge_ratio": summarize_seeds([r["edge_ratio"] for r in per_seed]),
                    "j_null_path": summarize_seeds([r["j_null_path"] for r in per_seed]),
                    "path_ratio": summarize_seeds([r["path_ratio"] for r in per_seed]),
                },
            }
        )
    return {"densities": density_results}


def run_counterfactual(write_output: bool = True) -> dict[str, Any]:
    patch_text = (CASE_DIR / "fix.patch").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        orig_dir = tmp_path / "original"
        patch_dir = tmp_path / "patched"
        shutil.copytree(ORIG_FIXTURES, orig_dir)
        shutil.copytree(ORIG_FIXTURES, patch_dir)
        apply_unified_patch(patch_dir, patch_text)

        ep_orig = _load_c13_module(orig_dir)
        ep_patch = _load_c13_module(patch_dir)
        orig_res = _sweep_variant(ep_orig)
        patch_res = _sweep_variant(ep_patch)

    sweep_comparison = []
    for orig_row, patch_row in zip(orig_res["densities"], patch_res["densities"]):
        e_orig = orig_row["summary"]["j_null_edge"]["mean"]
        e_patch = patch_row["summary"]["j_null_edge"]["mean"]
        p_orig = orig_row["summary"]["j_null_path"]["mean"]
        p_patch = patch_row["summary"]["j_null_path"]["mean"]
        r_e_orig = orig_row["summary"]["edge_ratio"]["mean"]
        r_e_patch = patch_row["summary"]["edge_ratio"]["mean"]
        r_p_orig = orig_row["summary"]["path_ratio"]["mean"]
        r_p_patch = patch_row["summary"]["path_ratio"]["mean"]
        sweep_comparison.append(
            {
                "rho": orig_row["rho"],
                "edge_null_original": e_orig,
                "edge_null_patched": e_patch,
                "edge_ratio_original": r_e_orig,
                "edge_ratio_patched": r_e_patch,
                "edge_ratio_inflation": round(r_e_orig / r_e_patch, 4),
                "path_null_original": p_orig,
                "path_null_patched": p_patch,
                "path_ratio_original": r_p_orig,
                "path_ratio_patched": r_p_patch,
                "path_ratio_inflation": round(r_p_orig / r_p_patch, 4),
            }
        )

    result = {
        "case_id": "C-13",
        "seeds": SEEDS,
        "densities": DENSITIES,
        "config": {"layers": 3, "features_per_layer": 12, "n_null": 10},
        "sweep_comparison": sweep_comparison,
        "original": orig_res,
        "patched": patch_res,
    }
    if write_output:
        (CASE_DIR / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    run_counterfactual(write_output=True)
