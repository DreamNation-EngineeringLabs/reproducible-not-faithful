"""Master runner for offline zero-GPU CPU counterfactuals (C-10, C-11 4-way, C-13)."""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from typing import Any

CF_DIR = Path(__file__).resolve().parent


def _load_runner(case_id: str):
    path = CF_DIR / case_id / "run_counterfactual.py"
    spec = importlib.util.spec_from_file_location(f"m4_{case_id.replace('-', '_')}_runner", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_summary(write_outputs: bool = True) -> dict[str, Any]:
    t0 = time.monotonic()
    c10 = _load_runner("C-10").run_counterfactual(write_output=write_outputs)
    c11 = _load_runner("C-11").run_counterfactual(write_output=write_outputs)
    c13 = _load_runner("C-13").run_counterfactual(write_output=write_outputs)
    elapsed_s = round(time.monotonic() - t0, 3)

    c08_path = CF_DIR / "C-08" / "results.json"
    c08_entry: dict[str, Any] = {
        "case_id": "C-08",
        "status": "pending_m4_4_gpu_run",
        "execution_environment": "external_1_gpu_outside_cpu_docker",
    }
    if c08_path.is_file():
        c08 = json.loads(c08_path.read_text(encoding="utf-8"))
        c08_entry = {
            "case_id": "C-08",
            "status": "completed_external_1gpu",
            "execution_environment": "external_1_gpu_outside_cpu_docker",
            "commit_sha": c08["commit_sha"],
            "env_id": c08["env_id"],
            "tasks": c08["tasks"],
            "seeds": c08["seeds"],
            "total_timesteps_per_task": c08["total_timesteps_per_task"],
            "pool_size": c08["pool_size"],
            "eval_episodes_per_task": c08["eval_episodes_per_task"],
            "gpu_name": c08["hardware"]["gpu_name"],
            "gpu_vram_mb": c08["hardware"]["gpu_vram_mb"],
            "torch_version": c08["hardware"]["torch_version"],
            "runtime": c08["runtime"],
            "original_fused_param_fraction": c08["variants"]["original"]["fused_param_fraction"],
            "patched_fused_param_fraction": c08["variants"]["patched"]["fused_param_fraction"],
            "original_summary": c08["variants"]["original"]["summary"],
            "patched_summary": c08["variants"]["patched"]["summary"],
            "paired_delta_patched_minus_original": c08["paired_delta_patched_minus_original"],
        }

    c14_path = CF_DIR / "C-14" / "results.json"
    c14_entry: dict[str, Any] = {
        "case_id": "C-14",
        "status": "pending_external_gpu_run",
        "execution_environment": "external_1_gpu_outside_cpu_docker",
    }
    if c14_path.is_file():
        c14 = json.loads(c14_path.read_text(encoding="utf-8"))
        c14_entry = {
            "case_id": "C-14",
            "status": "completed_external_1gpu",
            "execution_environment": "external_1_gpu_outside_cpu_docker",
            "commit_sha": c14["commit_sha"],
            "benchmark": c14["benchmark"],
            "seeds": c14["seeds"],
            "gpu_name": c14["hardware"]["gpu_name"],
            "gpu_vram_mb": c14["hardware"]["gpu_vram_mb"],
            "jax_version": c14["hardware"]["jax_version"],
            "runtime": c14["runtime"],
            "variant_summaries": {k: v["summary"] for k, v in c14["variants"].items()},
            "paired_contrasts": c14["paired_contrasts"],
        }

    summary = {
        "scope_note": (
            "Illustrative zero-GPU CPU counterfactuals ($0 GPU spend) on 3 verified original-author CPU-tractable cases "
            "(C-10, C-11 4-way ablation, C-13), plus 2 completed external 1-GPU Major counterfactuals verified separately "
            "outside this offline CPU-only Docker suite: C-08 (Tesla T4, 0.8427 GPU-h, 3-seed smoke check) and C-14 "
            "(NVIDIA L4, 7.9790 GPU-h, full 5-seed Copy-Paste 2x2 factorial)."
        ),
        "active_cpu_counterfactual_cases": ["C-10", "C-11", "C-13"],
        "gpu_major_counterfactual_cases": [c08_entry, c14_entry],
        "gpu_spend_usd": 0.0,
        "elapsed_seconds": elapsed_s,
        "cases": {
            "C-10": {
                "title": "BenchPred / PCAPred (chained fancy-indexing CV mask fix via np.ix_)",
                "seeds": c10["seeds"],
                "config": c10["config"],
                "original": c10["original"]["summary"],
                "patched": c10["patched"]["summary"],
                "original_cv_diagnostics": c10["original"]["cv_diagnostics"],
                "patched_cv_diagnostics": c10["patched"]["cv_diagnostics"],
                "paired_delta_patched_minus_original": c10["paired_delta_patched_minus_original"],
            },
            "C-11": {
                "title": "RobustGossip / GoTrim (4-way factorial ablation: Original, Sync-only, Config-only, Full)",
                "seeds": c11["seeds"],
                "variants": {
                    k: {
                        "spec": v["spec"],
                        "summary": v["summary"],
                    }
                    for k, v in c11["variants"].items()
                },
                "paired_deltas_vs_original": c11["paired_deltas_vs_original"],
                "prev_buffer_mutation_diagnostic": c11["prev_buffer_mutation_diagnostic"],
                "original": c11["original"]["summary"],
                "patched": c11["patched"]["summary"],
            },
            "C-13": {
                "title": "Universal Circuits (without-replacement null rewiring across density sweep rho)",
                "seeds": c13["seeds"],
                "densities": c13["densities"],
                "sweep_comparison": c13["sweep_comparison"],
            },
        },
    }
    if write_outputs:
        (CF_DIR / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = build_summary(write_outputs=True)
    print(json.dumps({"elapsed_seconds": summary["elapsed_seconds"], "cases": sorted(summary["cases"].keys())}))
