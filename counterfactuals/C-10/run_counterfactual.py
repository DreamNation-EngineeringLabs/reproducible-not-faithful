"""Paired 10-seed CPU counterfactual runner for C-10 (BenchPred / PCA CV mask bug)."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "witnesses"))
sys.path.insert(0, str(REPO_ROOT / "counterfactuals"))

from _harness import import_fixture_module  # noqa: E402
from _patch import apply_unified_patch, summarize_seeds  # noqa: E402

CASE_DIR = Path(__file__).resolve().parent
ORIG_FIXTURES = REPO_ROOT / "witnesses/C-10/fixtures"
SEEDS = list(range(10))


class _SimplePCA:
    """Exact centered SVD PCA matching sklearn.decomposition.PCA."""

    def __init__(self, n_components: int) -> None:
        self.n_components = int(n_components)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        self.mean_ = arr.mean(axis=0, keepdims=True)
        xc = arr - self.mean_
        u, s, vt = np.linalg.svd(xc, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self.components_ = vt[:k]
        return u[:, :k] * s[:k]

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None
        return z @ self.components_ + self.mean_


class _MeanImputer:
    """Exact column-mean NaN imputer matching sklearn.impute.SimpleImputer(strategy='mean')."""

    def __init__(self, strategy: str = "mean") -> None:
        assert strategy == "mean"

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64).copy()
        col_means = np.nanmean(arr, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        rows, cols = np.where(np.isnan(arr))
        arr[rows, cols] = col_means[cols]
        return arr


def _make_stubs() -> dict[str, ModuleType]:
    joblib_mod = ModuleType("joblib")
    joblib_mod.dump = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    joblib_mod.load = lambda *args, **kwargs: None  # type: ignore[attr-defined]

    sklearn_mod = ModuleType("sklearn")
    decomp_mod = ModuleType("sklearn.decomposition")
    decomp_mod.PCA = _SimplePCA  # type: ignore[attr-defined]
    impute_mod = ModuleType("sklearn.impute")
    impute_mod.SimpleImputer = _MeanImputer  # type: ignore[attr-defined]
    sklearn_mod.decomposition = decomp_mod  # type: ignore[attr-defined]
    sklearn_mod.impute = impute_mod  # type: ignore[attr-defined]

    return {
        "joblib": joblib_mod,
        "sklearn": sklearn_mod,
        "sklearn.decomposition": decomp_mod,
        "sklearn.impute": impute_mod,
    }


def _load_pca_module(workdir: Path, tag: str) -> Any:
    stubs = _make_stubs()
    pkg = ModuleType(f"m4_c10_pkg_{tag}")
    pkg.__path__ = [str(workdir / "benchpred")]  # type: ignore[attr-defined]
    base_mod = import_fixture_module(
        workdir / "benchpred/base.py",
        f"m4_c10_pkg_{tag}.base",
        stubs={**stubs, f"m4_c10_pkg_{tag}": pkg},
    )
    pkg.base = base_mod  # type: ignore[attr-defined]
    return import_fixture_module(
        workdir / "benchpred/pca.py",
        f"m4_c10_pkg_{tag}.pca",
        stubs={**stubs, f"m4_c10_pkg_{tag}": pkg, f"m4_c10_pkg_{tag}.base": base_mod},
    )


def _generate_rank10_matrix(seed: int, num_models: int = 60, num_items: int = 120) -> np.ndarray:
    """Deterministic rank-10 continuous benchmark score matrix clipped to [0, 1]."""
    rng = np.random.default_rng(1000 + seed)
    u_mat, _ = np.linalg.qr(rng.normal(size=(num_models, 10)))
    v_mat, _ = np.linalg.qr(rng.normal(size=(num_items, 10)))
    sing = np.linspace(5.0, 2.0, 10)
    raw = (u_mat * sing) @ v_mat.T
    baseline = rng.uniform(0.35, 0.65, size=(1, num_items))
    return np.clip(baseline + 0.35 * raw, 0.0, 1.0)


def _run_variant(workdir: Path, tag: str, coreset_size: int = 20) -> dict[str, Any]:
    pca_mod = _load_pca_module(workdir, tag)
    per_seed = []

    for seed in SEEDS:
        full_scores = _generate_rank10_matrix(seed)
        num_models = full_scores.shape[0]
        rng_split = np.random.default_rng(2000 + seed)
        perm = rng_split.permutation(num_models)
        num_target = int(0.25 * num_models)
        target_models = perm[:num_target]
        source_models = perm[num_target:]

        source_scores = full_scores[source_models]
        target_scores = full_scores[target_models]
        real_acc = target_scores.mean(axis=1)

        seen_nans: list[int] = []
        orig_impute = pca_mod.PCAPred.pca_impute

        def _spy_impute(matrix, n_comp, max_iter, tol):
            seen_nans.append(int(np.isnan(matrix).sum()))
            return orig_impute(matrix, n_comp, max_iter, tol)

        pca_mod.PCAPred.pca_impute = staticmethod(_spy_impute)  # type: ignore[assignment]
        try:
            est = pca_mod.PCAPred().fit(source_scores, coreset_size=coreset_size, seed=seed)
        finally:
            pca_mod.PCAPred.pca_impute = staticmethod(orig_impute)  # type: ignore[assignment]

        coreset = est.get_coreset()
        pred_acc = est.predict(target_scores[:, coreset])
        gap = float(np.abs(pred_acc - real_acc).mean())
        rmse = float(np.sqrt(np.mean((pred_acc - real_acc) ** 2)))

        per_seed.append(
            {
                "seed": seed,
                "cv_masked_nan_count": seen_nans[0],
                "selected_n_comp": int(est.n_comp),
                "target_estimation_gap": round(gap, 6),
                "target_rmse": round(rmse, 6),
            }
        )

    n_comp_counts: dict[str, int] = {}
    for row in per_seed:
        k = str(row["selected_n_comp"])
        n_comp_counts[k] = n_comp_counts.get(k, 0) + 1

    return {
        "per_seed": per_seed,
        "summary": {
            "target_estimation_gap": summarize_seeds([r["target_estimation_gap"] for r in per_seed]),
            "target_rmse": summarize_seeds([r["target_rmse"] for r in per_seed]),
        },
        "cv_diagnostics": {
            "deterministic_invariant": True,
            "cv_masked_nan_count_min": min(r["cv_masked_nan_count"] for r in per_seed),
            "cv_masked_nan_count_max": max(r["cv_masked_nan_count"] for r in per_seed),
            "selected_n_comp_counts": n_comp_counts,
        },
    }


def run_counterfactual(write_output: bool = True) -> dict[str, Any]:
    patch_text = (CASE_DIR / "fix.patch").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        orig_dir = tmp_path / "original"
        patch_dir = tmp_path / "patched"
        shutil.copytree(ORIG_FIXTURES, orig_dir)
        shutil.copytree(ORIG_FIXTURES, patch_dir)
        apply_unified_patch(patch_dir, patch_text)

        orig_res = _run_variant(orig_dir, "orig")
        patch_res = _run_variant(patch_dir, "patch")

    delta_gap = [
        float(p["target_estimation_gap"]) - float(o["target_estimation_gap"])
        for o, p in zip(orig_res["per_seed"], patch_res["per_seed"])
    ]
    delta_rmse = [
        float(p["target_rmse"]) - float(o["target_rmse"])
        for o, p in zip(orig_res["per_seed"], patch_res["per_seed"])
    ]

    result = {
        "case_id": "C-10",
        "seeds": SEEDS,
        "config": {
            "num_models": 60,
            "num_items": 120,
            "split": "interpolation_75_25",
            "coreset_size": 20,
            "planted_rank": 10,
            "cv_candidates": [2, 5, 10, 20],
        },
        "original": orig_res,
        "patched": patch_res,
        "paired_delta_patched_minus_original": {
            "target_estimation_gap": summarize_seeds(delta_gap),
            "target_rmse": summarize_seeds(delta_rmse),
        },
    }
    if write_output:
        (CASE_DIR / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    run_counterfactual(write_output=True)
