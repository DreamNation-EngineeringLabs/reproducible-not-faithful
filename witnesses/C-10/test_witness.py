"""Deterministic CPU witness test for C-10 (BenchPred / AIPW)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import (
    assert_witness_output,
    import_fixture_module,
    temporary_sys_state,
    verify_fixture_manifest,
)

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


class _ClosedFormRidge:
    """Exact closed-form Ridge regression with intercept matching sklearn.linear_model.Ridge."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> _ClosedFormRidge:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        x_mean = x_arr.mean(axis=0)
        y_mean = y_arr.mean(axis=0)
        x_c = x_arr - x_mean
        y_c = y_arr - y_mean
        gram = x_c.T @ x_c + self.alpha * np.eye(x_c.shape[1], dtype=np.float64)
        coef = np.linalg.solve(gram, x_c.T @ y_c)
        self.coef_ = coef
        self.intercept_ = y_mean - x_mean @ coef
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        x_arr = np.asarray(x, dtype=np.float64)
        return x_arr @ self.coef_ + self.intercept_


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
    linear_mod = ModuleType("sklearn.linear_model")
    linear_mod.Ridge = _ClosedFormRidge  # type: ignore[attr-defined]
    linear_mod.RidgeCV = _ClosedFormRidge  # type: ignore[attr-defined]
    decomp_mod = ModuleType("sklearn.decomposition")
    decomp_mod.PCA = _SimplePCA  # type: ignore[attr-defined]
    impute_mod = ModuleType("sklearn.impute")
    impute_mod.SimpleImputer = _MeanImputer  # type: ignore[attr-defined]
    sklearn_mod.linear_model = linear_mod  # type: ignore[attr-defined]
    sklearn_mod.decomposition = decomp_mod  # type: ignore[attr-defined]
    sklearn_mod.impute = impute_mod  # type: ignore[attr-defined]

    return {
        "joblib": joblib_mod,
        "sklearn": sklearn_mod,
        "sklearn.linear_model": linear_mod,
        "sklearn.decomposition": decomp_mod,
        "sklearn.impute": impute_mod,
    }


def _extract_split_branch(source: str) -> str:
    """Extract the exact process_run model_split_method dispatch block from main.py."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "process_run":
            for stmt in node.body:
                if isinstance(stmt, ast.If):
                    return ast.unparse(stmt)
    raise AssertionError("Could not find model_split_method branch in main.py")


def test_c10_benchpred_witness() -> None:
    verify_fixture_manifest(CASE_DIR)

    stubs = _make_stubs()
    benchpred_pkg = ModuleType("benchpred")
    benchpred_pkg.__path__ = [str(FIXTURES / "benchpred")]  # type: ignore[attr-defined]
    base_mod = import_fixture_module(
        FIXTURES / "benchpred/base.py",
        "benchpred.base",
        stubs={**stubs, "benchpred": benchpred_pkg},
    )
    benchpred_pkg.base = base_mod  # type: ignore[attr-defined]
    full_stubs = {**stubs, "benchpred": benchpred_pkg, "benchpred.base": base_mod}

    aipw_mod = import_fixture_module(
        FIXTURES / "benchpred/aipw.py",
        "benchpred.aipw",
        stubs=full_stubs,
    )
    random_mod = import_fixture_module(
        FIXTURES / "benchpred/random.py",
        "benchpred.random",
        stubs=full_stubs,
    )
    pca_mod = import_fixture_module(
        FIXTURES / "benchpred/pca.py",
        "benchpred.pca",
        stubs=full_stubs,
    )

    # Correlated binary (num_models=40, num_data=200) matrix: 30 source + 10 target
    rng = np.random.default_rng(1234)
    item_difficulty = rng.normal(0.0, 1.2, size=(1, 200))
    model_ability = np.linspace(-1.0, 1.0, 40)[:, None]
    probs = 1.0 / (1.0 + np.exp(-(model_ability - item_difficulty)))
    full_scores = (rng.uniform(size=(40, 200)) < probs).astype(np.float64)

    source_scores = full_scores[:30]
    target_scores = full_scores[30:]
    true_acc = target_scores.mean(axis=1)

    coreset_size = 20
    aipw = aipw_mod.AIPWPred().fit(source_scores, coreset_size=coreset_size, seed=42)
    coreset = aipw.get_coreset()
    pred_aipw = aipw.predict(target_scores[:, coreset])

    # Literal Eq. (3) verification with paper notation N_paper = total items, n = coreset size
    rest_indices = np.array([i for i in range(source_scores.shape[1]) if i not in coreset])
    n_paper = len(coreset)
    big_n_paper = source_scores.shape[1]
    eq3_preds = []
    for i in range(target_scores.shape[0]):
        x_tr = source_scores[:, coreset].T
        y_tr = target_scores[i, coreset]
        x_te = source_scores[:, rest_indices].T
        rgs = _ClosedFormRidge(alpha=10).fit(x_tr, y_tr.reshape(-1, 1))
        s_hat_c = rgs.predict(x_tr).squeeze()
        s_hat_rest = rgs.predict(x_te).squeeze()
        denom = 1.0 + n_paper / (big_n_paper - n_paper)
        eq3_val = y_tr.mean() + (s_hat_rest.mean() - s_hat_c.mean()) / denom
        eq3_preds.append(eq3_val)
    eq3_preds_arr = np.asarray(eq3_preds, dtype=np.float64)
    max_abs_err_vs_eq3 = float(np.max(np.abs(pred_aipw - eq3_preds_arr)))
    assert max_abs_err_vs_eq3 < 1e-12

    rand_m = random_mod.RandomSampling().fit(source_scores, coreset_size=coreset_size, seed=42)
    pred_rand = rand_m.predict(target_scores[:, rand_m.get_coreset()])
    aipw_gap = float(np.abs(pred_aipw - true_acc).mean())
    rand_gap = float(np.abs(pred_rand - true_acc).mean())
    assert aipw_gap < rand_gap

    # Default CLI split flag check (bypassed via explicit --model_split_method flag)
    main_src = (FIXTURES / "main.py").read_text(encoding="utf-8")
    readme_src = (FIXTURES / "README.md").read_text(encoding="utf-8")
    quick_start_lines = [ln for ln in readme_src.splitlines() if "python main.py" in ln]
    assert quick_start_lines
    quickstart_omits_split = all("--model_split_method" not in ln for ln in quick_start_lines)
    assert quickstart_omits_split
    assert '"model_split_method": "random"' in main_src

    split_src = _extract_split_branch(main_src)

    def _run_split(method_name: str) -> tuple[list[int], list[int]]:
        cfg = type("_Cfg", (), {"model_split_method": method_name})()
        ns: dict[str, object] = {"config": cfg, "num_model": 40, "full_scores": full_scores, "np": np}
        with temporary_sys_state():
            np.random.seed(0)
            exec(compile(split_src, "main.py", "exec"), ns)
        return list(ns["source_models"]), list(ns["target_models"])  # type: ignore[arg-type]

    default_raises_not_implemented = False
    with pytest.raises(NotImplementedError):
        _run_split("random")
    default_raises_not_implemented = True

    interp_src, interp_tgt = _run_split("interpolation")
    assert len(interp_src) == 30 and len(interp_tgt) == 10
    assert set(interp_src).isdisjoint(interp_tgt)

    extrap_src, extrap_tgt = _run_split("extrapolation")
    assert len(extrap_src) == 20 and len(extrap_tgt) == 12
    assert set(extrap_src).isdisjoint(extrap_tgt)
    model_means = full_scores.mean(axis=1)
    assert float(model_means[extrap_src].max()) <= float(model_means[extrap_tgt].min())

    # F3: benchpred/pca.py:59 chained fancy-indexing copy bug leaves 0 NaNs & locks n_comp=2
    rng_pca = np.random.default_rng(7)
    u_mat, _ = np.linalg.qr(rng_pca.normal(size=(40, 10)))
    v_mat, _ = np.linalg.qr(rng_pca.normal(size=(100, 10)))
    sing = np.linspace(5.0, 2.0, 10)
    rank10 = (u_mat * sing) @ v_mat.T + rng_pca.uniform(0.2, 0.8, size=(1, 100))

    seen_nans: list[int] = []
    orig_impute = pca_mod.PCAPred.pca_impute

    def _spy_impute(matrix, n_comp, max_iter, tol):
        seen_nans.append(int(np.isnan(matrix).sum()))
        return orig_impute(matrix, n_comp, max_iter, tol)

    pca_mod.PCAPred.pca_impute = staticmethod(_spy_impute)  # type: ignore[assignment]
    try:
        pca_est = pca_mod.PCAPred().fit(rank10, coreset_size=20, seed=42)
    finally:
        pca_mod.PCAPred.pca_impute = staticmethod(orig_impute)  # type: ignore[assignment]

    pca_code_nan_count = seen_nans[0]
    pca_code_selected_n_comp = int(pca_est.n_comp)
    assert pca_code_nan_count == 0
    assert pca_code_selected_n_comp == 2

    # Minimal spec-faithful fix using np.ix_ on the exact same split & matrix
    np.random.seed(42)
    coreset_pca = np.random.permutation(100)[:20]
    order_pca = np.random.permutation(40)
    val_models = order_pca[int(40 * 0.75) :]
    not_selected = np.array([i for i in range(100) if i not in coreset_pca])
    fixed_masked = rank10.copy()
    fixed_masked[np.ix_(val_models, not_selected)] = np.nan
    pca_fixed_nan_count = int(np.isnan(fixed_masked).sum())
    assert pca_fixed_nan_count == 800
    best_fixed_k, best_fixed_gap = None, 1e9
    for k_cand in [2, 5, 10, 20]:
        filled = orig_impute(fixed_masked, k_cand, 100, 1e-4)
        gap_k = float(np.fabs(filled[val_models].mean(1) - rank10[val_models].mean(1)).mean())
        if gap_k < best_fixed_gap:
            best_fixed_gap = gap_k
            best_fixed_k = k_cand
    assert best_fixed_k is not None and best_fixed_k != 2

    observed = {
        "aipw_max_abs_err_vs_eq3": round(max_abs_err_vs_eq3, 12),
        "aipw_mean_gap_synthetic": round(aipw_gap, 6),
        "random_sampling_mean_gap_synthetic": round(rand_gap, 6),
        "default_random_split_raises_not_implemented": default_raises_not_implemented,
        "readme_quickstart_omits_model_split_method": quickstart_omits_split,
        "interpolation_source_target_counts": [len(interp_src), len(interp_tgt)],
        "extrapolation_source_target_counts": [len(extrap_src), len(extrap_tgt)],
        "pca_code_nan_count_in_cv": pca_code_nan_count,
        "pca_code_selected_n_comp": pca_code_selected_n_comp,
        "pca_fixed_nan_count_in_cv": pca_fixed_nan_count,
        "pca_fixed_selected_n_comp": int(best_fixed_k),
    }
    assert_witness_output(CASE_DIR, observed)
