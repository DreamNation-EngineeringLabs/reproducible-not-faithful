"""Deterministic CPU witness test for C-18 (TTPL)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


@dataclass
class _DummyFunction:
    name: str
    score: float

    def __str__(self) -> str:
        return self.name


def test_c18_ttpl_witness() -> None:
    verify_fixture_manifest(CASE_DIR)

    # Build minimal stub hierarchy for relative import `from ...base import *`
    pkg_root = ModuleType("llm4ad")
    pkg_method = ModuleType("llm4ad.method")
    pkg_eoh = ModuleType("llm4ad.method.eoh")
    pkg_base = ModuleType("llm4ad.base")
    pkg_base.Function = _DummyFunction  # type: ignore[attr-defined]
    pkg_base.__all__ = ["Function"]  # type: ignore[attr-defined]

    stubs = {
        "llm4ad": pkg_root,
        "llm4ad.method": pkg_method,
        "llm4ad.method.eoh": pkg_eoh,
        "llm4ad.base": pkg_base,
    }

    pop_mod = import_fixture_module(
        FIXTURES / "TTPL/llm4ad/method/eoh/population.py",
        "llm4ad.method.eoh.population",
        stubs=stubs,
    )

    def _capture_selection_probs(pop_size: int) -> np.ndarray:
        funcs = [_DummyFunction(f"f{i}", float(pop_size - i)) for i in range(pop_size)]
        pop = pop_mod.Population(pop_size=pop_size, pop=funcs)
        captured: list[np.ndarray] = []
        orig_choice = np.random.choice

        def _spy_choice(seq, p=None, **kwargs):
            captured.append(np.asarray(p, dtype=np.float64))
            return seq[0]

        np.random.choice = _spy_choice  # type: ignore[assignment]
        try:
            pop.selection()
        finally:
            np.random.choice = orig_choice  # type: ignore[assignment]
        assert len(captured) == 1
        return captured[0]

    def _paper_eq2_probs(n: int) -> np.ndarray:
        ranks = np.arange(1, n + 1, dtype=np.float64)
        w = 1.0 / (2.0 ** ranks)
        return w / w.sum()

    # Check N=15 (run_TTPL.py default pop_size) and N=10
    p_code_15 = _capture_selection_probs(15)
    p_eq2_15 = _paper_eq2_probs(15)
    ratio_code_15 = float(p_code_15[0] / p_code_15[-1])
    ratio_eq2_15 = float(p_eq2_15[0] / p_eq2_15[-1])
    l1_dist_15 = float(np.abs(p_code_15 - p_eq2_15).sum())

    p_code_10 = _capture_selection_probs(10)
    p_eq2_10 = _paper_eq2_probs(10)
    ratio_code_10 = float(p_code_10[0] / p_code_10[-1])
    ratio_eq2_10 = float(p_eq2_10[0] / p_eq2_10[-1])
    l1_dist_10 = float(np.abs(p_code_10 - p_eq2_10).sum())

    assert abs(ratio_code_15 - 29.0 / 15.0) < 1e-9
    assert abs(ratio_eq2_15 - 16384.0) < 1e-6
    assert l1_dist_15 > 1.0

    # Verify documented README entrypoint configures EoH with pop_size = 15
    run_src = (FIXTURES / "TTPL/llm4ad/run_TTPL.py").read_text(encoding="utf-8")
    readme_src = (FIXTURES / "TTPL/README.md").read_text(encoding="utf-8")
    assert "python llm4ad/run_TTPL.py" in readme_src
    assert '"name": "EoH"' in run_src and '"pop_size": 15' in run_src

    # Positive check: MVDF_POMO generates 8 distinct dihedral geometric views matching Eq. (3)
    tsp_mod = import_fixture_module(
        FIXTURES / "TTPL/lehd/TSP/TSPModel.py",
        "c18_tsp_model",
    )
    coords = torch.tensor(
        [
            [[0.1, 0.2], [0.3, 0.7], [0.8, 0.4], [0.2, 0.9], [0.6, 0.1]],
            [[0.05, 0.15], [0.4, 0.85], [0.9, 0.25], [0.55, 0.65], [0.25, 0.45]],
        ],
        dtype=torch.float32,
    )
    views = tsp_mod.MVDF_POMO(coords)
    assert list(views.shape) == [16, 5, 2]
    unique_views = {tuple(views[v, 0].flatten().tolist()) for v in range(0, 16, 2)}
    assert len(unique_views) == 8

    observed = {
        "pop_size_in_run_ttpl": 15,
        "code_p_rank1_n15": round(float(p_code_15[0]), 6),
        "paper_eq2_p_rank1_n15": round(float(p_eq2_15[0]), 6),
        "code_top_bottom_ratio_n15": round(ratio_code_15, 6),
        "paper_eq2_top_bottom_ratio_n15": round(ratio_eq2_15, 1),
        "l1_distance_n15": round(l1_dist_15, 6),
        "code_top_bottom_ratio_n10": round(ratio_code_10, 6),
        "paper_eq2_top_bottom_ratio_n10": round(ratio_eq2_10, 1),
        "l1_distance_n10": round(l1_dist_10, 6),
        "mvdf_output_batch_multiplier": int(views.shape[0] // coords.shape[0]),
        "mvdf_distinct_views": len(unique_views),
    }
    assert_witness_output(CASE_DIR, observed)
