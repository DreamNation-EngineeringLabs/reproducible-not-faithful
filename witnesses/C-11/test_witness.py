"""Deterministic CPU witness test for C-11 (RobustGossip / GoTrim)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import networkx as nx
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


class _DummyRank:
    name = "MockRank"
    weight = 1.0

    def __init__(self, horizon: int, n: int, data: np.ndarray) -> None:
        order = np.argsort(np.argsort(data))
        self.historical_ranking = np.tile(order, (horizon, 1)).astype(float)


def test_c11_robust_gossip_witness() -> None:
    verify_fixture_manifest(CASE_DIR)

    graph_mod = import_fixture_module(FIXTURES / "src/graph.py", "c11_graph")
    utils_mod = import_fixture_module(FIXTURES / "src/utils.py", "c11_utils")
    src_pkg = ModuleType("src")
    src_pkg.utils = utils_mod
    trim_mod = import_fixture_module(
        FIXTURES / "src/trim.py",
        "c11_trim",
        stubs={"src": src_pkg, "src.utils": utils_mod},
    )

    # F1: src/graph.py uses p = 0.4 vs Sec. 3.2 text p = 0.2.
    # At paper scale (n = 500, k = 4, seed = 42), p = 0.4 reproduces Sec. 3.2's reported c = 3.31e-4.
    g_code = graph_mod.generate_graph(500, type="Watts-Strogatz", seed=42)
    conn_code = float(utils_mod.compute_connectivity(g_code))
    g_paper_p02 = nx.watts_strogatz_graph(500, 4, 0.2, seed=42)
    conn_paper = float(utils_mod.compute_connectivity(g_paper_p02))
    assert "p = 0.4" in (FIXTURES / "src/graph.py").read_text(encoding="utf-8")
    assert abs(conn_code - 3.31e-4) < 1e-6
    assert conn_code > conn_paper

    # F2: configs/exp14.yaml carries unused template field data.n = 100
    # (overwritten at runtime by run_experiments.py:45-56 with len(data/graph_0.pkl) = 105).
    exp14 = yaml.safe_load((FIXTURES / "configs/exp14.yaml").read_text(encoding="utf-8"))
    exp14_n = int(exp14["data"]["n"])
    assert exp14_n == 100

    # F3: MeanEstimate.update_mean overwrites historical_z[t - 1] in-place (post-hoc logging only);
    # synchronous iterate historical_z[t] matches an immutable-buffer reference update identically.
    n = 10
    data = np.linspace(1.0, 10.0, n)
    est = trim_mod.MeanEstimate(horizon=4, n=n, data=data, alpha=0.1, rank_class=_DummyRank)
    est.historical_w[0] = np.ones(n)
    est.historical_z[0] = data.copy()
    z0_before = est.historical_z[0].copy()

    # Compute immutable-buffer synchronous reference for t = 1, (i, j) = (0, 1)
    w1 = n * utils_mod.wn(n, est.weight * est.rank.historical_ranking[1] + 1, 0.1)
    delta = w1 - est.historical_w[0]
    z_sync = z0_before + delta * data
    z1_ref = z_sync.copy()
    z1_ref[0] = (z_sync[0] + z_sync[1]) / 2
    z1_ref[1] = (z_sync[0] + z_sync[1]) / 2

    est.update_mean(t=1, i=0, j=1)
    z0_after = est.historical_z[0].copy()
    z0_mutated_in_place = not np.allclose(z0_before, z0_after)
    z1_matches_sync_ref = bool(np.allclose(est.historical_z[1], z1_ref))
    assert z0_mutated_in_place
    assert z1_matches_sync_ref

    observed = {
        "watts_strogatz_n500_p04_connectivity": round(conn_code, 6),
        "watts_strogatz_n500_p02_connectivity": round(conn_paper, 6),
        "exp14_yaml_unused_template_data_n": exp14_n,
        "historical_z_t_minus_1_mutated_in_place": z0_mutated_in_place,
        "historical_z_t_matches_sync_reference": z1_matches_sync_ref,
        "historical_z0_max_in_place_shift": round(float(np.max(np.abs(z0_after - z0_before))), 6),
    }
    assert_witness_output(CASE_DIR, observed)
