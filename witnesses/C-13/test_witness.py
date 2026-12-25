"""Deterministic CPU witness test for C-13 (Universal Circuits)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


class _WildStub(ModuleType):
    def __getattr__(self, name: str):
        return lambda *a, **k: None


def test_c13_universal_circuits_witness() -> None:
    verify_fixture_manifest(CASE_DIR)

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
    ep_mod = import_fixture_module(
        FIXTURES / "experiments/edge_and_path_agreement.py",
        "c13_edge_path",
        stubs=stubs,
    )

    # F1: Saturated complete bipartite 3-layer shared-feature DAG (4 features/layer).
    # Exact per-layer-count-preserving rewiring of a complete DAG must equal the same DAG -> Jaccard = 1.000.
    # shared_node_rewire and _image_path_stats sample with replacement into set(), collapsing saturated null Jaccards.
    by_layer = {0: [0, 1, 2, 3], 1: [0, 1, 2, 3], 2: [0, 1, 2, 3]}
    full_edges = set()
    for sl in (0, 1):
        tl = sl + 1
        for sf in by_layer[sl]:
            for tf in by_layer[tl]:
                full_edges.add((sl, sf, tl, tf))
    S = {(l, f) for l in (0, 1, 2) for f in (0, 1, 2, 3)}
    logit_srcs = {(2, f) for f in (0, 1, 2, 3)}

    edge_jaccards = []
    path_jaccards = []
    for seed in range(10):
        rng_e = np.random.default_rng(seed)
        reb_edges = ep_mod.shared_node_rewire(list(full_edges), by_layer, by_layer, rng_e)
        edge_jaccards.append(float(ep_mod._jaccard(full_edges, reb_edges)))

        rng_p = np.random.default_rng(seed)
        path_row = ep_mod._image_path_stats(full_edges, logit_srcs, full_edges, logit_srcs, S, rng=rng_p, n_null=10)
        path_jaccards.append(float(path_row["null_jaccard"]))

    mean_sat_edge_null = float(np.mean(edge_jaccards))
    mean_sat_path_null = float(np.mean(path_jaccards))
    assert mean_sat_edge_null < 0.75
    assert mean_sat_path_null < 0.60

    # Exact simple-graph without-replacement rewiring preserves per-layer edge count (= all 16 edges -> Jaccard 1.000)
    rng_exact = np.random.default_rng(0)
    all_pairs = [(sl, sf, sl + 1, tf) for sl in (0, 1) for sf in by_layer[sl] for tf in by_layer[sl + 1]]
    exact_reb = {all_pairs[i] for i in rng_exact.choice(len(all_pairs), size=len(full_edges), replace=False)}
    exact_jaccard = float(ep_mod._jaccard(full_edges, exact_reb))
    assert exact_jaccard == 1.0

    # F2: scripts/finetune_head.py passes test_features, test_labels as validation set into train_head
    head_src = (FIXTURES / "scripts/finetune_head.py").read_text(encoding="utf-8")
    passes_test_as_val = "train_head(\n        train_features, train_labels,\n        test_features, test_labels," in head_src
    assert passes_test_as_val

    # F3: Table 7 ImageNet-100 Intersection/Full ratios: 5-model mean omits SigLIP (31%)
    table7_imagenet100_ratios = [99.0, 95.0, 91.0, 88.0, 78.0, 31.0]
    five_model_mean = float(np.mean(table7_imagenet100_ratios[:5]))
    six_model_mean = float(np.mean(table7_imagenet100_ratios))
    assert abs(five_model_mean - 90.2) < 1e-6
    assert abs(six_model_mean - 80.333333) < 1e-4

    observed = {
        "saturated_exact_null_jaccard": exact_jaccard,
        "mean_saturated_edge_null_jaccard_10seeds": round(mean_sat_edge_null, 4),
        "mean_saturated_path_null_jaccard_10seeds": round(mean_sat_path_null, 4),
        "finetune_head_selects_on_test_split": passes_test_as_val,
        "table7_five_model_mean_pct": round(five_model_mean, 1),
        "table7_six_model_mean_pct": round(six_model_mean, 1),
    }
    assert_witness_output(CASE_DIR, observed)
