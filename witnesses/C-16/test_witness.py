"""Deterministic CPU witness test for C-16 (TA-DVFG)."""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


def test_c16_tadvfg_witness() -> None:
    verify_fixture_manifest(CASE_DIR)
    torch.manual_seed(0)

    # F1: experiments/alignment_references.py:1206 selects Useful-Only oracle via (item.val_acc, item.test_acc)
    align_src = (FIXTURES / "experiments/alignment_references.py").read_text(encoding="utf-8")
    uses_test_acc_in_sort = "key=lambda item: (item.val_acc, item.test_acc)" in align_src
    assert uses_test_acc_in_sort

    # Execute the exact lambda sort expression on a tied val_acc pair to verify test_acc breaks the tie
    c1 = SimpleNamespace(name="cand_low_test", val_acc=0.80, test_acc=0.71)
    c2 = SimpleNamespace(name="cand_high_test", val_acc=0.80, test_acc=0.79)
    chosen = sorted([c1, c2], key=lambda item: (item.val_acc, item.test_acc), reverse=True)[0]
    assert chosen.name == "cand_high_test"

    # F2: main experiment/ta_dvfg_hgb_reliability.py sets _active_adaptive_score="graph_val" for TA-DVFG ("adaptive"),
    # causing cached_edge_utility to fall through to u^comp (Eq. S14) instead of App. C.2 u^pair
    ta_mod = import_fixture_module(
        FIXTURES / "main experiment/ta_dvfg_hgb_reliability.py",
        "c16_ta_dvfg",
        stubs={"pandas": ModuleType("pandas")},
    )
    active_score_tadvfg = ta_mod.active_adaptive_score_for_method("adaptive", "graph_val")
    assert active_score_tadvfg == "graph_val"

    # Build deterministic 5-party probability predictions and validation labels
    gen = torch.Generator().manual_seed(0)
    y_val = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
    probs_val = [torch.softmax(torch.randn((8, 2), generator=gen), dim=1) for _ in range(5)]

    base_kw = dict(
        diversity_weight=0.0,
        pair_acc_weight=0.45,
        pair_gain_weight=0.20,
        reliability_weight=0.25,
        corrective_weight=0.30,
        both_wrong_weight=0.20,
        disagreement_weight=0.05,
        validation_evaluator="standard",
        active_party_id=0,
    )
    args_graph_val = argparse.Namespace(_active_adaptive_score="graph_val", **base_kw)
    args_pair = argparse.Namespace(_active_adaptive_score="pair", **base_kw)

    rel = [0.6] * 5
    u_graph_val = ta_mod.cached_edge_utility(probs_val, y_val, rel, args_graph_val)
    u_pair = ta_mod.cached_edge_utility(probs_val, y_val, rel, args_pair)
    max_utility_diff = float(np.max(np.abs(u_graph_val - u_pair)))
    assert max_utility_diff > 0.01

    observed = {
        "uses_test_acc_in_useful_best_sort": uses_test_acc_in_sort,
        "tie_break_winner_on_equal_val": chosen.name,
        "active_adaptive_score_for_tadvfg": active_score_tadvfg,
        "u_graph_val_01": round(float(u_graph_val[0, 1]), 6),
        "u_pair_01": round(float(u_pair[0, 1]), 6),
        "max_abs_diff_u_comp_vs_u_pair": round(max_utility_diff, 6),
    }
    assert_witness_output(CASE_DIR, observed)
