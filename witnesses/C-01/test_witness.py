"""Deterministic CPU witness test for C-01 (TAMI)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


def test_c01_tami_witness() -> None:
    verify_fixture_manifest(CASE_DIR)
    torch.manual_seed(0)

    modules = import_fixture_module(
        FIXTURES / "models/modules.py",
        "c01_models_modules",
        stubs={"dill": ModuleType("dill")},
    )

    # F1: TRCMemory lacks reload_memory_bank called in train_link_prediction.py:371
    trc_memory = modules.TRCMemory(dim=8, device="cpu")
    has_reload = hasattr(trc_memory, "reload_memory_bank")
    assert not has_reload
    raised_attr_err = False
    try:
        trc_memory.reload_memory_bank({})
    except AttributeError:
        raised_attr_err = True
    assert raised_attr_err

    # Verify AST call exists in train_link_prediction.py
    train_src = (FIXTURES / "train_link_prediction.py").read_text(encoding="utf-8")
    calls_reload_in_train = "historical_interaction_memory.reload_memory_bank" in train_src
    assert calls_reload_in_train

    # F2: Directed (u, v) tuple key misses reverse (v, u) query on undirected edges
    dec = modules.HistoricalDecoder(input_dim1=8, input_dim2=8, hidden_dim=8, output_dim=8, device="cpu")
    src = torch.ones((1, 8))
    dst = torch.full((1, 8), 2.0)
    dec(src_ids=[1], dst_ids=[2], src_emb=src, dst_emb=dst, update_memories=True)
    mem_uv = dec.historical_interaction_memory.get_memories([(1, 2)])[0]
    mem_vu = dec.historical_interaction_memory.get_memories([(2, 1)])[0]
    uv_norm = float(mem_uv.norm().item())
    vu_norm = float(mem_vu.norm().item())
    assert uv_norm > 0.0
    assert vu_norm == 0.0

    # F3: evaluate_link_prediction.py uncomments pre-test val_data + new_node_val_data evaluation
    # (commented out in train_link_prediction.py:423-444) guarded to non-node-memory models (TRC decoder edge memory).
    eval_src = (FIXTURES / "evaluate_link_prediction.py").read_text(encoding="utf-8")
    assert "if args.model_name not in ['JODIE', 'DyRep', 'TGN']:" in eval_src
    assert "evaluate_data=val_data" in eval_src and "evaluate_data=new_node_val_data" in eval_src

    # F4: load_configs.py omits Table 3 component ablation flags
    cfg_tree = ast.parse((FIXTURES / "utils/load_configs.py").read_text(encoding="utf-8"))
    arg_flags = [
        elt.value
        for node in ast.walk(cfg_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        for elt in node.args
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value.startswith("--")
    ]
    has_lha_or_lte_toggle = any("lha" in f.lower() or "lte" in f.lower() for f in arg_flags)
    assert not has_lha_or_lte_toggle

    observed = {
        "has_reload_memory_bank": has_reload,
        "raised_attribute_error": raised_attr_err,
        "calls_reload_in_train": calls_reload_in_train,
        "uv_memory_norm": round(uv_norm, 6),
        "vu_memory_norm": round(vu_norm, 6),
        "has_lha_or_lte_toggle": has_lha_or_lte_toggle,
    }
    assert_witness_output(CASE_DIR, observed)
