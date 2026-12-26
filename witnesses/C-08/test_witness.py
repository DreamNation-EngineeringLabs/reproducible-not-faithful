"""Deterministic CPU witness test for C-08 (CKA-RL)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import assert_witness_output, import_fixture_module, temporary_sys_state, verify_fixture_manifest

CASE_DIR = Path(__file__).resolve().parent
FIXTURES = CASE_DIR / "fixtures"


def _load_pkg_module(pkg_name: str, pkg_dir: Path, mod_name: str, stubs: dict[str, ModuleType]):
    pkg = ModuleType(pkg_name)
    pkg.__path__ = [str(pkg_dir)]
    all_stubs = {**stubs, pkg_name: pkg}
    # Preload sibling relative imports inside the package directory
    for pyf in sorted(pkg_dir.glob("*.py")):
        if pyf.stem == mod_name or pyf.stem == "__init__":
            continue
        sub_full = f"{pkg_name}.{pyf.stem}"
        with temporary_sys_state(stubs=all_stubs):
            spec = importlib.util.spec_from_file_location(sub_full, str(pyf))
            sub_mod = importlib.util.module_from_spec(spec)
            sub_mod.__package__ = pkg_name
            all_stubs[sub_full] = sub_mod
            spec.loader.exec_module(sub_mod)
    target = pkg_dir / f"{mod_name}.py"
    with temporary_sys_state(stubs=all_stubs):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.{mod_name}", str(target))
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = pkg_name
        sys.modules[f"{pkg_name}.{mod_name}"] = mod
        spec.loader.exec_module(mod)
        sys.modules.pop(f"{pkg_name}.{mod_name}", None)
        return mod


def test_c08_ckarl_witness() -> None:
    verify_fixture_manifest(CASE_DIR)
    torch.manual_seed(0)

    loguru_stub = ModuleType("loguru")
    loguru_stub.logger = SimpleNamespace(info=lambda *a, **k: None, debug=lambda *a, **k: None)
    stubs = {"loguru": loguru_stub}

    # F1 (context only since 2026-12-26; matches the paper's Appendix D): Atari CkaRlAgent defaults
    # fuse_encoder=False -> 1,684,128 / 1,949,862 (86.4%) unfused
    atari_mod = _load_pkg_module("c08_atari_models", FIXTURES / "experiments/atari/models", "cka_rl", stubs)
    envs = SimpleNamespace(single_action_space=SimpleNamespace(n=6))
    atari_agent = atari_mod.CkaRlAgent(envs=envs, base_dir=None, latest_dir=None)
    assert atari_agent.fuse_encoder is False
    enc_params = sum(p.numel() for p in atari_agent.network.parameters())
    act_params = sum(p.numel() for p in atari_agent.actor.parameters())
    atari_unfused_pct = 100.0 * enc_params / (enc_params + act_params)
    assert enc_params == 1684128 and act_params == 265734

    # F2: Meta-World CkaRlAgent defaults fuse_shared=False (97.4% unfused, fine-tuned instead) and raises
    # NotImplementedError if enabled
    mw_mod = _load_pkg_module("c08_mw_models", FIXTURES / "experiments/meta-world/models", "cka_rl", stubs)
    mw_agent = mw_mod.CkaRlAgent(obs_dim=39, act_dim=4, base_dir=None, latest_dir=None)
    assert mw_agent.fuse_shared is False
    shared_params = sum(p.numel() for p in mw_agent.fc.parameters())
    head_params = sum(p.numel() for p in mw_agent.fc_mean.parameters()) + sum(
        p.numel() for p in mw_agent.fc_logstd.parameters()
    )
    mw_unfused_pct = 100.0 * shared_params / (shared_params + head_params)
    assert shared_params == 76032 and head_params == 2056

    raised_not_impl = False
    try:
        mw_mod.CkaRlAgent(obs_dim=39, act_dim=4, base_dir=None, latest_dir=None, fuse_shared=True)
    except NotImplementedError:
        raised_not_impl = True
    assert raised_not_impl

    # F3: Meta-World run_experiments.py defaults --pool_size=20 on 20-task CW20, preventing |V| > K_max merging
    tasks_stub = ModuleType("tasks")
    tasks_stub.tasks = list(range(20))
    orig_argv = list(sys.argv)
    try:
        sys.argv = ["run_experiments.py", "--algorithm", "cka-rl", "--no-run"]
        run_exp = import_fixture_module(
            FIXTURES / "experiments/meta-world/run_experiments.py",
            "c08_run_experiments",
            stubs={"tasks": tasks_stub},
        )
        parsed = run_exp.args
    finally:
        sys.argv = orig_argv
    default_pool_size = int(parsed.pool_size)
    assert default_pool_size == 20
    # Across 20 CW20 tasks (task indices 0..19 -> at most 19 prior vectors), num_vectors > pool_size fires 0 times
    merges_triggered = sum(1 for task_idx in range(20) if task_idx > default_pool_size)
    assert merges_triggered == 0

    observed = {
        "atari_default_fuse_encoder": bool(atari_agent.fuse_encoder),
        "atari_encoder_params": enc_params,
        "atari_actor_params": act_params,
        "atari_unfused_pct": round(atari_unfused_pct, 2),
        "metaworld_default_fuse_shared": bool(mw_agent.fuse_shared),
        "metaworld_shared_params": shared_params,
        "metaworld_head_params": head_params,
        "metaworld_unfused_pct": round(mw_unfused_pct, 2),
        "metaworld_fuse_shared_raises_not_implemented": raised_not_impl,
        "cw20_default_pool_size": default_pool_size,
        "cw20_merges_triggered": merges_triggered,
    }
    assert_witness_output(CASE_DIR, observed)
