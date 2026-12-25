"""Shared deterministic verification harness for the CPU witness tests."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


def verify_fixture_manifest(case_dir: Path) -> dict[str, Any]:
    """Verify every vendored file listed in fixtures/MANIFEST.json matches its SHA-256 hash."""
    fixtures_dir = case_dir / "fixtures"
    manifest_path = fixtures_dir / "MANIFEST.json"
    assert manifest_path.is_file(), f"Missing manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    assert files, f"Empty file list in {manifest_path}"
    for entry in files:
        target = fixtures_dir / entry["path"]
        assert target.is_file(), f"Missing vendored fixture: {target}"
        raw = target.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == entry["sha256"], (
            f"SHA-256 mismatch for {target}: expected {entry['sha256']}, got {digest}"
        )
        assert len(raw) == entry["bytes"], (
            f"Byte-size mismatch for {target}: expected {entry['bytes']}, got {len(raw)}"
        )
    return manifest


def _assert_close(expected: Any, observed: Any, path: str, rtol: float, atol: float) -> None:
    if isinstance(expected, bool) or isinstance(observed, bool):
        assert type(expected) is type(observed) and expected == observed, (
            f"{path}: expected {expected!r}, got {observed!r}"
        )
        return
    if isinstance(expected, int) and isinstance(observed, int):
        assert expected == observed, f"{path}: expected {expected}, got {observed}"
        return
    if isinstance(expected, (int, float)) and isinstance(observed, (int, float)):
        if math.isnan(float(expected)):
            assert math.isnan(float(observed)), f"{path}: expected NaN, got {observed}"
        else:
            assert math.isclose(float(observed), float(expected), rel_tol=rtol, abs_tol=atol), (
                f"{path}: expected {expected}, got {observed} (rtol={rtol}, atol={atol})"
            )
        return
    if isinstance(expected, dict):
        assert isinstance(observed, dict), f"{path}: expected dict, got {type(observed)}"
        assert set(expected.keys()) == set(observed.keys()), (
            f"{path}: keys differ expected={sorted(expected.keys())} vs observed={sorted(observed.keys())}"
        )
        for key in expected:
            _assert_close(expected[key], observed[key], f"{path}.{key}", rtol, atol)
        return
    if isinstance(expected, list):
        assert isinstance(observed, list), f"{path}: expected list, got {type(observed)}"
        assert len(expected) == len(observed), f"{path}: len {len(expected)} != {len(observed)}"
        for idx, (exp_item, obs_item) in enumerate(zip(expected, observed)):
            _assert_close(exp_item, obs_item, f"{path}[{idx}]", rtol, atol)
        return
    assert expected == observed, f"{path}: expected {expected!r}, got {observed!r}"


def assert_witness_output(
    case_dir: Path,
    observed: dict[str, Any],
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> None:
    """Compare observed witness output against witness_output.json (or update when requested)."""
    out_path = case_dir / "witness_output.json"
    if os.environ.get("UPDATE_WITNESS_JSON") == "1":
        out_path.write_text(json.dumps(observed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return
    assert out_path.is_file(), f"Missing {out_path}; run with UPDATE_WITNESS_JSON=1 to record"
    expected = json.loads(out_path.read_text(encoding="utf-8"))
    _assert_close(expected, observed, case_dir.name, rtol=rtol, atol=atol)


@contextmanager
def temporary_sys_state(
    extra_paths: list[Path] | None = None,
    stubs: dict[str, Any] | None = None,
) -> Iterator[None]:
    """Temporarily prepend sys.path entries and install lightweight module stubs."""
    orig_path = list(sys.path)
    saved_modules: dict[str, Any] = {}
    missing_modules: list[str] = []
    if extra_paths:
        for p in reversed(extra_paths):
            sp = str(p)
            if sp not in sys.path:
                sys.path.insert(0, sp)
    if stubs:
        for name, mod in stubs.items():
            if name in sys.modules:
                saved_modules[name] = sys.modules[name]
            else:
                missing_modules.append(name)
            sys.modules[name] = mod
    try:
        yield
    finally:
        sys.path[:] = orig_path
        if stubs:
            for name in missing_modules:
                sys.modules.pop(name, None)
            for name, mod in saved_modules.items():
                sys.modules[name] = mod


def import_fixture_module(
    fixture_path: Path,
    module_name: str,
    stubs: dict[str, Any] | None = None,
    extra_paths: list[Path] | None = None,
) -> Any:
    """Import a vendored Python file via importlib with clean sys.modules restoration."""
    assert fixture_path.is_file(), f"Missing module file: {fixture_path}"
    prev_target = sys.modules.get(module_name)
    try:
        with temporary_sys_state(extra_paths=extra_paths, stubs=stubs):
            spec = importlib.util.spec_from_file_location(module_name, str(fixture_path))
            assert spec is not None and spec.loader is not None, f"Failed spec load for {fixture_path}"
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            return module
    finally:
        if prev_target is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = prev_target
