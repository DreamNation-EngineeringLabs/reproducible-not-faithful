"""Shared unified-diff patching and seed summary statistics for the counterfactuals."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def apply_unified_patch(base_dir: Path, patch_text: str) -> list[Path]:
    """Apply a standard unified diff strictly verified against original context lines."""
    lines = patch_text.splitlines(keepends=True)
    idx = 0
    modified: list[Path] = []

    while idx < len(lines):
        line = lines[idx]
        if not line.startswith("--- "):
            idx += 1
            continue
        assert idx + 1 < len(lines) and lines[idx + 1].startswith("+++ "), "Malformed unified diff header"
        old_raw = lines[idx][4:].strip().split("\t")[0]
        new_raw = lines[idx + 1][4:].strip().split("\t")[0]
        rel = new_raw[2:] if new_raw.startswith("b/") else new_raw
        if rel == "/dev/null":
            rel = old_raw[2:] if old_raw.startswith("a/") else old_raw
        target = base_dir / rel
        assert target.is_file(), f"Patch target does not exist: {target}"

        orig_text = target.read_text(encoding="utf-8")
        orig_lines = orig_text.splitlines(keepends=True)
        out_lines: list[str] = []
        cursor = 0
        idx += 2

        while idx < len(lines) and not lines[idx].startswith("--- "):
            hdr = lines[idx]
            if not hdr.startswith("@@ "):
                idx += 1
                continue
            m = _HUNK_RE.match(hdr)
            assert m is not None, f"Invalid hunk header: {hdr!r}"
            old_start = int(m.group(1))
            old_idx = max(0, old_start - 1)
            assert old_idx >= cursor, f"Overlapping hunk in {rel} at line {old_start}"
            out_lines.extend(orig_lines[cursor:old_idx])
            cursor = old_idx
            idx += 1

            while idx < len(lines) and not lines[idx].startswith(("@@ ", "--- ")):
                hline = lines[idx]
                if hline.startswith("\\ No newline at end of file"):
                    idx += 1
                    continue
                tag, body = hline[0], hline[1:]
                if tag == " ":
                    assert cursor < len(orig_lines) and orig_lines[cursor] == body, (
                        f"Context mismatch in {rel} at line {cursor + 1}: "
                        f"expected {body!r}, got {orig_lines[cursor] if cursor < len(orig_lines) else 'EOF'!r}"
                    )
                    out_lines.append(orig_lines[cursor])
                    cursor += 1
                elif tag == "-":
                    assert cursor < len(orig_lines) and orig_lines[cursor] == body, (
                        f"Delete mismatch in {rel} at line {cursor + 1}: "
                        f"expected {body!r}, got {orig_lines[cursor] if cursor < len(orig_lines) else 'EOF'!r}"
                    )
                    cursor += 1
                elif tag == "+":
                    out_lines.append(body)
                else:
                    raise ValueError(f"Unexpected diff line prefix {tag!r} in {rel}")
                idx += 1

        out_lines.extend(orig_lines[cursor:])
        target.write_text("".join(out_lines), encoding="utf-8")
        modified.append(target)

    assert modified, "No files patched by diff"
    return modified


def summarize_seeds(values: list[float]) -> dict[str, Any]:
    """Return n, mean, sample std (ddof=1), and exact Student-t 95% CI."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])
    mean = float(np.mean(arr))
    if n < 2:
        return {"n": n, "mean": round(mean, 6), "std": 0.0, "ci95_low": round(mean, 6), "ci95_high": round(mean, 6)}
    std = float(np.std(arr, ddof=1))
    se = std / math.sqrt(n)
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    half = t_crit * se
    return {
        "n": n,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "ci95_low": round(mean - half, 6),
        "ci95_high": round(mean + half, 6),
    }
