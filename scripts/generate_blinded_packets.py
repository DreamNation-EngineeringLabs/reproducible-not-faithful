"""Generate double-blind adjudication packets, blank rating sheet, and primary-audit baseline CSV."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COHORT_PATH = ROOT / "data/cohort_n20.json"
WITNESSES_DIR = ROOT / "witnesses"
OUT_PACKETS_DIR = ROOT / "adjudication/blinded_packets"
TEMPLATE_CSV = ROOT / "adjudication/rating_sheet_template.csv"
S1B_TEMPLATE_CSV = ROOT / "adjudication/rating_sheet_s1b_template.csv"
S1B_CASES = ["C-10", "C-17", "C-18", "C-19", "C-20"]
PRIMARY_CSV = ROOT / "adjudication/ratings_primary_audit.csv"

FWD_MAP = {
    "major_violation": "Major",
    "moderate_drift": "Moderate",
    "minor_drift": "Minor",
    "conforming": "Conforming",
}
BARRIER_MAP = {
    "none": "None",
    "cache_or_scorer": "Cache/Scorer",
    "script_crash": "Script Crash",
    "retrain_or_data": "Retrain/Data",
}

BLINDING_FORBIDDEN_RE = re.compile(
    r"Major Forward|Moderate Forward|Minor Configuration|Minor Forward|minor_drift|Conforming Forward|Conforming Analytical|"
    r"borderline_major|Boundary Pattern|Borderline(?:-Major| Conservative)|"
    r"Replay Barrier:|Reverse Manuscript Drift|Reverse-drift note|"
    r"Criterion M[1-3]|\(Mode [A-D]\)|graded[^.\n]*Moderate|primary grade|"
    r"Operational Pre-Status|CLASSIFICATION_START|CLASSIFICATION_END",
    re.IGNORECASE,
)


def blind_evidence_markdown(case_id: str, raw_md: str, witness_json_text: str) -> str:
    # 1. Remove Classification block and Operational Pre-Status anchor
    txt = re.sub(
        r"\n<!-- CLASSIFICATION_START -->.*?<!-- CLASSIFICATION_END -->\n?",
        "\n",
        raw_md,
        flags=re.S,
    )
    txt = re.sub(r"^- \*\*Operational Pre-Status:\*\*.*\n", "", txt, flags=re.M)

    # 2. Strip Replay Barrier verdict prefix in Section 5(c) while retaining objective asset/budget text
    txt = re.sub(
        r"- \*\*Replay Barrier: `[^`]+`(?:\s*\([^)]*\))?\.\*\* ",
        "- **Asset & Budget Context:** ",
        txt,
    )

    # 3. Neutralize inline severity/classification labels outside the classification block
    replacements = [
        ("Reverse Manuscript Drift Check", "Equation-vs-Code Consistency Check"),
        ("Valid Code for Reverse Manuscript Drift", "Mathematical Form Implemented in Code"),
        ("Reverse Manuscript Drift", "Equation-vs-Code Divergence"),
        ("*Reverse Drift:*", "*Equation-vs-Code Observation:*"),
        ("Reverse-drift note:", "Equation-vs-Code note:"),
        ("Conforming Forward Code", "Matches audited specifications"),
        ("Conforming Analytical Profiler", "Analytical Profiler"),
        ("forward code is conforming", "forward code matches audited expressions"),
        (
            "1. **Mathematical / Framework Equivalence:** Scaling the squared Hellinger $f(t)$ by `0.5` is a standard comparison-preserving convention that keeps all local-vs-global ordering invariants intact (`36/36` Laplace trials won cleanly), so it qualifies for the benign constant-factor exclusion in `CODEBOOK.md` Section 2. The `_quadpack` `TypeError` is a SciPy `>= 1.14` API incompatibility crash on 1-element array returns from `_density_packed`, scored strictly under Dimension 3 (`Script Crash`) rather than Dimension 1. Only the shipped CLI default `scale = 2.0` vs. Appendix E.7 $b = 1$ remains as a forward discrepancy, placing `C-12` in `Minor Configuration Drift`.",
            "1. **Mathematical / Framework Equivalence:** Scaling the squared Hellinger $f(t)$ by `0.5` preserves local-vs-global ordering invariants (`36/36` Laplace trials won cleanly). The `_quadpack` `TypeError` is a SciPy `>= 1.14` API incompatibility crash on 1-element array returns from `_density_packed`. The shipped CLI default sets `scale = 2.0` versus Appendix E.7 $b = 1$.",
        ),
        (
            "4. **Ambiguous-Provenance Training Defect Rationale:** Because the shipped SBM pretrained checkpoint (`results/ULOT/trained_model/*_tem=3_*.pt`) records `match.a = 3.30` (distinct from the pinned code's hardcoded `10.0`) and `in_audit_replayed` succeeded via the released checkpoint/eval scripts, there is genuine ambiguity over whether the published Table/Figure weights were produced by this buggy `train` script or an earlier commit—placing `C-04` in `Moderate Forward Drift` under the ambiguous-provenance training defect rule in `CODEBOOK.md` Section 3.",
            "4. **Checkpoint-vs-Script Ambiguity Note:** The shipped SBM pretrained checkpoint (`results/ULOT/trained_model/*_tem=3_*.pt`) records `match.a = 3.30` (distinct from the pinned code's hardcoded `10.0`), leaving empirical ambiguity over whether the published Table/Figure weights were produced by this exact `train` loop or an earlier commit.",
        ),
        (
            "3. **Auxiliary / Diagnostic-Only Leakage Scope (`CODEBOOK.md` Section 3):** While reading `test_acc` in `alignment_references.py:1206` is a real audit-only leakage pattern, (i) it sits in an auxiliary `Useful-Only` oracle reference script excluded from deployable-baseline claims (p. 21: `\"The useful-only latent result is an oracle diagnostic and is excluded from deployable-baseline claims\"`), and (ii) it triggers only on exact `val_acc` ties, while the main `TA-DVFG` algorithm's own code (`F2`) exhibits non-leaking utility-ordering drift ($u^{\\mathrm{comp}}$ vs. $u^{\\mathrm{pair}}$). Accordingly, `C-16` receives **`Moderate Forward Drift`** under the auxiliary/diagnostic-only leakage rule in `CODEBOOK.md` Section 3.",
            "3. **Auxiliary-Reference vs. Primary-Method Scope Note:** Reading `item.test_acc` in `alignment_references.py:1206` occurs inside an auxiliary `Useful-Only` oracle diagnostic excluded from deployable-baseline claims (p. 21: `\"The useful-only latent result is an oracle diagnostic and is excluded from deployable-baseline claims\"`) and activates only on exact `val_acc` ties, whereas the primary `TA-DVFG` algorithm's topology selector (`F2`) differs in candidate edge utility ordering ($u^{\\mathrm{comp}}$ vs. $u^{\\mathrm{pair}}$) without reading test labels.",
        ),
        ("None (`Matches audited specifications` — ", "None observed in audited forward paths ("),
        ("so `C-14`'s Major grade is anchored strictly on Criterion M1 (`F1` + `F3`) rather than M2.", "so the primary observations are `F1` and `F3` rather than test-set checkpoint selection."),
        ("reconciled conservatively to `Moderate Forward Drift`", "an upstream frozen linear-probe epoch-selection pattern"),
        (" (Criterion M2 boundary pattern B)", ""),
        (" (Criterion M1)", ""),
        (" (Criterion M2)", ""),
        (" (Criterion M3)", ""),
        (" (Mode A)", ""),
        (" — Criterion M1", ""),
        ("Criterion M1 remains anchored on `F1–F3`", "Note: `F1–F3` are the primary code observations"),
        ("— Dimension 3 `Script Crash`", "— operational crash observation"),
        ("scored strictly under Dimension 3 (`Script Crash`) rather than Dimension 1", "a runtime API crash separate from mathematical fidelity"),
        ("belongs strictly in **Dimension 3 (`Script Crash`)**, not Dimension 1", "is an operational runtime crash separate from mathematical fidelity"),
        ("graded `Moderate Forward Drift` (Protocol/Algorithmic Defect) rather than `Major`", "an active-path baseline cross-validation defect rather than a defect in the proposed `AIPW` estimator"),
        ("rather than a forward-fidelity breach (Dimension 1) or a substantive replay blocker (Dimension 3)", "rather than a mathematical discrepancy"),
        ("Conforming AIPW Implementation", "AIPW Implementation Matching Eq. (3)"),
        ("Conforming Split Logic", "Split Logic Matching Sec. 4.2/4.3"),
        (" (Dimension 1)", ""),
        (" (Dimension 3)", ""),
        ("is strictly non-equivalent to", "is distinct from"),
        (" (RECLAIM burned `17.1421` actual H100-h / `20.4125` wall-clock h across `4` runs, with only `2/4` reproduced)", ""),
        (" (RECLAIM evaluated the released ShapeNet checkpoint in `5.7017` actual H100-h / `18.1594` wall-clock h across `4` runs, with `2/4` reproduced.)", ""),
        (" (`1.6406` H100-h in RECLAIM; CPU for PCA/AIPW)", " (CPU for PCA/AIPW)"),
    ]
    for old, new in replacements:
        txt = txt.replace(old, new)

    # Catch any remaining parenthetical (Criterion ...) tags just in case
    txt = re.sub(r"\s*\(Criterion M[1-3][^)]*\)", "", txt)
    # Remove any remaining inline **Forward Code ...** prefix inside Section 5(a) bullets
    txt = re.sub(r"\*\*Forward Code \([^)]*\):\*\*\s*", "", txt)

    # Verify zero blinding leaks remain before saving
    m = BLINDING_FORBIDDEN_RE.search(txt)
    if m:
        raise AssertionError(f"{case_id}: blinding leak detected -> {m.group(0)!r}")

    # 4. Append verified deterministic CPU witness JSON
    txt = (
        txt.rstrip()
        + "\n\n## 6. Deterministic CPU Witness Output\n"
        + f"Verified offline against pinned fixture code in `witnesses/{case_id}/witness_output.json`:\n\n"
        + "```json\n"
        + witness_json_text.strip()
        + "\n```\n"
    )
    return txt


def main() -> None:
    cohort = json.loads(COHORT_PATH.read_text(encoding="utf-8"))["repositories"]
    OUT_PACKETS_DIR.mkdir(parents=True, exist_ok=True)

    header = [
        "case_id",
        "active_breach_confirmed",
        "forward_fidelity",
        "reverse_drift",
        "replay_barrier",
        "notes",
    ]
    template_rows: list[list[str]] = []
    primary_rows: list[list[str]] = []

    for rec in cohort:
        cid = rec["id"]
        ev_path = WITNESSES_DIR / cid / "evidence.md"
        w_path = WITNESSES_DIR / cid / "witness_output.json"
        blind_md = blind_evidence_markdown(
            cid,
            ev_path.read_text(encoding="utf-8"),
            w_path.read_text(encoding="utf-8"),
        )
        (OUT_PACKETS_DIR / f"{cid}.md").write_text(blind_md, encoding="utf-8")

        template_rows.append([cid, "", "", "", "", ""])
        fwd = FWD_MAP[rec["forward_fidelity"]]
        rev = "Yes" if rec["reverse_drift"] else "No"
        bar = BARRIER_MAP[rec["replay_barrier"]]
        breach = "Yes" if (fwd != "Conforming" or rev == "Yes") else "No"
        primary_rows.append([cid, breach, fwd, rev, bar, ""])

    with TEMPLATE_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(template_rows)

    with S1B_TEMPLATE_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[cid, "", "", "", "", ""] for cid in S1B_CASES])

    with PRIMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(primary_rows)

    print(f"Generated {len(cohort)} blinded packets in {OUT_PACKETS_DIR}")
    print(f"Wrote blank template CSV: {TEMPLATE_CSV}")
    print(f"Wrote blank S1b 5-row template CSV: {S1B_TEMPLATE_CSV}")
    print(f"Wrote primary audit baseline CSV: {PRIMARY_CSV}")


if __name__ == "__main__":
    main()
