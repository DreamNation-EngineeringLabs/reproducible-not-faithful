# Independent Human Adjudication Instructions (`N = 20`)

Thank you for serving as an independent adjudicator on this specification-fidelity audit. Your task is to independently grade **20 machine learning repositories (`C-01`–`C-20`)** using the rubric in [`../witnesses/CODEBOOK.md`](../witnesses/CODEBOOK.md) and the blinded evidence packets in [`blinded_packets/`](blinded_packets/).

## Protocol & Independence Rules

1. **Read the Codebook First:** Review Sections 2–7 of `witnesses/CODEBOOK.md` carefully before opening any case packet. Pay close attention to:
   - **Active Execution-Path Rule, Innocent-Explanation Exclusions & Operational Runnability Orthogonality** (Section 2)
   - **4-Tier Forward Code Fidelity Rubric (`Major`, `Moderate`, `Minor`, `Conforming`)** (Section 3, including ambiguous-provenance training defects and auxiliary/diagnostic-only leakage folded into `Moderate`)
   - **1-Commodity-GPU, <= 2-Hour Bundled-Asset Precedence Order for Replay Barriers** (Section 5: `Script Crash` > `Retrain/Data` > `Cache/Scorer` > `None`)
2. **Grade From Blinded Evidence Only:** Each blinded packet (`adjudication/blinded_packets/C-XX.md`) contains:
   - Verbatim manuscript quotes, section/equation/table numbers, PDF page numbers, and SHA-256 hash
   - Pinned 40-char commit GitHub coordinates and source excerpts
   - Active execution-path trace
   - Innocent-explanation check
   - Deterministic CPU witness observations (`## 5` & `## 6`)
   If you wish to verify any line of code or PDF quote directly, use the pinned commit URL and arXiv PDF URL in the packet. Do **not** consult prior verdicts or discussion notes before submitting your CSV.
3. **One CSV Per Rater:** Copy [`rating_sheet_template.csv`](rating_sheet_template.csv) to `adjudication/ratings_rater_A.csv` (or `ratings_rater_B.csv`, etc.). Leave `case_id` unchanged (`C-01`..`C-20`). *(Note: rating was collected in two waves—first `C-01`..`C-16`, then the five newly locked cases `C-10, C-17..C-20` via `rating_sheet_s1b_template.csv`—and merged into `ratings_rater_a.csv`.)*

## Allowed Field Values

| Column | Required Values | Guidance |
| :--- | :--- | :--- |
| `active_breach_confirmed` | `Yes`, `No`, `Disputed` | `Yes` if at least one active-path discrepancy (forward code divergence or PDF equation-vs-code divergence) is confirmed after innocent-explanation filtering. |
| `forward_fidelity` | `Major`, `Moderate`, `Minor`, `Conforming` | Grade forward code fidelity per `CODEBOOK.md` Section 3. Do **not** count PDF equation typos (`reverse_drift`) or standalone script crashes (`replay_barrier`) as forward code errors. |
| `reverse_drift` | `Yes`, `No` | `Yes` if the printed PDF contains a verifiable algebraic/dimensional equation error while active repository code implements the valid operation (`CODEBOOK.md` Section 4). |
| `replay_barrier` | `None`, `Cache/Scorer`, `Script Crash`, `Retrain/Data` | Apply strict precedence from `CODEBOOK.md` Section 5 under the 1-GPU / 2-h / bundled-asset constraint. |
| `notes` | Free text (optional) | Any brief observations on edge cases or ambiguities. |

## Computing Agreement & Reconciling Disagreements

Once independent human CSV sheets are collected, the study coordinator runs:

```bash
python scripts/compute_kappa.py \
  --primary adjudication/ratings_primary_audit.csv \
  --rater "Rater A=adjudication/ratings_rater_A.csv" \
  --rater "Rater B=adjudication/ratings_rater_B.csv" \
  --out adjudication/kappa_report.json
```

For final post-reconciliation consensus, add `--write-adjudicated data/adjudicated_n20.json` (and optional `--reconciliation adjudication/reconciliation.json` if any tie/override notes are needed).
