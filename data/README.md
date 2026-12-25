# Data files

| File | One record is | Contents |
| :--- | :--- | :--- |
| `cohort_selection.csv` | a candidate repository (142 rows) | Stratum, venue, paper identifier, repository, the screening decision, and the reason for each of the 122 exclusions. |
| `cohort_n20.json` | an audited repository (20) | The pinned paper (arXiv version, PDF SHA-256 digest, page count), the pinned commit, RECLAIM's pre-run compute prediction and recorded totals for the repository, and the grades of the primary audit before reconciliation with the second rater. |
| `adjudicated_n20.json` | an audited repository (20) | The same records with the second rater's grades (`second_rater_ratings`) and the final grades after reconciliation. `summary_counts` holds the counts reported in the paper. Written by `scripts/compute_kappa.py`. |
| `reclaim_runs_s1.json` | a RECLAIM agent run (61) | An extract of the records that RECLAIM publishes for the 16 Stratum 1 repositories (RECLAIM commit `f5218d278829`): model, verdict, H100-hours, duration, tokens, and the notes of RECLAIM's auditor. |
| `reclaim_run_audit_61.json` | a RECLAIM agent run (61) | Our attribution: what the run executed, whether that code carries the graded discrepancy with and without the C-07 checkpoint-evaluation runs, and whether RECLAIM's auditor reported it. `summary` holds the totals reported in the paper. |
| `reclaim_crash_reconciliation.json` | a case (`C-01`, `C-02`, `C-12`) | How runs that RECLAIM labeled `reproduced` relate to a crash finding in the same repository. |
| `auditowl_overlap_s1.json` | a Stratum 1 repository (16) | The check that none of them is among the papers audited by AuditOwl (commit `0d57853e320e`, checked on 2026-12-21). |
| `docker_runtime_n20.json` | one recorded container run | Timing of the 28 checks, in total and per test. |

Grades are stored as `major_violation`, `moderate_drift`, `minor_drift`, and `conforming`, which the paper calls Major, Moderate, Minor, and Conforming. Replay barriers are stored as `script_crash`, `retrain_or_data`, `cache_or_scorer`, and `none`. `witnesses/CODEBOOK.md` defines each of them.

Some field values are working names from the audit. `stratum` gives the paper's split of Stratum 1 into GPU-side and CPU-side repositories. `stratum_group` in `reclaim_runs_s1.json` is a second split: `stratum_1b`, written `S1b` in the scripts and in the name of one rating-sheet template, marks the five cases that the second rater graded in the second of two waves (`C-10` and `C-17` to `C-20`), and `stratum_1a` marks the other eleven. `scripts/summarize_reclaim_telemetry.py` checks the run totals of each group. In `cohort_n20.json`, the `cohort`, `stratum_group`, and `audit_status` fields keep labels from earlier stages of the audit, and no script reads them.
