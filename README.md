# Reproducible Is Not Faithful: Shift-Left CPU Checks Before GPU Replay

Code and data for the paper of the same title by Md Aakib Alam Ansari, Nitin Kishore Sai Samala, and Vineet Kumar.

A reproducibility check asks whether a paper's released code runs and regenerates the reported numbers. It does not ask whether that code implements the method the paper describes. We audited 20 repositories of accepted machine learning papers against their papers. For each one we pinned the paper and the commit, traced the code that the documented commands execute, and wrote a CPU test, called a witness, that demonstrates the discrepancy without a GPU.

![Two-Stage Shift-Left Verification. Stage 1 takes a pinned paper PDF and a pinned repository commit through four CPU steps: trace the active path, set aside differences with an innocent explanation, write witnesses in both directions, and classify the replay barrier. The forward grade then decides the action: halt and patch for Major, annotate for Moderate, and proceed to GPU replay otherwise.](figures/protocol_overview.png)

## Findings

- Seven of the 20 repositories have a Major discrepancy: the code that the paper's documented commands run breaks a core mechanism of the method, or compromises the split or scorer of its main evaluation. Eleven are Moderate, one is Minor, and one is Conforming.
- Four papers contain the reverse error, a printed equation that is wrong while the code is right.
- A `reproduced` verdict does not certify fidelity. Sixteen of the repositories come from the NeurIPS 2025 pool of the [RECLAIM](https://arxiv.org/abs/2609.28850) replay benchmark, which publishes 61 agent runs and 281 H100 GPU-hours of telemetry for them. Of the 37 runs that RECLAIM labeled `reproduced`, 15 to 17 executed code with a Moderate or Major discrepancy (7 to 8 with a Major one). Runs that executed a Major one used 19% to 27% of the GPU-hours. The ranges come from two borderline attribution choices, which the paper reports both ways.
- Whether a discrepancy changes a paper's reported results is a separate question, and we could rarely answer it. Fifteen repositories carry an obstacle to re-measuring a result after a fix on one GPU in two hours: a documented script crashes as shipped, the rerun needs long retraining, or assets were not released. In the one Major case where we ran a full multi-seed counterfactual (Echo Learning, on a synthetic task), the published result largely survives.
- Once written, the 20 witnesses run in 3.21 seconds on a CPU. Writing them took effort that we did not log.

![Stratum 1 compute by repository grade. RECLAIM spent 280.71 H100-hours on 61 runs across 16 repositories: 139.63 hours on the five repositories graded Major, 140.03 on the nine graded Moderate, and 1.05 on the two graded Minor or Conforming. Runs that executed a Major discrepancy used 53.26 to 76.65 hours. A side panel gives the grades of the four Stratum 2 repositories, which have no RECLAIM runs.](figures/reclaim_compute_by_grade.png)

## Run the checks

Docker is the only requirement.

```bash
git clone https://github.com/DreamNation-EngineeringLabs/reproducible-not-faithful.git
cd reproducible-not-faithful
docker build -t spec-fidelity-audit .
docker run --rm --network=none spec-fidelity-audit
```

The container has no network access and no GPU. It runs 29 `pytest` checks and ends with `29 passed`: the 20 witnesses, 5 tests of the counterfactual experiments, and 4 tests of the agreement tooling. Our recorded run took 12.17 seconds (`data/docker_runtime_n20.json`).

Without Docker, create a Python 3.12 environment, run the two `pip install` commands from the `Dockerfile` in the same order, and then run `bash scripts/run_all_witnesses.sh`. pip reports that PyTorch asks for a different SymPy version. The suite passes with the pinned one, and we ran it this way on macOS (Apple silicon) as well.

## The twenty cases

Each row links to the paper at its pinned arXiv version, the evidence file, the witness, and the audited code at its pinned commit. Every finding refers to one arXiv version of the paper and one commit of the repository, both recorded in the evidence file, and later versions may differ. We regard these discrepancies as ordinary engineering errors, and nothing here suggests misconduct. A grade describes what the code does and makes no claim about how far a paper's reported numbers would move, which is known only where a patched rerun exists. The repositories were selected by tractability and by hand, so the counts are not an estimate of how common such discrepancies are, and they do not imply that these teams make more errors than others.

Stratum 1: sixteen NeurIPS 2025 papers from the RECLAIM pool.

| Case | Main discrepancy on the active path | Grade | Misprinted equation | Replay barrier | Files |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `C-05`<br>[PhysioWave](https://arxiv.org/abs/2506.10351v1) | Test subjects' samples moved into training | Major |  | Retrain/Data | [evidence](witnesses/C-05/evidence.md), [witness](witnesses/C-05/test_witness.py), [code](https://github.com/ForeverBlue816/PhysioWave/tree/3c8711fc422e55cdc8f6ec290f1dcb02aa3974de) |
| `C-07`<br>[GeneFlow](https://arxiv.org/abs/2511.00119v1) | Sparsity penalty lands on a normalization gain | Major |  | Script Crash | [evidence](witnesses/C-07/evidence.md), [witness](witnesses/C-07/test_witness.py), [code](https://github.com/wangmengbo/GeneFlow/tree/77064e6bed3ae1c1e9cc50c53d86ce0674656fa0) |
| `C-08`<br>[CKA-RL](https://arxiv.org/abs/2510.19314v1) | Shared actor network excluded from adaptation | Major |  | Retrain/Data | [evidence](witnesses/C-08/evidence.md), [witness](witnesses/C-08/test_witness.py), [code](https://github.com/Fhujinwu/CKA-RL/tree/aa8817ace9f53120d5d205b9e4cafb3cdaa47803) |
| `C-17`<br>[LinearPatch](https://arxiv.org/abs/2505.24680v2) | Layer-selection similarity along the wrong axis | Major |  | Script Crash | [evidence](witnesses/C-17/evidence.md), [witness](witnesses/C-17/test_witness.py), [code](https://github.com/chenxinrui-tsinghua/LinearPatch/tree/d1274e8782676d13f1f006cae4405db5d0f96721) |
| `C-19`<br>[SharpZO](https://arxiv.org/abs/2506.20990v2) | Launcher bypasses the sparse zeroth-order step | Major |  | Retrain/Data | [evidence](witnesses/C-19/evidence.md), [witness](witnesses/C-19/test_witness.py), [code](https://github.com/yifanycc/sharpzo/tree/2f4c57115d4ca1116ac5abfc8f22e18c7f02705f) |
| `C-01`<br>[TAMI](https://arxiv.org/abs/2510.23577v1) | Memory updated twice on validation data | Moderate |  | Script Crash | [evidence](witnesses/C-01/evidence.md), [witness](witnesses/C-01/test_witness.py), [code](https://github.com/Alleinx/TAMI_temporal_graph/tree/b64bfa53731c623d6fa46e44ebb5aa8b09d90d1e) |
| `C-02`<br>[MIA](https://arxiv.org/abs/2505.24089v1) | RMIA term left unaveraged over shadow models | Moderate |  | Retrain/Data | [evidence](witnesses/C-02/evidence.md), [witness](witnesses/C-02/test_witness.py), [code](https://github.com/MarcusLassila/MIA-audit-GNN/tree/03d044b5785362280987c643c32e4243594f3a7f) |
| `C-03`<br>[CLAMP](https://arxiv.org/abs/2506.13717v1) | Unstated radius clamp and 3×3 stem | Moderate | Eq. 1 | Retrain/Data | [evidence](witnesses/C-03/evidence.md), [witness](witnesses/C-03/test_witness.py), [code](https://github.com/guanming-zhang/clamp/tree/4c6f3cffd30c6a0063af597a448c2c4b1af62ba2) |
| `C-04`<br>[ULOT](https://arxiv.org/abs/2506.12025v1) | Six node-embedding layers; paper states five | Moderate | Eq. 12 | None | [evidence](witnesses/C-04/evidence.md), [witness](witnesses/C-04/test_witness.py), [code](https://github.com/smazelet/ULOT/tree/2bd7f5bed4dd3cbaff07eb17f39630d094ec6a37) |
| `C-06`<br>[POCCO](https://arxiv.org/abs/2506.08898v1) | Auxiliary loss term commented out | Moderate |  | Script Crash | [evidence](witnesses/C-06/evidence.md), [witness](witnesses/C-06/test_witness.py), [code](https://github.com/mingfan321/POCCO/tree/79fa144be4383826a359b00c45dcbe0408ad2232) |
| `C-10`<br>[BenchPred](https://arxiv.org/abs/2506.07673v2) | NaN mask in PCA cross-validation has no effect | Moderate |  | None | [evidence](witnesses/C-10/evidence.md), [witness](witnesses/C-10/test_witness.py), [code](https://github.com/socialfoundations/benchmark-prediction/tree/5b7a23e32ee738c69b4c408cb9746429a7fd0043) |
| `C-11`<br>[RobustGossip](https://arxiv.org/abs/2505.17836v8) | Graph p=0.4 and n=100; stated 0.2 and 105 | Moderate |  | None | [evidence](witnesses/C-11/evidence.md), [witness](witnesses/C-11/test_witness.py), [code](https://github.com/anna-vanelst/robust-gossip/tree/474023f6335861fa254c77845dd02cc73be781ba) |
| `C-18`<br>[TTPL](https://arxiv.org/abs/2506.02392v3) | Harmonic parent selection; Eq. 2 is exponential | Moderate |  | Retrain/Data | [evidence](witnesses/C-18/evidence.md), [witness](witnesses/C-18/test_witness.py), [code](https://github.com/CIAM-Group/TTPL/tree/d9687fc310080a0dc67fe2a646440161d11ed025) |
| `C-20`<br>[AsymDSD](https://arxiv.org/abs/2506.21724v1) | Classification loss includes same-view pairs | Moderate |  | Retrain/Data | [evidence](witnesses/C-20/evidence.md), [witness](witnesses/C-20/test_witness.py), [code](https://github.com/remcofl/AsymDSD/tree/a3974451d2b2bc49ac0ff1efab628de3f6415742) |
| `C-12`<br>[PrivSampling](https://arxiv.org/abs/2510.09485v1) | Default Laplace scale 2.0; paper states b=1 | Minor |  | None | [evidence](witnesses/C-12/evidence.md), [witness](witnesses/C-12/test_witness.py), [code](https://github.com/hradghoukasian/private_sampling/tree/51748b906b9e2a589155242eb1796908f9ca236b) |
| `C-09`<br>[msf-CNN](https://arxiv.org/abs/2505.11483v3) | None in the code | Conforming | Eq. 14 | None | [evidence](witnesses/C-09/evidence.md), [witness](witnesses/C-09/test_witness.py), [code](https://github.com/TinyPART/msf-CNN/tree/fd74a7c8f5d8c33c534904c6bd754805e026d36a) |

Stratum 2: four papers from later venues, with no RECLAIM runs.

| Case | Main discrepancy on the active path | Grade | Misprinted equation | Replay barrier | Files |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `C-14`<br>[Echo Learning](https://arxiv.org/abs/2612.01652v1) (NeurIPS 2026) | Optimizer also trains an unlisted global scalar | Major |  | Retrain/Data | [evidence](witnesses/C-14/evidence.md), [witness](witnesses/C-14/test_witness.py), [code](https://github.com/asedauphin/echo_learning/tree/0d4b770c0f8b68df6d9821fc4ab7a3bff69e3bd2) |
| `C-15`<br>[GAFF-GS](https://arxiv.org/abs/2611.35287v1) (ECCV 2026 workshop) | Input views averaged into the novel-view score | Major | Eqs. 5-6 | Retrain/Data | [evidence](witnesses/C-15/evidence.md), [witness](witnesses/C-15/test_witness.py), [code](https://github.com/blancocd/GAFFGSUS/tree/48e053052f3faca2130b482f976653347af24891) |
| `C-13`<br>[UnivCircuits](https://arxiv.org/abs/2612.06811v1) (NeurIPS 2026) | Probe epoch selected on test features | Moderate |  | Retrain/Data | [evidence](witnesses/C-13/evidence.md), [witness](witnesses/C-13/test_witness.py), [code](https://github.com/yorkucvil/universalcircuits/tree/2fc37a6b1292c47df4ead80a0febdb5c667160de) |
| `C-16`<br>[TA-DVFG](https://arxiv.org/abs/2612.11455v1) (AAAI 2027) | Auxiliary oracle breaks ties on test accuracy | Moderate |  | Cache/Scorer | [evidence](witnesses/C-16/evidence.md), [witness](witnesses/C-16/test_witness.py), [code](https://github.com/yinkuanl/ta-dvfg/tree/bd8d780c9e678ff45e7a71bd074e4e5c3120cf07) |

The active path is the code reached from what the repository documents: README commands, launcher scripts, command-line defaults, and shipped configuration files. *Grade* is forward fidelity, how far that code departs from the paper. *Misprinted equation* marks reverse drift and names the equation. *Replay barrier* names the first obstacle to applying a minimal fix and re-measuring the affected result on one GPU within two hours, using only the code, checkpoints, and data the authors released: Script Crash (a documented script fails at the pinned commit), Retrain/Data (the rerun needs long training, unreleased checkpoints, or unbundled data), or Cache/Scorer (rescoring would take under a minute had predictions or renders been archived). The decision rules are in [`witnesses/CODEBOOK.md`](witnesses/CODEBOOK.md).

## How a case is documented and graded

```text
witnesses/C-07/
├── evidence.md           the paper's wording with page numbers, the pinned code with line ranges,
│                         the path from the documented command to that code, and the innocent
│                         explanations that were ruled out
├── fixtures/             the authors' source files, copied unchanged from the pinned commit
│   └── MANIFEST.json     repository, commit, and SHA-256 digest of every copied file
├── test_witness.py       the witness: imports those files, runs them on small synthetic inputs,
│                         and asserts the behavior at issue
└── witness_output.json   the values the witness measured
```

The GeneFlow case (`C-07`) shows the three parts, condensed from that folder. The paper states (Sec. 3.1):

> where λ = 0.001 is a regularization parameter and W<sub>1</sub> represents the weights of the first layer in the encoder, encouraging sparsity in gene utilization.

The code at the pinned commit:

```python
# rectified/rectified_train.py:331
l1_penalty = torch.sum(torch.abs(
    model.rna_encoder.encoder[0].weight)) * 0.001
# src/single_model.py:87-88 (first module appended)
if self.use_layer_norm:
    layers.append(nn.LayerNorm(prev_dim))
```

The witness:

```python
# enc: the authors' RNAEncoder with input_dim=8
# l1_penalty: the expression above, applied to enc
l1_penalty.backward()
assert isinstance(enc.encoder[0], nn.LayerNorm)
assert enc.encoder[0].weight.grad.abs().sum() > 0
assert w1.grad is None  # w1: first weight matrix
```

The penalty lands on a normalization layer and never reaches the matrix W<sub>1</sub> named in the paper.

A rater who took no part in the audit graded all 20 cases from blinded packets (`adjudication/blinded_packets/`), which hold the evidence with the primary grades removed. Before reconciliation the two sets of grades agreed on 17 of 20 forward-fidelity grades (linear-weighted Cohen's κ = 0.710), on all 20 reverse-drift labels, and on 17 of 20 replay-barrier labels (κ = 0.789). The authors assembled the packets and every packet contains a discrepancy, so these figures measure how consistently two readers map the same evidence to the rubric. They say nothing about how often the procedure raises a false alarm or misses a discrepancy.

## What is in this repository

| Path | Contents |
| :--- | :--- |
| `witnesses/` | The grading rules (`CODEBOOK.md`), the shared test harness (`_harness.py`), and one folder per case, `C-01` to `C-20`. |
| `adjudication/` | The blinded packets, the instructions given to the second rater, both rating sheets as they stood before reconciliation, the reconciliation record, and the agreement report. |
| `data/` | The screening ledger of 142 candidate repositories, the cohort with pinned commits and PDF digests, the final grades, RECLAIM's records of the 61 runs with our run-by-run attribution, and the recorded container runtimes. [`data/README.md`](data/README.md) describes each file. |
| `counterfactuals/` | Minimal patches and paired reruns. The test suite executes the three CPU experiments (`C-10`, `C-11`, `C-13`). The GPU runs for `C-08` and `C-14` are kept as logged records with the scripts that produced them. |
| `scripts/` | The test entry point, the agreement computation, the packet generator, the telemetry summary, and the figure builder. |
| `figures/` | The two figures shown above, as written by `scripts/build_figures.py`. |
| `Dockerfile`, `pyproject.toml` | The pinned CPU-only environment and the `pytest` configuration. |
| `AUTHOR_RESPONSES.md` | The date each team was sent its evidence, its reply, and any fix made after the pinned commit. |
| `THIRD_PARTY_NOTICES.md`, `third_party_licenses/` | The source and license of every file copied from an audited repository. |

Of the audited repositories, only the source files that a witness imports are copied. The papers' PDFs are not stored, and `data/cohort_n20.json` identifies each by arXiv version and SHA-256 digest. Checkpoints and training outputs of the GPU runs are not stored either, and the paper's source is on arXiv.

## Reproducing the paper's numbers

The commands below run in the local environment described under "Run the checks", and each finishes in under a minute on a laptop CPU. The figure builder also needs `matplotlib`.

| In the paper | Command | Output |
| :--- | :--- | :--- |
| The 29 checks and their runtime (Appendix F) | `bash scripts/run_all_witnesses.sh` | `29 passed` |
| Final grades (Table 1) and rater agreement (Table 15) | `python3 scripts/compute_kappa.py --primary adjudication/ratings_primary_audit.csv --rater "Rater A=adjudication/ratings_rater_a.csv" --reconciliation adjudication/reconciliation.json --out adjudication/kappa_report.json --write-adjudicated data/adjudicated_n20.json` | `adjudication/kappa_report.json`, `data/adjudicated_n20.json` |
| RECLAIM totals for the 61 runs: 280.71 H100-hours, 37 `reproduced` (Section 5.1) | `python3 scripts/summarize_reclaim_telemetry.py` | Printed summary. The script stops if a total differs. |
| Run-by-run attribution (Table 3, Tables 13 and 14) | None. The records are in `data/reclaim_run_audit_61.json`. | |
| CPU counterfactuals (Figure 3, Table 17) | `python3 counterfactuals/run_all.py` | `counterfactuals/summary.json` and each case's `results.json` |
| Figures 1, 3, 4, 5 and 6 | `python3 scripts/build_figures.py --format png` | `figures/protocol_overview.png`, `counterfactuals.png`, `modes_and_barriers.png`, `reclaim_compute_by_grade.png`, `c13_null_sweep.png` |

The two GPU counterfactuals need a GPU and are not part of these commands. `counterfactuals/C-14/run_c14_gpu.sh` reruns the Echo Learning factorial, which took 7.98 GPU-hours on an NVIDIA L4, and `counterfactuals/C-08/run_c08_gpu.sh` reruns the CKA-RL pair, which took 0.84 GPU-hours on a Tesla T4.

## Replies and corrections

We sent each team the evidence for its repository before the preprint was posted. [`AUTHOR_RESPONSES.md`](AUTHOR_RESPONSES.md) records the dates, the replies, and any fix made after the pinned commit. If you maintain one of the audited repositories and a finding is wrong or incomplete, open an issue here or write to the authors at the address given in the paper. We will add your reply to the log and correct the evidence and the grade where needed.

## Citation

```bibtex
@misc{ansari2026reproducible,
  title  = {Reproducible Is Not Faithful: Shift-Left {CPU} Checks Before {GPU} Replay},
  author = {Ansari, Md Aakib Alam and Samala, Nitin Kishore Sai and Kumar, Vineet},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/DreamNation-EngineeringLabs/reproducible-not-faithful}
}
```

## License

The code written for this study is under the MIT License ([`LICENSE`](LICENSE)). The data files, evidence files, rating packets, and figures are under CC BY 4.0 ([`LICENSE-DATA.md`](LICENSE-DATA.md)). Source files copied from the audited repositories remain under their own licenses ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
