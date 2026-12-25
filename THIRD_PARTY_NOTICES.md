# Third-party material

## Source files from the audited repositories

The witness tests run against source files copied from the twenty audited repositories. Each `fixtures/` folder holds the copied files and a `MANIFEST.json` that records the repository, the pinned commit, and a SHA-256 digest for every file. All 94 copied files are byte-identical to the files at the pinned commits. The patches in `counterfactuals/C-*/fix.patch` are changes to those files, and the evidence files and rating packets quote short excerpts from the same sources and from the papers.

These files belong to their authors and stay under the licenses in the table below. The license of this repository does not cover them. `third_party_licenses/` holds a copy of every license that was published at a pinned commit.

| Case | Repository | Pinned commit | License at the pinned commit | Copied files |
| :--- | :--- | :--- | :--- | ---: |
| `C-01` | `Alleinx/TAMI_temporal_graph` | `b64bfa53731c` | MIT (`third_party_licenses/C-01_LICENSE`) | 4 |
| `C-02` | `MarcusLassila/MIA-audit-GNN` | `03d044b57853` | MIT (`third_party_licenses/C-02_LICENSE`) | 3 |
| `C-03` | `guanming-zhang/clamp` | `4c6f3cffd30c` | Apache-2.0 (`third_party_licenses/C-03_LICENSE`) | 4 |
| `C-04` | `smazelet/ULOT` | `2bd7f5bed4dd` | none published | 3 |
| `C-05` | `ForeverBlue816/PhysioWave` | `3c8711fc422e` | MIT (`third_party_licenses/C-05_LICENSE`) | 4 |
| `C-06` | `mingfan321/POCCO` | `79fa144be438` | MIT (`third_party_licenses/C-06_LICENSE`) | 6 |
| `C-07` | `wangmengbo/GeneFlow` | `77064e6bed3a` | MIT (`third_party_licenses/C-07_LICENSE`) | 4 |
| `C-08` | `Fhujinwu/CKA-RL` | `aa8817ace9f5` | GPL-3.0 (`third_party_licenses/C-08_LICENSE`) | 9 |
| `C-09` | `TinyPART/msf-CNN` | `fd74a7c8f5d8` | none published | 2 |
| `C-10` | `socialfoundations/benchmark-prediction` | `5b7a23e32ee7` | MIT (`third_party_licenses/C-10_LICENSE.txt`) | 6 |
| `C-11` | `anna-vanelst/robust-gossip` | `474023f63358` | MIT (`third_party_licenses/C-11_LICENSE.txt`) | 5 |
| `C-12` | `hradghoukasian/private_sampling` | `51748b906b9e` | MIT (`third_party_licenses/C-12_LICENSE`) | 5 |
| `C-13` | `yorkucvil/universalcircuits` | `2fc37a6b1292` | MIT (`third_party_licenses/C-13_LICENSE`) | 2 |
| `C-14` | `asedauphin/echo_learning` | `0d4b770c0f8b` | MIT (`third_party_licenses/C-14_LICENSE`) | 6 |
| `C-15` | `blancocd/gaffgsus` | `48e053052f3f` | none published | 9 |
| `C-16` | `yinkuanl/ta-dvfg` | `bd8d780c9e67` | none published | 2 |
| `C-17` | `chenxinrui-tsinghua/LinearPatch` | `d1274e878267` | MIT (`third_party_licenses/C-17_LICENSE`) | 7 |
| `C-18` | `CIAM-Group/TTPL` | `d9687fc31008` | none published | 4 |
| `C-19` | `yifanycc/sharpzo` | `2f4c57115d4c` | MIT (`third_party_licenses/C-19_LICENSE`) | 4 |
| `C-20` | `remcofl/AsymDSD` *(formerly `RFLeijenaar/AsymDSD`)* | `a3974451d2b2` | MIT (`third_party_licenses/C-20_LICENSE`) | 5 |

The `C-08` files are under GPL-3.0, and so is the patch `counterfactuals/C-08/fix.patch`. The `C-13` license also lists two MIT-licensed components, whose licenses are copied as `third_party_licenses/C-13_LICENSE-circuit-tracer` and `third_party_licenses/C-13_LICENSE-overcomplete`.

Five repositories (`C-04`, `C-09`, `C-15`, `C-16`, `C-18`) had published no license at the pinned commit. Their files are included only so that the checks that examine them can be rerun, and they will be removed if their authors ask.

## Benchmark records

`data/reclaim_runs_s1.json` is an extract of the run records that RECLAIM publishes (arXiv:2609.28850, commit `f5218d278829`), and `data/reclaim_run_audit_61.json` quotes RECLAIM's auditor notes. `data/auditowl_overlap_s1.json` refers to files in `PascalIversen/auditowl-neurips2025` (commit `0d57853e320e`). These records remain subject to the terms of their sources.

