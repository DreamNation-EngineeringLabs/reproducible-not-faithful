# Replies from the authors of the audited repositories

For each audited repository, this file records the date on which we sent the team its evidence (`witnesses/C-XX/evidence.md`), what the team replied, and any fix made after the pinned commit. An empty cell means that nothing has happened yet.

The reply column summarizes what a team wrote and gives the date. We quote a reply only with the team's agreement. When a reply or a fix changes a finding, we correct the evidence file and the grade, and the row says what changed and when.

To reply or to ask for a correction, open an issue in this repository or write to the authors at the address given in the paper.

| Case | Repository | Evidence sent | Reply | Fix after the pinned commit |
| :--- | :--- | :--- | :--- | :--- |
| `C-01` | `Alleinx/TAMI_temporal_graph` | 2026-12-25 | | |
| `C-02` | `MarcusLassila/MIA-audit-GNN` | 2026-12-25 | | |
| `C-03` | `guanming-zhang/clamp` | 2026-12-25 | | |
| `C-04` | `smazelet/ULOT` | 2026-12-25 | | |
| `C-05` | `ForeverBlue816/PhysioWave` | 2026-12-25 | | |
| `C-06` | `mingfan321/POCCO` | 2026-12-25 | | |
| `C-07` | `wangmengbo/GeneFlow` | 2026-12-25 | | |
| `C-08` | `Fhujinwu/CKA-RL` | 2026-12-25 | | |
| `C-09` | `TinyPART/msf-CNN` | 2026-12-25 | | |
| `C-10` | `socialfoundations/benchmark-prediction` | 2026-12-25 | | |
| `C-11` | `anna-vanelst/robust-gossip` | 2026-12-25 | Reply received 2026-12-25 clarifying that `p=0.4` matches Sec. 3.2's `c=3.31e-4`, `graph_0.pkl` (`n=105`) overrides `exp14.yaml`'s `n=100`, and the in-place write affects only logged iterates. Verified against pinned commit `474023f` and `arXiv:2505.17836v8`; downgraded from Moderate to Minor and retired the ablation. | Commit `0dafb64` (2026-12-25): cleaned up unused `exp14.yaml` fields, `run_experiments.py`, `README.md`, and `src/trim.py`. |
| `C-12` | `hradghoukasian/private_sampling` | 2026-12-25 | | |
| `C-13` | `yorkucvil/universalcircuits` | 2026-12-25 | | |
| `C-14` | `asedauphin/echo_learning` | 2026-12-25 | | |
| `C-15` | `blancocd/gaffgsus` | 2026-12-25 | | |
| `C-16` | `yinkuanl/ta-dvfg` | 2026-12-25 | | |
| `C-17` | `chenxinrui-tsinghua/LinearPatch` | 2026-12-25 | | |
| `C-18` | `CIAM-Group/TTPL` | 2026-12-25 | | |
| `C-19` | `yifanycc/sharpzo` | 2026-12-25 | | |
| `C-20` | `RFLeijenaar/AsymDSD` | 2026-12-25 | | |

*Note:* `C-20` (`RFLeijenaar/AsymDSD`) has since been renamed on GitHub to `remcofl/AsymDSD` (same pinned commit `a3974451d2b2bc49ac0ff1efab628de3f6415742`).
