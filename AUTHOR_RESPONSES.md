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
| `C-08` | `Fhujinwu/CKA-RL` | 2026-12-25 | Reply received 2026-12-26. The authors confirm that on Meta-World the knowledge-vector fusion of Eq. (3) is applied to the two policy output heads, while the shared MLP is inherited from the previous task and fine-tuned, and they describe this as the intended design, following the CompoNet codebase. They confirm that the reported CW20 results used `K_max = 8`, set at runtime with `--pool_size 8`, and that on Atari the shared encoder is fine-tuned while both actor layers are fused, as their Appendix D describes. Verified against pinned commit `aa8817ace9` and `arXiv:2510.19314v1`. The grade stays Major, because the paper does not state the restriction to the heads and the default pool size is still `20`. We corrected our wording, which had called the trunk frozen and the fusion disabled, and we no longer count the Atari encoder setting as a discrepancy. | None so far. |
| `C-09` | `TinyPART/msf-CNN` | 2026-12-25 | | |
| `C-10` | `socialfoundations/benchmark-prediction` | 2026-12-25 | | |
| `C-11` | `anna-vanelst/robust-gossip` | 2026-12-25 | Reply received 2026-12-25 clarifying that `p=0.4` matches Sec. 3.2's `c=3.31e-4`, `graph_0.pkl` (`n=105`) overrides `exp14.yaml`'s `n=100`, and the in-place write affects only logged iterates. Verified against pinned commit `474023f` and `arXiv:2505.17836v8`; downgraded from Moderate to Minor and retired the ablation. | Commit `0dafb64` (2026-12-25): cleaned up unused `exp14.yaml` fields, `run_experiments.py`, `README.md`, and `src/trim.py`. |
| `C-12` | `hradghoukasian/private_sampling` | 2026-12-25 | | |
| `C-13` | `yorkucvil/universalcircuits` | 2026-12-25 | | |
| `C-14` | `asedauphin/echo_learning` | 2026-12-25 | | |
| `C-15` | `blancocd/gaffgsus` | 2026-12-25 | | |
| `C-16` | `yinkuanl/ta-dvfg` | 2026-12-25 | | |
| `C-17` | `chenxinrui-tsinghua/LinearPatch` | 2026-12-25 | Reply received 2026-12-26. The authors confirm that `layer_select.py` leaves `dim` unspecified (and will set `dim=-1`), that `datautils_block.py` inadvertently retained `K=50` from the Appendix F Table 12 ablation rather than `K=100` (training-free runs bypass this cache), and that the `UnboundLocalError` on `--net` was introduced during release cleanup. They report comparing both cosine axes on 128 WikiText-2 sequences (2,048 tokens, seed 2, 7 layers pruned) where both select `[23, 30)` on LLaMA-2-7B and LLaMA-3-8B (matching Appendix A Table 8), and note that LinearPatch's own Eq. (9) patch (already verified conforming) is agnostic to the pruning criterion. The grade stays Major, because the pinned selector omits `dim=-1` and departs from Eq. (2) on general inputs. | Fixed upstream in commit `bb5ea7d` (2026-12-26): `dim=-1` in `layer_select.py`, a top-100 distillation cache, and the launch flow in `main_distill.py`. Verified against the diff from `d1274e8782`. |
| `C-18` | `CIAM-Group/TTPL` | 2026-12-25 | | |
| `C-19` | `yifanycc/sharpzo` | 2026-12-25 | | |
| `C-20` | `RFLeijenaar/AsymDSD` | 2026-12-25 | | |

*Note:* `C-20` (`RFLeijenaar/AsymDSD`) has since been renamed on GitHub to `remcofl/AsymDSD` (same pinned commit `a3974451d2b2bc49ac0ff1efab628de3f6415742`).
