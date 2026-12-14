# v0.5 source changes (2026-12-13)

The v0.5 implementation lives in `sst_samtrack_v05/`; old v0.2–v0.4 model directories and their output directories were not edited for this run. `lib/config/sst_samtrack/config.py` registers independent V05 switches. `lib/train/train_script.py` builds `SSTSAMTrackV05` and its own checkpoint type; `lib/test/tracker/sst_samtrack.py` reconstructs that type from saved configuration and strictly loads its complete state.

| Phase | Files | Implemented behavior | Evidence/limit |
| --- | --- | --- | --- |
| P0 | `tools/audit_v05_hot2023.py`, `docs/v05/hot2023_full_train_manifest.json`, `lib/train/base_functions.py`, `lib/train/data/sampler.py` | All official training sequences in one train loader; no internal validation loader; real sorted Search frame IDs | 109/33547 training; 87/28430 official validation; `baseline_and_failure_audit.md` |
| P1 | `sst_samtrack_v05/fusion.py` | Reversible weighted and concat residual fusion, optional local refinement | `output/v05_gpu_smoke/fusion_b1.log`; separate formal retraining NOT RUN |
| P2 | `sst_samtrack_v05/group_temporal.py`, `sst_samtrack_v05/model.py` | Template-conditioned group tokens, four queries per group, frame-ID causal history, static/dynamic late fusion | `output/v05_gpu_smoke/sstd_match_b{1,2,4}.log`; formal training RUNNING |
| P3 | `sst_samtrack_v05/spectral_matching.py`, `lib/train/actors/sst_samtrack.py` | Learned template/Search deep-spectral response; optional auxiliary loss, default weight zero | GPU gradient checks PASS; independent match-loss experiment NOT RUN |
| P4 | `sst_samtrack_v05/model.py` | Optional SCFA-adapted SAM prior residual before Head; existing HiViT/ViPT/SAM paths retained | `output/v05_gpu_smoke/sstd_scfa_adapter_b1.log`; domain-normalization and backbone-tuning experiments NOT RUN |
| P5 | `lib/train/actors/sst_samtrack.py` | Optional GT-center training regression; online decoding stays prediction-based | `output/v05_gpu_smoke/sstd_gt_center_b1.log`; formal GT-center retraining NOT RUN |

The inherited Dataset, Processing, Loader, Trainer, Center Head and online evaluation runner remain the execution chain. V05 changes to common files are gated by `MODEL.V05.ENABLED` or `TRAIN.TRAIN_ONLY`. The new checkpoint name is `SSTSAMTrackV05_epXXXX.pth.tar`. This report is a source map, not a claim that all ablations improved HOT2023 metrics.

Local `.git` metadata was unavailable to the command environment during this audit (`git status`: not a Git repository), so no commit or clean-worktree claim is made.
