# v0.5 validation and run status (2026-12-13)

All model and training execution below used `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`, PyTorch `2.7.0+cu126`, CUDA 12.6, physical GPU 3 (RTX 4090). Logs are under `output/v05_gpu_smoke/` unless a different run directory is named. GPU peak values are `torch.cuda.max_memory_allocated`, not whole-device use.

| Gate | Status | Evidence |
| --- | --- | --- |
| P0 official data | PASS | `hot2023_full_train_manifest.json`: training Red-NIR 15/6412, VIS 54/18896, NIR 40/8239; validation 11/3500, 46/20074, 30/4856. Training loader has `val=None`. Equal-weight domain sampling means 10000 sampled items per epoch, not a full frame pass. |
| P1 weighted/concat fusion | PASS for one-step switch and gradients | `fusion_b1.log`; no full ablation training. |
| P2/P3 four-Search GPU backward | PASS | `sstd_match_b1.log`, `sstd_match_b2.log`, `sstd_match_b4.log`; real 15/16/25-band data, finite loss, decoder/late-fusion/matcher gradients and parameter updates, frozen HiViT/ViPT/SAM unchanged. Batch 4 peak allocated 15438 MiB. `prediction_fusion=false` in these logs is expected because this run selected group-temporal late fusion. |
| P4 optional SAM late residual | PASS for one-step GPU check | `sstd_scfa_adapter_b1.log`; no formal trained comparison. |
| P5 optional GT-center loss | PASS for one-step GPU check | `sstd_gt_center_b1.log`; no formal trained comparison. |
| 100 fixed-real-sample updates | PASS as optimization diagnostic | `overfit_100.log`: first/last 10 mean loss 0.9827/0.0122, 100 actual updates. Training sample IoU is not a validation score. |
| 200-item Pilot | PASS | `output/v05_hot2023_full_sstd_match_pilot_b4/`: 50 Batch-4 updates, epoch-1 full Trainer checkpoint with SHA sidecar and log; TensorBoard event files under `tensorboard/train/sst_samtrack/v05_hot2023_full_sstd_match_pilot_b4/`. |
| Full checkpoint restore and continued update | PASS | `trainer_resume.log`: CUDA optimizer state restored; global step 1→2; Head changed after real resumed update; `val_loader=null`. |
| Three-domain online training-video diagnostic | PASS | `online_tracks.log`: Red-NIR 250, VIS 53, NIR 63 frames; first-frame initialization, online history. `online_roundtrip.log` verifies strict checkpoint reconstruction. |
| Formal v0.5 training | RUNNING at last log inspection | `output/v05_hot2023_full_sstd_match_b4/logs/sst_samtrack-v05_hot2023_full_sstd_match_b4.log`; epoch 1, 750/2500 iterations at 2026-12-13 23:00 CST. 30 epochs configured, one checkpoint per epoch. No completed formal checkpoint at that inspection. |
| Official validation online evaluation | NOT RUN | Wait for formal checkpoint; all 87 sequences and frame-complete output required. No v0.5 AUC/DP@20/OP50/OP75 claimed. |
| Full-training v0.4 control and broader ablations | NOT RUN | Independent configs exist; historical internal-split scores are not fair controls. |

The absence of a formal checkpoint at the last inspection means the run is **RUNNING**, not COMPLETED. Disk had about 37 GB free; 30 checkpoints are expected to require roughly 18 GB. The training process must remain untouched while logs/checkpoint availability and free space are monitored. Ordinary sandbox `ps` cannot see the GPU process namespace, so the advancing Trainer log is the observed activity evidence here.

Known limits: feature-distribution attribution, Oracle crop comparison, BF16 parity, full validation curves, measured FLOPs and synchronized end-to-end FPS are **NOT RUN**. Historical SCFA output was unavailable locally at the P0 scan; its earlier displayed metrics are observations only, not reverified checkpoint-backed results.

## Epoch evaluation monitor update (2026-12-14 00:13 CST)

An independent monitor (`tools/monitor_epoch_eval.py`, PID 3317971 at verification) is **RUNNING** on physical GPU 1. It verifies each `SSTSAMTrackV05_epXXXX.pth.tar` against its SHA-256 sidecar, then calls the inherited online runner on all 87 official HOT2023 validation sequences and the inherited metric summarizer. Completed epoch statuses and metrics are written to `output/v05_hot2023_full_sstd_match_b4/epoch_eval_monitor/epoch_XXXX/`; the monitor log is in that directory. Epoch 1 evaluation began at 00:13:29 CST and had produced online frame predictions at the last inspection; no completed v0.5 AUC/DP@20 result was available then. Epochs 2–5 had saved checkpoint sidecars and await sequential processing. The training process remains on physical GPU 3 and had reached epoch 6 at the concurrent check.

## Continuation update (2026-12-14 09:39 CST)

Formal training reached epoch 30/30 and all 30 checkpoint files plus SHA-256 sidecars exist. The prior tool-session-bound monitor exited during epoch 5; epochs 1–4 have PASS status and complete 87-sequence metrics. A detached monitor was relaunched with PID **3619511** on physical GPU 1, and its test child PID **3619884** began resuming epoch 5. Epochs 5–30 remain **RUNNING/NOT RUN** until their individual `status.json` files become PASS. Relaunch command and paths are recorded in `output/v05_hot2023_full_sstd_match_b4/epoch_eval_monitor/relaunch_metadata.json`; no completed epoch is rerun. At this check, free disk space was about 19 GB. The monitor now exits after all 30 requested epochs reach terminal status.

| Epoch | Status | AUC | DP@20 |
| ---: | --- | ---: | ---: |
| 1 | PASS | 62.64% | 83.69% |
| 2 | PASS | 62.94% | 85.38% |
| 3 | PASS | 62.86% | 85.20% |
| 4 | PASS | 62.10% | 83.27% |

These are official HOT2023 validation results for v0.5 full-training checkpoints. Their checkpoint hashes, per-domain/per-sequence values and curves are in the corresponding `metrics.json` files. They do not establish a fair improvement over v0.4 until its official-full-training control has also run.
