# v0.4 engineering validation report

**Version note:** This report records the original v0.4 topology. The independent implicit TCSA and slot-prefix SCTM candidate has separate [validation evidence](v04_tcsa_sctm_revision/validation_report.md); its GPU training and evaluation are NOT RUN.

All executable checks used `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`. Ordinary Codex sandbox commands could not initialize CUDA; approved sandbox-external execution saw four RTX 4090 GPUs. v0.4 checks used physical GPU 1 and did not stop the active v0.3 training on GPU 2 or its evaluation process.

| Gate | Status | Evidence |
| --- | --- | --- |
| P0 source, weights, data, GPU | PASS | Read specified v0.4 GitHub documents at `f33a322`; audited three checkpoints and official HOT2023 folders; GPU 1 CUDA ran actual kernels |
| P1 old-interface isolation and ViPT transfer | PASS for v0.4 transfer; old regression NOT RUN | Strict AQATrack 393 keys, ViPT 50 keys, SAM2 162/162; DaSSP `CEBlock` numerical parity max error 0.0 |
| P2 native spectral and domain tensor contract | PASS | 15/16/25-band decoding; pre-collation 25-channel padding; mixed real batch masks/domains |
| P3 staged BSSI | PASS for shape and gradient; deeper causal ablation NOT RUN | 320-token dense stage schedule; real four-Search BSSI gradients |
| P4 GPU real four-Search | PASS | Batch 1 and mixed-domain Batch 2; finite location losses and gradients; frozen HiViT unchanged; peak 4,248 and 7,821 MiB in one-step scripts |
| P5 fixed-sample overfit | PASS | 100 updates; Loss 0.34667 → 0.00676, IoU 0.91846 → 0.99753; 4,571,468,288 peak allocated bytes |
| P5 200-sample Pilot | PASS | 200 actual samples, 100 updates, 93.74 s, 8,318,376,448 peak allocated bytes; original Trainer log and checkpoint saved |
| P6 checkpoint resume | PASS | Model/optimizer/scheduler, epoch 1, global step 100 restored; one real GPU update advanced to epoch 2, step 101 |
| P7 online check | PASS | Full internal-val videos: Red-NIR `whitecup3` 425 frames, VIS `automobile4` 201, NIR `car13` 145; inherited runner saved results |
| P8 formal three-domain training | RUNNING | Batch 4 on physical GPU 2: `output/v04_hot2023_train_b4_gpu2/`, launcher PID 357274, worker PID 357277; epoch 1 iteration 1550/5000 verified at 17:46 CST. The earlier Batch 2 GPU 1 run was stopped at the user's request before its first checkpoint. |
| P9 official validation three-domain/ALL result | NOT RUN | Awaiting a valid formal v0.4 checkpoint and completion of the defined model selection protocol |

The Pilot's first and last losses came from different random training examples and are not interpreted as convergence. The three online diagnostic AUC/DP@20 pairs were Red-NIR 73.56/97.88%, VIS 54.70/75.62%, and NIR 80.30/99.31% for one internally held-out sequence each. They are **not** formal HOT2023 results. The original metric extraction code produced the curves and values; result JSON files are under `output/v04_hot2023_pilot/online_check/`.

The initial Batch 2 formal run used two groups, four ViPT blocks, Hiera-Tiny, one Template/four Search, 20,000 sampled examples per epoch, 30 epochs, AdamW and inherited localization losses. Its log remains in `output/v04_hot2023_train/logs/sst_samtrack-v04_hot2023_train.log`. It was stopped before its first checkpoint by user request. The current Batch 4 run is described below. No formal v0.4 checkpoint or final metric is claimed yet. Twelve-block ViT, SAM variants, complete ablations, FLOPs and formal FPS are **NOT RUN**.

At 2026-12-12 17:21 CST, the v0.4 log had advanced to epoch 1, iteration 1100/10000; the v0.3 training log had advanced to epoch 6, iteration 4550/5000. A sandbox-external `nvidia-smi` query confirmed v0.4 worker PID 300572 on physical GPU 1 using 8968 MiB; GPU 1 had 8362 MiB free at the query time and also hosted unrelated users' jobs. v0.3 training continued on physical GPU 2. The v0.3 evaluator had completed epoch 5 at 17:16 CST with AUC 59.55% and DP@20 85.51% over 35 IMEC16 sequences; it was not active at the GPU snapshot. These are separate v0.3 results, not v0.4 metrics. No v0.4 checkpoint existed at this observation time. The Codex sandbox itself has no `/dev/nvidia*`, so ordinary sandbox `nvidia-smi` errors do not indicate a server driver failure.

At 17:23 CST, `df -B1` showed 43,616,112,640 bytes free on the output filesystem. A v0.4 Pilot checkpoint is about 594 MB and a v0.3 checkpoint about 469 MB. At those sizes, the remaining 30 v0.4 and 24 v0.3 epoch files could consume about 29 GB more, leaving roughly 14 GB if no other files are written. This is a capacity risk during concurrent work, not a current checkpoint failure. Existing files and both training jobs were left untouched.

At 17:23:45 CST, the v0.3 epoch evaluator explicitly logged `evaluation waits: GPU 1 has 8362 MiB free, requires 12288 MiB` while the v0.4 Batch 2 run was occupying 8968 MiB on that GPU. This was an observed resource conflict, not a v0.3 test failure. Automatic approval review initially rejected stopping v0.4 because it lacked a checkpoint. The user subsequently directed stopping v0.3 and its evaluator, starting v0.4 Batch 4 on GPU 2, and explicitly stopping the original Batch 2 run. A separate `v04_hot2023_train_b1_gpu3.yaml` remains an unused candidate; GPU 3 training with it is **NOT RUN**.

The inherited metric extractor now checks the checkpoint SHA-256 and emits per-domain metrics from one HOT2023 ALL run. Its unchanged single-domain path was verified against the existing pilot Red-NIR `whitecup3` result: AUC 73.56%, DP@20 97.88%. A deliberately incorrect requested digest was rejected before metric extraction and created no output file. The new ALL aggregation path is **NOT RUN** on a formal checkpoint. The registered official ALL dataset was read successfully: 87 unique sequences and 28,430 frames across 11/46/30 Red-NIR/VIS/NIR sequences.

## 2026-12-12 GPU 2 Batch 4 run

By explicit user request, v0.3 training service process group 31776 and its epoch-evaluation monitor process group 32374 received SIGTERM. A subsequent server process listing showed neither running. Saved v0.3 epoch 1–6 checkpoints, logs, and metrics remain; the partial epoch 7 updates since epoch 6 were not checkpointed. The user separately authorized stopping the GPU 1 v0.4 Batch 2 run immediately. Its verified process group 300570 received SIGTERM; the last training log reached epoch 1 iteration 5050/10000, with no checkpoint. The log and output directory were preserved.

GPU 2 had 21,642 MiB free after v0.3 stopped. A real HOT2023 Batch 4, four-Search forward/backward/optimizer step via `tools/verify_v04_real.py` **PASS**: loss 1.90491, IoU 0.57193, all six core gradient groups finite and nonzero, frozen HiViT unchanged, Center Head updated, and peak allocated memory 15,058 MiB. The output is `output/v04_hot2023_b4_gpu2_smoke.log`. The first invocation passed a config basename and failed before model construction; the corrected YAML-path invocation passed.

The independent formal run uses `experiments/sst_samtrack/v04_hot2023_train_b4_gpu2.yaml`: 20,000 samples per epoch, Batch 4, 5,000 optimizer updates per epoch, 30 epochs and per-epoch checkpoints. It was launched through the inherited training entry using `SSTtrack_newenv`; launcher PID 357274 and worker PID 357277 are recorded in `output/v04_hot2023_train_b4_gpu2/launch_metadata.json`. At 17:46 CST the log had reached epoch 1 iteration 1550/5000 with finite losses and IoU 0.70267. A server GPU query showed 17,068 MiB held by the training worker and about 4.6 GiB free on GPU 2; another user's process was left untouched. Status: **RUNNING**. No Batch 4 formal checkpoint or HOT2023 official metric exists yet.
