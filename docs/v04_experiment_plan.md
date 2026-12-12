# v0.4 reproducible experiment state and commands

The active full run is `v04_hot2023_train_b4_gpu2`: 30 epochs, 20,000 training samples/epoch, Batch 4, one Template/four Search, G=2, four ViPT prefix blocks, Hiera-Tiny, AdamW, original localization losses and original Trainer checkpoint format. Training-internal validation uses the fixed manifest; official HOT2023 validation is reserved for final testing. Logs, TensorBoard and checkpoints are under `output/v04_hot2023_train_b4_gpu2/`. Launch metadata and PID are in `launch_metadata.json` and `launcher.pid`. Current status: **RUNNING**, not completed. The earlier GPU 1 Batch 2 run was stopped at the user's explicit request before its first checkpoint; its output was retained.

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
CUDA_VISIBLE_DEVICES=2 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python \
  tracking/train.py --script sst_samtrack --config v04_hot2023_train_b4_gpu2 \
  --save_dir output/v04_hot2023_train_b4_gpu2 --mode single --use_wandb 0
```

The same command resumes from the latest `SSTSAMTrackV04_ep*.pth.tar` in that exact output directory after the active process has ended. Resume strictly restores the full model, optimizer, scheduler, epoch and global step; base pretrained weights are skipped. To compare only model structure with the existing v0.3 IMEC16 protocol, use `v04_imec16_fair.yaml` in a separate output directory and set `SST_HOT2020_TRAIN` to the verified IMEC16 train path plus a genuinely independent `SST_HOT2020_VAL` before starting. That fairness experiment is **NOT RUN**.

**Historical resource conflict at 2026-12-12 17:23 CST:** the v0.3 epoch evaluator waited for 12,288 MiB free on GPU 1 while the earlier Batch 2 v0.4 run left 8,362 MiB free. The user then directed stopping v0.3 training and evaluation, launching Batch 4 v0.4 on GPU 2, and stopping the original Batch 2 v0.4 run. A separate `v04_hot2023_train_b1_gpu3.yaml` was prepared but is **NOT RUN**.

If migration is authorized and a real GPU 3 Batch 1 step passes, launch the isolated candidate with the checked launcher interface:

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python \
  tools/launch_v04_training.py --config v04_hot2023_train_b1_gpu3 \
  --output output/v04_hot2023_train_b1_gpu3 --gpu 3
```

This candidate retains 20,000 samples per epoch, 30 epochs, one Template and four Search, and per-epoch checkpoints; its actual Batch Size is 1. It is a distinct training run and cannot resume the stopped Batch 2 run under the strict configuration check. The command is prepared but **NOT RUN**.

The active Batch 4 run was started by the checked launcher interface:

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python \
  tools/launch_v04_training.py --config v04_hot2023_train_b4_gpu2 \
  --output output/v04_hot2023_train_b4_gpu2 --gpu 2
```

Launcher PID 357274 and worker PID 357277 were verified on physical GPU 2. The launcher log is `output/v04_hot2023_train_b4_gpu2/launch.log`; iteration logs are in `logs/sst_samtrack-v04_hot2023_train_b4_gpu2.log` under that directory. The checkpoint directory will be `checkpoints/train/sst_samtrack/v04_hot2023_train_b4_gpu2/`. The preceding real GPU Batch 4 one-step result is in `output/v04_hot2023_b4_gpu2_smoke.log`.

When a formal checkpoint exists, the original online runner can test one sequence or the full official validation set with the same complete checkpoint. `--sequence` accepts a domain-specific sequence name; omit it for all 87 sequences.

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
export SST_HOT2023_VALIDATION=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/validation
export SST_SAVE_DIR=/data/zhouyiqing/tmp/SST-SAMTrack/output/v04_hot2023_train_b4_gpu2
export CUDA_VISIBLE_DEVICES=2
export MPLCONFIGDIR=/tmp/sst-v04-mpl
CKPT=/data/zhouyiqing/tmp/SST-SAMTrack/output/v04_hot2023_train_b4_gpu2/checkpoints/train/sst_samtrack/v04_hot2023_train_b4_gpu2/SSTSAMTrackV04_ep0030.pth.tar
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tracking/test_epoch.py \
  --tracker_name sst_samtrack --tracker_param v04_hot2023_train_b4_gpu2 \
  --save_name v04_ep0030_official --dataset_name sst_hot2023_all \
  --checkpoint_path "$CKPT" --device cuda
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -m tools.summarize_epoch_metrics \
  --run-dir "$SST_SAVE_DIR" --save-name v04_ep0030_official \
  --tracker-param v04_hot2023_train_b4_gpu2 --epoch 30 \
  --checkpoint "$CKPT" --checkpoint-sha256 "$(cat "$CKPT.sha256")" \
  --test-root "$SST_HOT2023_VALIDATION" --dataset-name sst_hot2023_all \
  --output "$SST_SAVE_DIR/test/v04_ep0030_official_metrics.json"
```

The runner writes `output/v04_hot2023_train_b4_gpu2/test/tracking_results/sst_samtrack/v04_hot2023_train_b4_gpu2/sst_hot2023_all/v04_ep0030_official/`. The registered official ALL split was read in `SSTtrack_newenv`: 87 unique sequences and 28,430 frames, split 11 Red-NIR, 46 VIS, and 30 NIR. The metric extractor verifies the checkpoint against its SHA-256 sidecar and reports ALL, each domain, and each sequence with success and precision curves. Domain-specific dataset names are `sst_hot2023_rednir`, `sst_hot2023_vis`, and `sst_hot2023_nir`. For another epoch, change the checkpoint filename and save name in both commands, plus `--epoch` in the metric command; `tracking/test_epoch.py` has no `--epoch` option. Select a checkpoint using only the training-internal validation split before running the official validation. Formal performance metrics are **NOT RUN** until a selected formal checkpoint exists.

Pilot and overfit configuration names are `v04_hot2023_pilot` and `v04_hot2023_overfit`, with commands recorded in `v04_validation_report.md` and the corresponding `output/` logs. Future ablations must each train a fresh checkpoint at comparable budget: window attention alone, target-conditioned aggregation, random versus ViPT-pretrained ViT, one-way versus two-way prompt, four versus twelve ViT blocks, nonlinear GroupFusion, SAM prior, SCTM, single versus three domains, and Domain Adapter. No inference-time module deletion will be reported as a trained ablation. FLOPs, formal synchronized GPU FPS and challenge-attribute analyses remain **NOT RUN**.
# New implicit-slot candidate

The box-free v0.4 TCSA and anchor-free slot-prefix SCTM candidate is configured by `experiments/sst_samtrack/v04_hot2023_implicit_slot_b2_gpu1.yaml` for the running formal experiment. Its GPU smoke, overfit, Pilot, resume and three-domain internal online checks are recorded in [the revision validation report](v04_tcsa_sctm_revision/validation_report.md). The independent Batch 2 formal run is **RUNNING** on GPU 1 in `output/v04_hot2023_implicit_slot_b2_gpu1/`, while the legacy Batch 4 run continues on GPU 2. Revised formal checkpoint evaluation is **NOT RUN** until a checkpoint exists. Use the training-internal split to select an epoch; see [training and evaluation commands](v04_tcsa_sctm_revision/README.md#training-and-future-evaluation-commands). The Batch 4 candidate configuration is prepared but its GPU gate and formal run are NOT RUN.

