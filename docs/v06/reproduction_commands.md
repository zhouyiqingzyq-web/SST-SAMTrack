# v0.6 P1 reproduction commands

Run from `/data/zhouyiqing/tmp/SST-SAMTrack` in the existing `SSTtrack_newenv` environment:

```bash
CUDA_VISIBLE_DEVICES=2 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -m unittest discover -s tests -p test_v06_usstd.py -v
CUDA_VISIBLE_DEVICES=2 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tools/verify_v06_p1_real.py --batch 1
CUDA_VISIBLE_DEVICES=2 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tools/verify_v06_p1_real.py --batch 2
CUDA_VISIBLE_DEVICES=2 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tools/verify_v06_p1_real.py --batch 4
CUDA_VISIBLE_DEVICES=2 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tools/verify_v06_p1_online.py
CUDA_VISIBLE_DEVICES=2 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tools/verify_v06_p1_real.py --config experiments/sst_samtrack/v06_p2_nsra_hot2023_b1.yaml --batch 4
CUDA_VISIBLE_DEVICES=2 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tools/verify_v06_p1_real.py --config experiments/sst_samtrack/v06_p2_nsra_hot2023_b1.yaml --batch 1 --cg-weight 0
CUDA_VISIBLE_DEVICES=2 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tools/verify_v06_p1_online.py --config experiments/sst_samtrack/v06_p2_nsra_hot2023_b1.yaml
```

The existing P1 Pilot uses:

```bash
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tools/launch_v04_training.py --config v06_p1_usstd_hot2023_pilot_b4 --output output/v06_p1_usstd_hot2023_pilot_b4 --gpu 2
CUDA_VISIBLE_DEVICES=2 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tools/verify_v06_p1_resume.py
```

The P1 Pilot checkpoint is diagnostic and is not a formal evaluation result.

## Full v0.6 run

The full candidate passed real mixed-domain B1/B2/B4, 100-step overfit, 200-item Pilot, GPU Trainer resume and three-domain online diagnostics. The following command was executed on physical GPU 2 on 2026-12-14. The inherited Trainer resumes the latest complete checkpoint when called again with the same config and output directory; do not start a second copy while the current run is active.

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
export SST_PY=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
export SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2
export SST_HOT2023_VALIDATION=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/validation
export SST_SAVE_DIR=/data/zhouyiqing/tmp/SST-SAMTrack/output/v06_hot2023_full_b4
CUDA_VISIBLE_DEVICES=2 "$SST_PY" tracking/train.py --script sst_samtrack \
  --config v06_hot2023_full_b4 --save_dir "$SST_SAVE_DIR" \
  --mode single --use_wandb 0
```

The active detached run uses the same training command and writes its console to `$SST_SAVE_DIR/launch.log`, Trainer iterations to `$SST_SAVE_DIR/logs/sst_samtrack-v06_hot2023_full_b4.log`, and one complete checkpoint plus SHA-256 sidecar per epoch under `$SST_SAVE_DIR/checkpoints/train/sst_samtrack/v06_hot2023_full_b4/`. Its launch metadata and PID are under `$SST_SAVE_DIR/`.

An independent monitor on physical GPU 1 waits for **epoch 30 only**. It performs the official validation test after that checkpoint and sidecar are complete. It was started with:

```bash
"$SST_PY" tools/launch_v06_final_eval.py --config v06_hot2023_full_b4 \
  --run-dir "$SST_SAVE_DIR" --gpu 1
```

The monitor writes `$SST_SAVE_DIR/epoch_eval_monitor/monitor.log`, and eventual status, full prediction files, per-sequence results, AUC, DP@20, OP50 and OP75 under `$SST_SAVE_DIR/epoch_eval_monitor/epoch_0030/` and `$SST_SAVE_DIR/test/`.

At the user's request, a second independent monitor was started for **epochs 1–2** on physical GPU 0, using a separate lock and status directory. It does not replace the epoch-30 monitor:

```bash
"$SST_PY" tools/launch_v06_final_eval.py --config v06_hot2023_full_b4 \
  --run-dir "$SST_SAVE_DIR" --gpu 0 --min-epoch 1 --max-epoch 2 \
  --monitor-name epoch_eval_01_02
```

Its progress and metrics appear under `$SST_SAVE_DIR/epoch_eval_01_02/`; prediction files use distinct `v06_full_ep0001` and `v06_full_ep0002` names.

Both first attempts failed when an online prediction was clipped to zero width or height. After the one-pixel online crop guard was added, a fresh detached monitor was started on GPU 0 to retry epochs 1–2 and evaluate later saved epochs 3–29. It uses separate status and prediction names, leaving the failed logs and the epoch-30 monitor intact:

```bash
"$SST_PY" tools/launch_v06_final_eval.py --config v06_hot2023_full_b4 \
  --run-dir "$SST_SAVE_DIR" --gpu 0 --min-epoch 1 --max-epoch 29 \
  --monitor-name epoch_eval_01_29_retry --save-prefix v06_full_retry
```

The active monitor log is `$SST_SAVE_DIR/epoch_eval_01_29_retry/monitor.log`. The official validation results must be read from completed `epoch_NNNN/metrics.json` files; a `RUNNING` status or partial prediction files do not provide a valid AUC/DP@20.

The following manual rerun is only for epoch 30:

```bash
export SST_CKPT="$SST_SAVE_DIR/checkpoints/train/sst_samtrack/v06_hot2023_full_b4/SSTSAMTrackV06_ep0030.pth.tar"
test -s "$SST_CKPT" && test -s "$SST_CKPT.sha256" || { echo 'epoch 30 checkpoint is not ready'; exit 1; }
sha256sum "$SST_CKPT"
CUDA_VISIBLE_DEVICES=1 "$SST_PY" tracking/test_epoch.py \
  --tracker_name sst_samtrack --tracker_param v06_hot2023_full_b4 \
  --save_name v06_full_ep0030 --dataset_name sst_hot2023_all \
  --checkpoint_path "$SST_CKPT" --device cuda --threads 0 --num_gpus 1
CUDA_VISIBLE_DEVICES=1 "$SST_PY" -m tools.summarize_epoch_metrics \
  --run-dir "$SST_SAVE_DIR" --save-name v06_full_ep0030 \
  --tracker-param v06_hot2023_full_b4 --epoch 30 \
  --checkpoint "$SST_CKPT" \
  --checkpoint-sha256 "$(cat "$SST_CKPT.sha256")" \
  --test-root "$SST_HOT2023_VALIDATION" --dataset-name sst_hot2023_all \
  --output "$SST_SAVE_DIR/epoch_eval_monitor/epoch_0030/metrics.json"
```

The official validation consists of 87 sequences and is not used for training or epoch selection. Pilot checkpoints and training losses must not be reported as official test metrics.
