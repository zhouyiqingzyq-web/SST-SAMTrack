# v0.5 reproduction commands

Run from `/data/zhouyiqing/tmp/SST-SAMTrack` with the existing environment. Set a free physical GPU index before starting a new job. These commands name real scripts and config files; the formal checkpoint command becomes runnable **only after** that epoch's file and SHA sidecar exist. Do not start a second training process in the active output directory.

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
export SST_PY=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
export SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2
export SST_HOT2023_VALIDATION=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/validation
export SST_SAVE_DIR=/data/zhouyiqing/tmp/SST-SAMTrack/output/v05_hot2023_full_sstd_match_b4
```

The currently running formal training was launched on physical GPU 3 with:

```bash
CUDA_VISIBLE_DEVICES=3 "$SST_PY" tracking/train.py --script sst_samtrack \
  --config v05_hot2023_full_sstd_match_b4 \
  --save_dir output/v05_hot2023_full_sstd_match_b4 --mode single --use_wandb 0
```

For a completed epoch 10, use a **separate idle GPU** and the complete checkpoint:

```bash
export SST_CKPT="$SST_SAVE_DIR/checkpoints/train/sst_samtrack/v05_hot2023_full_sstd_match_b4/SSTSAMTrackV05_ep0010.pth.tar"
test -s "$SST_CKPT" && test -s "$SST_CKPT.sha256" || { echo 'epoch 10 checkpoint is not ready'; exit 1; }
sha256sum "$SST_CKPT"
CUDA_VISIBLE_DEVICES=1 "$SST_PY" tracking/test_epoch.py \
  --tracker_name sst_samtrack --tracker_param v05_hot2023_full_sstd_match_b4 \
  --save_name v05_full_sstd_match_ep0010 --dataset_name sst_hot2023_all \
  --checkpoint_path "$SST_CKPT" --device cuda --threads 0 --num_gpus 1
CUDA_VISIBLE_DEVICES=1 "$SST_PY" -m tools.summarize_epoch_metrics \
  --run-dir "$SST_SAVE_DIR" --save-name v05_full_sstd_match_ep0010 \
  --tracker-param v05_hot2023_full_sstd_match_b4 --epoch 10 \
  --checkpoint "$SST_CKPT" \
  --checkpoint-sha256 "$(cat "$SST_CKPT.sha256")" \
  --test-root "$SST_HOT2023_VALIDATION" --dataset-name sst_hot2023_all \
  --output "$SST_SAVE_DIR/evaluation/epoch_0010_metrics.json"
```

The test runner uses only first-frame GT for initialization. The summarizer checks one prediction per frame for all 87 official validation sequences, then writes ALL and three domain AUC, DP@20, OP50, OP75, curves and per-sequence values. Its ALL mean is equally weighted by sequence. Prediction text files are under `$SST_SAVE_DIR/test/tracking_results/sst_samtrack/v05_hot2023_full_sstd_match_b4/sst_hot2023_all/v05_full_sstd_match_ep0010/`; the exact base is controlled by `lib/test/evaluation/environment.py`. Reuse the commands for predefined epochs 20/30 by changing epoch, checkpoint and save name together.

Checkpoint resume is performed through the inherited `tracking/train.py` entry with the **same config and run directory**; `lib/train/train_script.py` detects the complete v0.5 checkpoint and skips fresh pretrained initialization. Do not mix the Pilot checkpoint with this formal run. The successful one-step resume proof is in `output/v05_gpu_smoke/trainer_resume.log`.
