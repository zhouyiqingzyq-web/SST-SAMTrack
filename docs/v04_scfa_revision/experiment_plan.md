# SCFA experiment protocol

Fresh training uses `experiments/sst_samtrack/v04_hot2023_implicit_slot_scfa_b4.yaml`: 30 epochs, 10,000 samples per epoch, Batch 4, four Search frames, AdamW LR 1e-4, per-epoch checkpoints. The active independent run is `output/v04_hot2023_implicit_slot_scfa_b4_gpu2/`. Resume must use its own full checkpoint and Trainer state. Testing must reconstruct the SCFA-enabled topology from checkpoint metadata and load `net` strictly.

Compare against the existing `v04_hot2023_implicit_slot_b4_s10k` run at matching epoch and data protocol. Select architecture and hyperparameters on the internal train-derived validation split; use official HOT2023 validation only for the final held-out assessment. A formal ablation requires separate training with `SCFA_ENABLED: false`; setting SCFA alpha to zero only checks implementation identity. Report domain and ALL AUC/DP@20, per-sequence curves, checkpoint SHA-256, parameter count, measured memory and synchronized GPU timing. Formal SCFA evaluation is **NOT RUN** until its own checkpoint exists.

The active launch command, and the same command for resume after a completed checkpoint, is:

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
CUDA_VISIBLE_DEVICES=2 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tracking/train.py --script sst_samtrack --config v04_hot2023_implicit_slot_scfa_b4 --save_dir output/v04_hot2023_implicit_slot_scfa_b4_gpu2 --mode single --use_wandb 0
```

The inherited Trainer automatically checks for a valid latest checkpoint in that output directory. Do not start a second copy while the active process is running. Once a formal epoch checkpoint exists, the inherited online runner and metric extractor can be used as follows; select an epoch by changing the four-digit checkpoint suffix and `--epoch` together:

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
export SST_HOT2023_VALIDATION=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/validation
export SST_SAVE_DIR=/data/zhouyiqing/tmp/SST-SAMTrack/output/v04_hot2023_implicit_slot_scfa_b4_gpu2
export SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2
export CUDA_VISIBLE_DEVICES=1
CKPT=output/v04_hot2023_implicit_slot_scfa_b4_gpu2/checkpoints/train/sst_samtrack/v04_hot2023_implicit_slot_scfa_b4/SSTSAMTrackV04_ep0030.pth.tar
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tracking/test_epoch.py --tracker_name sst_samtrack --tracker_param v04_hot2023_implicit_slot_scfa_b4 --save_name scfa_ep0030 --dataset_name sst_hot2023_all --checkpoint_path "$CKPT" --device cuda --threads 0
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -m tools.summarize_epoch_metrics --run-dir "$SST_SAVE_DIR" --save-name scfa_ep0030 --tracker-param v04_hot2023_implicit_slot_scfa_b4 --epoch 30 --checkpoint "$CKPT" --checkpoint-sha256 "$(cat "$CKPT.sha256")" --test-root "$SST_HOT2023_VALIDATION" --dataset-name sst_hot2023_all --output "$SST_SAVE_DIR/scfa_ep0030_metrics.json"
```
