# Reproduction commands

Run from `/data/zhouyiqing/tmp/SST-SAMTrack` with the existing `SSTtrack_newenv`. Use a fresh output directory per experiment. GPU numbers below are examples; inspect availability before running. R0a full training is already running under `/tmp/sst_v052_r0a_full_seed42`; do not start a duplicate with that output path. R2b has only short engineering checks.

```bash
export SST_PY=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
export SST_HOT2023_TRAIN_ROOT=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/training
export SST_HOT2023_VALIDATION=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/validation
export SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2
```

Audit and short checks:

```bash
"$SST_PY" -m unittest discover -s tests -p test_v052_geometry.py -v
XDG_CONFIG_HOME=/tmp/sst_v052_config "$SST_PY" -m unittest discover -s tests -p 'test_v052*.py'
"$SST_PY" -m tools.audit_v052_full_training --root "$SST_HOT2023_TRAIN_ROOT" --decode-all --output docs/v052/metrics/official_training_decode_audit.json
"$SST_PY" -m tools.audit_v052_full_training --root "$SST_HOT2023_VALIDATION" --decode-all --output docs/v052/metrics/official_validation_decode_audit.json
CUDA_VISIBLE_DEVICES=2 "$SST_PY" tools/verify_v052_real.py --config experiments/sst_samtrack/v052_r1b_hot2023_full_b4.yaml --batch 4
CUDA_VISIBLE_DEVICES=3 "$SST_PY" tools/verify_v052_real.py --config experiments/sst_samtrack/v052_r2b_hot2023_full_b4.yaml --batch 1
CUDA_VISIBLE_DEVICES=3 "$SST_PY" tools/verify_v052_r2b_online.py
```

The entry script `lib/train/run_training.py` accepts `--seed` and resumes a matching checkpoint in the same configured output path. The following R0a command was launched on 2026-12-21; consult `formal_training_status.md` and its live log before any restart:

```bash
CUDA_VISIBLE_DEVICES=2 "$SST_PY" lib/train/run_training.py --script sst_samtrack --config v052_r0a_hot2023_full_b4 --save_dir /tmp/sst_v052_r0a_full_seed42 --seed 42 --use_lmdb 0 --use_wandb 0 --distill 0
```

If interrupted, rerun the exact same command and output directory after confirming the saved checkpoint/config and coverage record. Before formal testing, verify epoch 30 checkpoint and SHA sidecar. The independent monitor evaluates the full official validation set and checks every trajectory length; do not point it to the training root:

```bash
"$SST_PY" tools/monitor_epoch_eval.py --run-dir /tmp/sst_v052_r0a_full_seed42 --config v052_r0a_hot2023_full_b4 --tracker-param v052_r0a_hot2023_full_b4 --checkpoint-type SSTSAMTrackV052 --dataset-name sst_hot2023_all --save-prefix v052_r0a_final --test-root "$SST_HOT2023_VALIDATION" --sam2-root "$SAM2_ROOT" --python "$SST_PY" --gpu 2 --min-epoch 30 --max-epoch 30 --once
```

For individual sequence online smoke, the runner is `tracking/test_epoch.py --tracker_name sst_samtrack --tracker_param <config-stem> --save_name <unique-name> --dataset_name sst_hot2023_all --sequence <domain__sequence> --checkpoint_path <exact-checkpoint> --device cuda`. The metric checker is `tools/summarize_epoch_metrics.py`; its SHA check requires the matching checkpoint sidecar. `tracking/train.py` is a launcher, while `lib/train/run_training.py` exposes the seed flag directly. Drawing the inherited success/precision curves remains part of the full evaluation path; v0.5.2 plots are NOT RUN.
