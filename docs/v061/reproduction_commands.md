# Reproduction commands

Run from `/data/zhouyiqing/tmp/SST-SAMTrack` with `SSTtrack_newenv` Python. The chosen physical GPU must have enough free memory and output storage.

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
export SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2
PY=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
$PY -m unittest discover -s tests -p 'test_v061_*.py' -v
CUDA_VISIBLE_DEVICES=3 $PY tools/verify_v061_real.py --batch 4 --config experiments/sst_samtrack/v061_e6_top12_progressive6_agg_b1.yaml
CUDA_VISIBLE_DEVICES=3 $PY tools/verify_v061_online.py --config experiments/sst_samtrack/v061_e6_top12_progressive6_agg_b1.yaml
```

The completed Pilot used `v061_e6_pilot_b4`, output `output/v061_e6_pilot_b4`, and the inherited `tracking/train.py` entry. Its configuration is now set to two epochs after the verified 1→2 resume. Re-running the exact command resumes and exits because both epochs are complete:

```bash
CUDA_VISIBLE_DEVICES=3 $PY tracking/train.py --script sst_samtrack --config v061_e6_pilot_b4 --save_dir output/v061_e6_pilot_b4 --mode single --use_wandb 0
```

The launched 30-epoch formal baseline uses the independent `v061_e6_hot2023_full_b4.yaml` and `output/v061_e6_hot2023_full_b4`:

```bash
CUDA_VISIBLE_DEVICES=3 $PY tracking/train.py --script sst_samtrack --config v061_e6_hot2023_full_b4 --save_dir output/v061_e6_hot2023_full_b4 --mode single --use_wandb 0
```

The independent final-epoch monitor was launched for GPU 0:

```bash
$PY tools/launch_v061_final_eval.py --config v061_e6_hot2023_full_b4 --run-dir output/v061_e6_hot2023_full_b4 --gpu 0 --min-epoch 30 --max-epoch 30
```

A separate CPU-only checkpoint mirror is active. Its verified copies are under `/tmp/SST-SAMTrack-v061-checkpoint-mirror/v061_e6_hot2023_full_b4/`:

```bash
$PY tools/launch_v061_checkpoint_mirror.py
```

All three processes are already running. Do not launch duplicates against the same output directories. No v0.6.1 official validation result exists yet.
