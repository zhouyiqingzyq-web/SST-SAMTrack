# GPU evaluation report — 2026-12-11

Formal GPU evaluation is **NOT RUN**: formal training is still running and has no formal checkpoint. An independent monitor is **RUNNING** and will evaluate each checkpoint actually saved by that training process. The inherited `tracking/test_epoch.py` accepts explicit `--device cuda`, uses the original Evaluation Runner and writes the original xywh result format. Approved GPU-visible execution ran the full independent IMEC16 test `bus` sequence with the **Pilot** checkpoint. It uses only the first-frame GT for initialization; the SST tracker ignores later per-frame `info`, including GT passed by the inherited runner.

## Automatic checkpoint evaluation

At 2026-12-11 17:53 +08:00, tmux session `sst_s20k_eval` started `output/base_plus_gpu_imec16_b4_s20k/run_epoch_monitor.sh` (monitor PID `1721446`). It polls every 15 seconds and waits for the Trainer's `.pth.tar` and `.sha256` files, then verifies the complete checkpoint hash. Each newly saved checkpoint is tested once with the original full-split `tracking/test_epoch.py` on physical GPU 1; training stays on physical GPU 2. Evaluation starts only if GPU 1 has at least 8192 MiB free. The original `extract_results` and `get_auc_curve`/`get_prec_curve` code then produce full-split AUC, DP@20, OP50, OP75, success/precision curves and per-sequence values. Status, logs and JSON results are written under `output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/epoch_XXXX/`; xywh predictions and the original `eval_data.pkl` stay under the run's `test/` directory. A failed evaluation is recorded as FAIL and does not overwrite a successful result.

The already-running Trainer was constructed with the inherited save rule, so it will save only epochs **10, 20 and 30**. Epochs 1–4 have passed without saved weights and cannot be reconstructed from logs. The user chose to preserve this run, evaluate its saved checkpoints, then launch a separate fresh 30-epoch run retaining and evaluating **every epoch**. The new config `base_plus_gpu_imec16_b4_s20k_each_epoch.yaml` differs from the live config only by `TRAIN.SAVE_EVERY_EPOCH: true`; its output root is `output/base_plus_gpu_imec16_b4_s20k_each_epoch/`. Tmux session `sst_s20k_each_epoch_queue` waits for the existing training and all three evaluations to pass, checks at least 20 GiB free disk space, then starts the new training on physical GPU 2 and its own epoch evaluator on physical GPU 1. The new run is **QUEUED**, not yet running. Its queue log is `output/base_plus_gpu_imec16_b4_s20k_each_epoch/queue.log`.

The metric formula was checked against the existing one-sequence Pilot cache: AUC `6.97927999%`, DP@20 `21.37404442%`, matching the earlier reported rounded diagnostic values. This does not validate a formal checkpoint, which has not yet been saved. Repeated measurements on the independent test split are reported as an epoch-wise evaluation series; they should not be used to tune the model or select a checkpoint for an unbiased final benchmark.

The configured independent IMEC16 test root was discovered successfully with **35 sequences and 16,574 frames**. Each full-split evaluation runs sequentially on GPU 1. If a later checkpoint arrives before the preceding evaluation finishes, it remains saved and is evaluated next; no checkpoint is discarded.

| Diagnostic check | Actual result |
| --- | --- |
| GPU online sequence | Physical GPU 2, `SSTtrack_newenv`, 131 frames, exit 0; result `output/gpu_pilot/test/tracking_results/sst_samtrack/base_plus/sst_hot2020/gpu_pilot_bus/bus.txt`. |
| Original one-sequence metric code | AUC **6.98%**, DP@20 **21.37%** from `print_results`; cached data and PDF curves in `output/gpu_pilot/test/result_plots/gpu_pilot_bus_diagnostic/`. |
| Future-frame isolation | `tools.check_online_causality --device cuda` with the full Pilot epoch-2 checkpoint: replacing frame 3 with zeros left frames 1–2 boxes exactly equal; online anchor and history bounds passed. |
| Scope | Engineering diagnostic after only 200 sampled Pilot examples; no formal accuracy, FPS or benchmark claim. Test split shares some sequence names with train, although the audited sampled frame hashes did not match. |

The G6 run command was:

```bash
CUDA_VISIBLE_DEVICES=2 SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2 SST_HOT2020_TEST=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test SST_SAVE_DIR=/data/zhouyiqing/tmp/SST-SAMTrack/output/gpu_pilot /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tracking/test_epoch.py --tracker_name sst_samtrack --tracker_param base_plus --save_name gpu_pilot_bus --dataset_name sst_hot2020 --sequence bus --num_gpus 1 --threads 0 --checkpoint_path output/gpu_pilot/checkpoints/train/sst_samtrack/base_plus_gpu_pilot/SSTSAMTrack_ep0002.pth.tar --device cuda
```

After the revised 20,000-sample run produces its epoch-30 checkpoint, set `SST_SAVE_DIR=output/base_plus_gpu_imec16_b4_s20k` and `SST_HOT2020_TEST` to the independent IMEC16 test root, then use:

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
export SST_HOT2020_TEST=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test
export SST_SAVE_DIR=output/base_plus_gpu_imec16_b4_s20k
export SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2
export CUDA_VISIBLE_DEVICES=2
PY=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
CKPT=output/base_plus_gpu_imec16_b4_s20k/checkpoints/train/sst_samtrack/base_plus_gpu_imec16_b4_s20k/SSTSAMTrack_ep0030.pth.tar

# One sequence, then full independent test split. Both require a real checkpoint.
$PY tracking/test_epoch.py --tracker_name sst_samtrack --tracker_param base_plus --save_name imec16_s20k_ep0030 --dataset_name sst_hot2020 --sequence bus --num_gpus 1 --threads 0 --checkpoint_path "$CKPT" --device cuda
$PY tracking/test_epoch.py --tracker_name sst_samtrack --tracker_param base_plus --save_name imec16_s20k_ep0030 --dataset_name sst_hot2020 --num_gpus 1 --threads 0 --checkpoint_path "$CKPT" --device cuda

# Original AUC, DP@20 and success/precision curves from saved xywh results.
$PY -c 'from lib.test.analysis.plot_results import print_results, plot_results; from lib.test.evaluation import get_dataset, trackerlist; d=get_dataset("sst_hot2020"); t=trackerlist("sst_samtrack", "base_plus", "sst_hot2020", "imec16_s20k_ep0030"); print_results(t,d,"imec16_s20k_ep0030",plot_types=("success","prec")); plot_results(t,d,"imec16_s20k_ep0030",plot_types=("success","prec"))'
```

The `base_plus` test parameter constructs the same architecture and strictly loads the full SST checkpoint; it does not reload base weights. The online tracker uses the initial GT and then the previous prediction. Formal results and curves are expected under `output/base_plus_gpu_imec16_b4_s20k/test/`. Formal AUC, DP@20, FPS, per-sequence values and GPU peak memory remain **NOT RUN**. FPS must be reported with an explicit GPU synchronization and timing boundary after execution; the inherited runner's unsynchronized timing is insufficient for a model-only GPU FPS claim.
# v0.3 evaluation status (2026-12-12)

The original sections below describe v0.2 evaluation. A v0.3 Pilot checkpoint completed the inherited GPU online Evaluation Runner on the **training-internal** five-sequence split: AUC 17.33%, DP@20 24.76% (`output/v03_v6_g2_internal_val/metrics.json`). This is a 200-sample diagnostic. No v0.3 final-test AUC, DP@20 or FPS has been measured. The original 35-sequence IMEC16 test split must not be used to tune v0.3 architecture or epoch selection.

