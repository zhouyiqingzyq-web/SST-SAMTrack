# GPU training execution report — 2026-12-11

Approved execution outside the ordinary Codex sandbox sees physical GPU 2. The mandatory interpreter was `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python` (PyTorch `2.7.0+cu126`, CUDA 12.6); `CUDA_VISIBLE_DEVICES=2` maps it to logical `cuda:0`. The GPU gates used the inherited `TrackingSampler` → `STARKProcessing` → `LTRLoader` → `SSTSAMTrackActor` → `LTRTrainer` path with 1 Template + 4 Search, frozen Hiera/FPN and trainable TCSA/BSSI/SCTM/Center Head.

| Stage | Status | Actual evidence |
| --- | --- | --- |
| CUDA matrix forward/backward | PASS | 512×512 CUDA matrix product, finite backward gradients and synchronization; see `gpu_environment_report.md`. |
| G1 Batch 1 | PASS | One real four-search update and full checkpoint restore in `output/gpu_gate_b1`; TCSA/BSSI/SCTM/Center Head gradient norms `0.0116814/0.00137427/0.000934265/0.126695`; frozen trunk had no gradients. Peak allocated `2,511,717,888` bytes. |
| G1 Batch 2 | PASS | One real four-search update and checkpoint restore in `output/gpu_gate_b2`; corresponding gradient norms `0.0106031/0.00160426/0.000500859/0.137025`; peak `4,686,109,696` bytes. |
| G2 Batch 4 | PASS | `output/gpu_gate_b4.console.log`: one real update, all four module gradients finite and nonzero, checkpoint restored; peak `9,074,708,480` bytes. |
| G2 Batch 8 | PASS | `output/gpu_gate_b8.console.log`: same checks passed; peak `17,745,440,768` bytes. |
| G2 Batch 16 | NOT RUN | Batch 8 already allocates 17.75 GB and physical GPU 2 has 24.56 GB total with another 2.35 GB process; extrapolated Batch 16 exceeds available VRAM. No OOM is claimed. |
| G3 fixed-sample overfit | PASS | `output/gpu_overfit/overfit_gpu_report.json`: 100 real-sample updates; total Loss `9.960424→0.060406`, IoU `0.143020→0.973903`; all four modules had finite nonzero final gradients and parameter updates; frozen trunk unchanged; peak `2,594,727,936` bytes. Same processed batch was repeated, so this tests learning capacity, not generalization. |
| G4 200-sample Pilot | PASS | `output/gpu_pilot/pilot_gpu_report.json`: Batch 2, 200 independently sampled real examples, 100 updates, 40.7055 s, peak `4,770,496,512` bytes; all core parameters updated and checkpoint plus SHA sidecar saved. Initial/final stochastic-batch Loss `7.220397/2.308946` are not a convergence curve. |
| G5 resumed update | PASS | `output/gpu_pilot/resume_gpu_report.json`: restored epoch 1, global step 100, scheduler last epoch 1 and four representative AdamW step counters at 100; one further real update produced global step 101 and epoch-2 checkpoint. Base weights were not reloaded. |
| G6 independent online GPU diagnostic | PASS for chain | Pilot epoch-2 checkpoint tracked all 131 frames of IMEC16 **test** `bus` through `tracking/test_epoch.py`; causal prefix replacement check passed on GPU. Results and one-sequence diagnostic curves are under `output/gpu_pilot/test/`; see `gpu_evaluation_report.md`. |

The fresh G1 checkpoint metadata records exact SAM2.1 Base-Plus Hiera/FPN load `306/306` and AQATrack CenterPredictor tail `69` keys. ViPT was audited separately: 69 compatible standalone CenterPredictor tail keys, zero TCSA/prompt transfer; it was intentionally disabled in the main run because it overlaps AQATrack's target keys. Exact source hashes and mappings remain in `pretrained_weight_report.md`.

## Reproducible gate commands

The gates were executed with these options on physical GPU 2 under the approved GPU-visible mode. The actual Batch 4/8, overfit and Pilot invocations redirected console output to the named `output/*.console.log` files; the resume invocation omitted unused base-checkpoint environment variables. The block below is a reproducible equivalent, not a claim that each command was typed verbatim. Do not rerun into the same output paths.

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
export SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2
export SAM2_CHECKPOINT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2/checkpoints/sam2.1_hiera_base_plus.pt
export AQATRACK_CHECKPOINT=/data/zhouyiqing/tmp/samurai/CSSTrack_SAM2/CSSTrack-HOT2020/pretrained_models/AQATrack-ep150-full-256.pth.tar
export SST_HOT2020_TRAIN=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/train
export SST_HOT2020_TEST=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test
export CUDA_VISIBLE_DEVICES=2
PY=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python

# G1: one update and strict checkpoint restoration for batch 1 and 2 (PASS).
$PY -m tools.verify_trainer_resume --config experiments/sst_samtrack/base_plus_gpu_smoke.yaml --data-root "$SST_HOT2020_TRAIN" --output output/gpu_gate_b1 --batch-size 1 --device cuda
$PY -m tools.verify_trainer_resume --config experiments/sst_samtrack/base_plus_gpu_smoke.yaml --data-root "$SST_HOT2020_TRAIN" --output output/gpu_gate_b2 --batch-size 2 --device cuda

# G2: Batch 4 and 8 passed; Batch 16 was not run because available VRAM is insufficient.
for b in 4 8; do
  $PY -m tools.verify_trainer_resume --config experiments/sst_samtrack/base_plus_gpu_smoke.yaml --data-root "$SST_HOT2020_TRAIN" --output "output/gpu_gate_b${b}" --batch-size "$b" --device cuda
done

# G3: one fixed processed real batch, 100 optimizer updates.
$PY -m tools.run_gpu_stages --stage overfit --config experiments/sst_samtrack/base_plus_gpu_overfit.yaml --data-root "$SST_HOT2020_TRAIN" --output output/gpu_overfit

# G4/G5: 200 real samples, then restore and perform one further update.
$PY -m tools.run_gpu_stages --stage pilot --config experiments/sst_samtrack/base_plus_gpu_pilot.yaml --data-root "$SST_HOT2020_TRAIN" --output output/gpu_pilot
$PY -m tools.run_gpu_stages --stage resume --config experiments/sst_samtrack/base_plus_gpu_pilot.yaml --data-root "$SST_HOT2020_TRAIN" --output output/gpu_pilot
```

The pilot YAML uses Batch 2, 200 samples in epoch 1, and reserves epoch 2 for a single resumed update. The commands above describe the executed gates; do not rerun them against the same output paths because that would overwrite diagnostic artifacts.

## Formal run

The first formal attempt used Batch 4, four searches, 30 epochs and 60,000 samples per epoch. It stopped during epoch 1 at iteration 4150/15000; PIDs `1301974` and `1301978` have exited and no checkpoint was saved. Its original YAML is preserved at `output/base_plus_gpu_imec16_b4/config_60000_snapshot.yaml`, with logs left in the original output directory. No continuation or completion is claimed for that attempt.

The requested replacement changes only `DATA.TRAIN.SAMPLE_PER_EPOCH` from 60,000 to 20,000 in `base_plus_gpu_imec16_b4.yaml`. A matching `base_plus_gpu_imec16_b4_s20k.yaml` gives the new run an isolated TensorBoard series. Batch 4, four searches, 30 epochs, AdamW, LR and other model settings are retained. The new schedule has 5,000 training optimizer updates per epoch, 150,000 planned updates in total, versus 15,000 and 450,000 in the first attempt. This schedule difference must be disclosed in comparisons.

```bash
bash /data/zhouyiqing/tmp/SST-SAMTrack/output/base_plus_gpu_imec16_b4_s20k/run.sh
```

Status at 2026-12-11 15:50:40 +08:00: **RUNNING** in dedicated tmux session `sst_imec16_b4_s20k`; wrapper PID `1456341`, launcher PID `1456345`, training PID `1456346`. The original Trainer log `output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log` reached epoch 1 iteration `500/5000`, with finite running-average Loss `3.01894` and IoU `0.42635`. These are early training statistics, not completed-model scores. The live process used physical GPU 2 (14,915 MiB total used including the pre-existing process; 61% utilization at the observation), and its console recorded SAM2 306 and AQATrack 69 transferred keys. Launcher log: `output/base_plus_gpu_imec16_b4_s20k/launcher.log`; TensorBoard: `tensorboard/train/sst_samtrack/base_plus_gpu_imec16_b4_s20k/`; future checkpoints: `output/base_plus_gpu_imec16_b4_s20k/checkpoints/train/sst_samtrack/base_plus_gpu_imec16_b4_s20k/`. The inherited Trainer saves at epochs 10, 20 and 30. No new formal checkpoint exists yet. `run.sh` writes `exit_status.txt` and `finished_at.txt` on process exit. Baseline CSSTrack regression remains NOT RUN.

Inspect the live run from the real terminal without altering it:

```bash
tmux ls
ps -o pid,ppid,stat,etime,args -p 1456341,1456345,1456346
tail -n 5 /data/zhouyiqing/tmp/SST-SAMTrack/output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader
```

## Queued all-epoch run

The user requested retaining and evaluating every epoch. The current live Trainer cannot retroactively save epochs already passed or pick up a newly added in-memory save flag. Therefore the current run remains untouched and its monitor evaluates each checkpoint it actually saves (epochs 10, 20 and 30). A separate fresh run is **QUEUED** in tmux session `sst_s20k_each_epoch_queue`, with queue log `output/base_plus_gpu_imec16_b4_s20k_each_epoch/queue.log`. It will start only after the current training exits successfully, all three existing checkpoint evaluations report PASS, and at least 20 GiB is available on the destination filesystem. The new run uses `base_plus_gpu_imec16_b4_s20k_each_epoch.yaml`, the original training entry, Batch 4, four searches, 20,000 samples per epoch and 30 epochs. Its sole configuration difference from the live run is `TRAIN.SAVE_EVERY_EPOCH: true`. It will write checkpoints for epochs 1–30 under `output/base_plus_gpu_imec16_b4_s20k_each_epoch/checkpoints/train/sst_samtrack/base_plus_gpu_imec16_b4_s20k_each_epoch/`; a second monitor will evaluate each completed checkpoint on physical GPU 1. No new training iteration or metric is claimed until these queued jobs actually run.

The largest observed SST checkpoint is about 341 MB; 30 retained checkpoints require roughly 10.2 GB plus logs and test results. At queue preparation the filesystem reported about 49 GB free. The queue checks free space again immediately before launch.

At 2026-12-11 17:58:34 +08:00 the original training PID `1456346` was still advancing at epoch 5 iteration `2200/5000`; the evaluator PID `1721446` was waiting for its first saved checkpoint and the queue was waiting for both jobs to finish. No AUC or DP@20 for a formal checkpoint had been produced yet.
# v0.3 continuation (2026-12-12)

This file's original sections describe v0.2. v0.3 uses separate `output/v03_*` directories. The inherited Trainer completed a V1 one-update smoke and a full V6 G=1 one-update smoke on physical GPU 1. Real V6 G=2 B=1/2/4 gradient/update checks, 100 fixed-sample updates, 200 independently sampled examples, and checkpoint resume plus one further update passed. Exact losses, gradients, peak allocated memory and checkpoint paths are in `v03_validation_report.md` and `output/v03_*/**/*report.json`. V1 formal 30-epoch tracking-prior training is **RUNNING** in `tmux sst_v03_v1_imec16` on physical GPU 1; v0.3 V2–V6 formal runs and final test have not started, and no v0.3 paper metric is claimed.

## v0.3 group-center follow-up (2026-12-12)

The first V6 G=2 Pilot checkpoint produced nearly identical learned spectral groups on a real processed IMEC16 template. `tools/audit_v03_group_projection.py` compared the old projection equation with the revised smooth-center equation using the same sample and preserved checkpoint hashes: pair cosine `0.99999976` versus `0.150598` after the revised model's 100-step diagnostic. The revised center and target-conditioned shift both received finite nonzero gradients in `output/v03_v6_g2_diverse_center_gradient_gate/report.json`; HiViT and SAM probes remained frozen. Repeated fixed-sample overfit passed (`7.636425→0.699628` Loss; `0.124344→0.758282` IoU). A fresh 200-sample original-Trainer Pilot passed on physical GPU 1 in `output/v03_v6_g2_diverse_pilot`, followed by a full checkpoint restore and one additional update (global step `200→201`). Pilot runtime was `82.03` seconds, peak allocated memory `3,922,177,024` bytes. V2, V3 and V5 also passed one real four-Search original-Trainer update after disabling unused TCSA subbranches. These are engineering gates, not formal validation or final-test scores.

The optional original-CSSTrack HiViT input normalization is now checkpointed in the model config. The raw-input V1 run continues unchanged, while a normalized V1 control is **RUNNING** in `tmux sst_v03_v1_norm_imec16` on physical GPU 1 with original Trainer PID `3774638`. Its output is `output/v03_v1_norm_imec16/`, configuration `experiments/sst_samtrack/v03_v1_norm_imec16.yaml`, train log `logs/sst_samtrack-v03_v1_norm_imec16.log`, and checkpoint directory `checkpoints/train/sst_samtrack/v03_v1_norm_imec16/`. Its GPU 3 five-sequence internal-validation monitor is `tmux sst_v03_v1_norm_internal_val`. At observation, epoch 1 reached iteration `1100/5000` with finite running-average Loss `1.78878` and IoU `0.63781`; these early train values are not a generalization result. The normalized V6 full model also passed a real four-Search gradient gate, 100 fixed-real-sample updates (Loss `3.267648→0.314753`, IoU `0.310097→0.921787`), a 200-sample Pilot (200 updates, `98.48` seconds, `3,919,425,536` peak allocated bytes), and full GPU resume plus one update to global step 201. Evidence is in `output/v03_v6_g2_norm_*` and `docs/v03_validation_report.md`.


## v0.3 V6 逐轮保存重启（2026-12-12）

用户要求停止原 `v03_v6_norm_imec16` 作业并改为每个 epoch 保存 checkpoint。原训练在第 5 轮约 1100/5000 iteration 停止，尚无该运行的 checkpoint；原输出、日志和配置均保留。仅向已核实属于该作业的进程组 `3830177` 及旧监控进程组 `4077502` 发送 SIGTERM，未触碰其他 GPU 进程。

新配置：`experiments/sst_samtrack/v03_v6_norm_imec16_each_epoch.yaml`，仅将 `TRAIN.SAVE_EVERY_EPOCH` 从 `false` 改为 `true`；训练样本数仍为每轮 20000，Batch=4，30 轮。独立运行目录：`output/v03_v6_norm_imec16_each_epoch`，入口脚本：该目录下 `run.sh`。实际使用 `SSTtrack_newenv` Python 和物理 GPU 2，从头训练。环境日志验证 CUDA 前向和反向均有限。核查时训练 PID `4084559`，第 1 轮已持续产生迭代日志；状态 **RUNNING**，尚未生成第一轮 checkpoint。已有同结构 checkpoint 约 468 MB，30 轮估计约 14 GB；重启前磁盘可用约 37 GiB。

### 2026-12-12 14:52 进程中断与恢复

原长运行命令会话中的训练和监控进程在没有 `exit_status.txt` 的情况下消失。最后完整 checkpoint 是第 1 轮，SHA-256 sidecar 与文件实算值一致；训练日志停在第 2 轮约 1500/5000。中断原因尚未由日志证明，不能视为正常训练完成。已通过用户级 systemd 服务 `sst-samtrack-v03-each-epoch-train.service` 从第 1 轮 checkpoint 恢复；入口日志出现 `SST-SAMTrack v0.3 resume found; base weights skipped` 以及新的第 2 轮迭代。中断前第 2 轮未保存的参数更新不能恢复，故从该轮起重新训练。
