# R0c validation status

As of 2026-12-23 12:10 CST:

| Check | Status | Evidence |
| --- | --- | --- |
| Python compilation and config parsing | PASS | `SSTtrack_newenv` Python; R0c resolves with `sam_enabled=false`, `scfa_enabled=false` and empty SAM2 paths. |
| Model build without SAM2 root | PASS | 106,844,119 total and 12,538,439 trainable parameters; no SAM2, SAM injection or SCFA modules or state-dict keys. |
| Real HOT2023 B1, four Search forward/backward/update | PASS | `output/v052_r0c_no_sam_hot2023_full_b4/verify_b1.log`; 25-band sample; AQATrack 393 and ViPT 50 loaded keys; peak allocated 3729 MiB. |
| Real HOT2023 B4 mixed-domain forward/backward/update | PASS | `verify_b4.log`; observed 15/16/25 bands in one batch; nonzero gradients in active TCSA, BSSI, group decoder, matcher and head; frozen HiViT and ViPT unchanged; peak allocated 13111 MiB. |
| Strict model-state save/load and online two-frame tracking | PASS | `verify_online.log`; training-domain Red-NIR sequence `ball&mirror7`, two finite predicted boxes. This is a smoke check with pretraining only, not a performance result. |
| Full optimizer/scheduler Trainer resume from formal checkpoint | NOT RUN | A full resume validation has not been recorded. |
| 30-epoch full training | COMPLETED | `output/v052_r0c_no_sam_hot2023_full_b4/launcher.log` ends with `Finished training!`; 30 checkpoint files and SHA256 sidecars exist. |
| All 30 official validation online tests | PASS | Each epoch has a PASS status, matching metrics file, 87/87 sequences and zero exclusions. See `final_epoch_metrics.csv` for all epochs and source hashes. |
| Epoch 30 official validation online test | PASS | ALL AUC 60.39%, DP@20 82.72%; `output/v052_r0c_no_sam_hot2023_full_b4/official_validation_epoch30/epoch_0030/metrics.json`. |
| R0a epoch-30 controlled comparison | NOT RUN | The R0a monitor has only completed epochs 1–9 and is waiting for GPU 0 free memory; no R0a epoch-30 metric was found at report time. |
| R0d and N1–N8 ablations | NOT RUN | No completed controlled ablation is available. |

## Interim official validation: R0c epoch 11

The independent epoch 11 online test completed on 2026-12-22 20:23 CST: **PASS**, all 87/87 official validation sequences included, none excluded. Its checkpoint SHA256 is `e01860062fe44a69dd55c55480be266b0caa8e5de6646ee4105dc6f44ab94c16`. Source: `output/v052_r0c_no_sam_hot2023_full_b4/official_validation_epoch11/epoch_0011/metrics.json`.

| Domain | Sequences | AUC | DP@20 | OP50 | OP75 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ALL | 87 | 61.20% | 84.50% | 75.83% | 45.68% |
| Red-NIR | 11 | 46.39% | 59.34% | 55.67% | 35.87% |
| VIS | 46 | 60.56% | 85.27% | 77.18% | 39.39% |
| NIR | 30 | 67.61% | 92.56% | 81.16% | 58.91% |

This is an interim training checkpoint. The predeclared final comparison uses epoch 30; its result is reported below.

The B1/B4 checks showed missing gradients for the inherited inactive `query_temporal` branch. This branch is already unused when the Group Temporal Decoder is active. In B1, inactive domain adapters also had no gradients, as expected for a single-domain batch; B4 activated all three domain adapters. The online smoke check does not establish accuracy.

## Final checkpoint and all-epoch audit

The predeclared **epoch 30** checkpoint completed the same 87-sequence official validation online test with no exclusions. Its checkpoint SHA256 is `4640204e93e9ad55cd6d6f61c6e3702fec80041b28ebe436dc6f1aa2ef621046`.

| Domain | Sequences | AUC | DP@20 |
| --- | ---: | ---: | ---: |
| ALL | 87 | 60.39% | 82.72% |
| Red-NIR | 11 | 42.48% | 55.32% |
| VIS | 46 | 59.55% | 84.28% |
| NIR | 30 | 68.26% | 90.36% |

The independent exploratory monitors also evaluated **every epoch 1–30**. All 30 status and metrics pairs are PASS; every metrics file reports all 87 sequences and zero exclusions. `final_epoch_metrics.csv` records every score, checkpoint SHA256, metrics SHA256 and source path. The largest observed AUC and DP@20 are both at epoch 7 (63.48% and 85.57%); this is a retrospective observation and does not replace the predeclared epoch-30 comparison. R0a epoch-30 evaluation is still outstanding, so a controlled SAM2 effect cannot yet be stated. FPS, FLOPs and full Trainer optimizer/scheduler resume remain unverified.

## 2026-12-24 第一阶段增量

- `tools/diagnose_r0c_closed_loop.py`: **COMPLETED**，使用 R0c epoch30 已保存框进行 87 条官方 validation 的离线几何诊断；结果见 `output/v052_r0c_no_sam_hot2023_full_b4/r0c_epoch30_closed_loop_diagnostic.json`。
- 裁剪可见性元数据与无目标监督门控：**COMPLETED（源码/CPU语法验证）**，默认关闭，只有 `TRAIN.IGNORE_INVISIBLE_TARGET=true` 的独立配置启用。
- 独立 `v052_r0d_closed_loop_hot2023_full_b4.yaml`：**COMPLETED（配置构造验证）**，尚未训练。
- R0d 零初始化解耦尺度反馈模块：**COMPLETED（CPU 模型构造验证）**；其新增参数只在 R0d 生效，R0c checkpoint 仍按 legacy 配置恢复。
- `tools/verify_r0d_cpu.py`：**PASS**，R0d head 输出形状 `[2,4]`，尺度反馈梯度有限且非零。
- 真实 CUDA B1/B4 反向、checkpoint 恢复、在线回归和正式 R0d 训练：**NOT RUN/BLOCKED**，当前会话未获得 GPU 驱动访问权限。
