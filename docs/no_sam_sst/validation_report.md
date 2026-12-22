# R0c validation status

As of 2026-12-22 20:59 CST (log snapshot):

| Check | Status | Evidence |
| --- | --- | --- |
| Python compilation and config parsing | PASS | `SSTtrack_newenv` Python; R0c resolves with `sam_enabled=false`, `scfa_enabled=false` and empty SAM2 paths. |
| Model build without SAM2 root | PASS | 106,844,119 total and 12,538,439 trainable parameters; no SAM2, SAM injection or SCFA modules or state-dict keys. |
| Real HOT2023 B1, four Search forward/backward/update | PASS | `output/v052_r0c_no_sam_hot2023_full_b4/verify_b1.log`; 25-band sample; AQATrack 393 and ViPT 50 loaded keys; peak allocated 3729 MiB. |
| Real HOT2023 B4 mixed-domain forward/backward/update | PASS | `verify_b4.log`; observed 15/16/25 bands in one batch; nonzero gradients in active TCSA, BSSI, group decoder, matcher and head; frozen HiViT and ViPT unchanged; peak allocated 13111 MiB. |
| Strict model-state save/load and online two-frame tracking | PASS | `verify_online.log`; training-domain Red-NIR sequence `ball&mirror7`, two finite predicted boxes. This is a smoke check with pretraining only, not a performance result. |
| Full optimizer/scheduler Trainer resume from formal checkpoint | NOT RUN | A full resume validation has not been recorded. |
| 30-epoch full training | RUNNING | GPU 1; `output/v052_r0c_no_sam_hot2023_full_b4/logs/sst_samtrack-v052_r0c_no_sam_hot2023_full_b4.log`. |
| Epoch 30 official validation online test | WAITING | `output/v052_r0c_no_sam_hot2023_full_b4/official_validation_epoch30/monitor.log`; 20 GiB free-memory gate. |
| R0d and N1–N8 ablations | NOT RUN | R0c final comparison is pending. |

## Interim official validation: R0c epoch 11

The independent epoch 11 online test completed on 2026-12-22 20:23 CST: **PASS**, all 87/87 official validation sequences included, none excluded. Its checkpoint SHA256 is `e01860062fe44a69dd55c55480be266b0caa8e5de6646ee4105dc6f44ab94c16`. Source: `output/v052_r0c_no_sam_hot2023_full_b4/official_validation_epoch11/epoch_0011/metrics.json`.

| Domain | Sequences | AUC | DP@20 | OP50 | OP75 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ALL | 87 | 61.20% | 84.50% | 75.83% | 45.68% |
| Red-NIR | 11 | 46.39% | 59.34% | 55.67% | 35.87% |
| VIS | 46 | 60.56% | 85.27% | 77.18% | 39.39% |
| NIR | 30 | 67.61% | 92.56% | 81.16% | 58.91% |

This is an interim training checkpoint. The predeclared final comparison remains epoch 30, and training was still running during this test.

The B1/B4 checks showed missing gradients for the inherited inactive `query_temporal` branch. This branch is already unused when the Group Temporal Decoder is active. In B1, inactive domain adapters also had no gradients, as expected for a single-domain batch; B4 activated all three domain adapters. The online smoke check does not establish accuracy. The epoch-11 AUC and DP@20 above are interim official validation results; epoch-30 performance and FPS remain unverified.
