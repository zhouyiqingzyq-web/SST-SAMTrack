# Validation of the implicit-slot revision

All commands below ran in `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python` on 2026-12-12. Existing GPU 2 legacy training and GPU 1 legacy evaluation were left running. The ordinary Codex sandbox has no CUDA device access; the short real GPU updates used approved sandbox-external execution on physical GPU 1.

| Check | Status | Observed result |
| --- | --- | --- |
| Syntax and configuration construction | PASS | `REVISION=implicit_slot`, `HISTORY=3`, two groups, four ViPT blocks |
| Six unit cases | PASS | 15/16/25 masks, invalid-band NaN isolation, query gradients, prefix and online equivalence, empty/partial history identity, BF16 query attention |
| Full model one-Search | PASS | Finite prediction `[1,4]` |
| Full model four-Search | PASS | Four finite Center Head outputs; online one-step history length 1 |
| Reference box independence | PASS | Fixed cropped inputs; q, group weights and final prediction max differences all exactly 0.0 for two distinct boxes |
| Complete model backward | PASS, CPU T=2 | Finite scalar loss 0.25047; nonzero new TCSA, visual query, spectral query, beta, gamma and head gradients |
| Optimizer groups | PASS | 236 trainable tensors, 8,926,979 scalars, each covered once |
| Legacy v0.4 checkpoint | PASS | Epoch 1 checkpoint strict load, 776 state keys |
| Revised real GPU B1 four-Search | PASS | 25-band NIR, loss 0.63972, IoU 0.89184; six core gradient groups true, frozen HiViT unchanged, Head updated, peak 4,247 MiB; `output/v04_implicit_revision_gpu_smoke/b1_retry.log` |
| Revised real GPU B2 mixed domains four-Search | PASS | VIS 16-band plus Red-NIR 15-band in one batch; loss 2.96924, IoU 0.46351; six core gradient groups true, frozen HiViT unchanged, Head updated, peak 7,808 MiB; `output/v04_implicit_revision_gpu_smoke/b2.log` |
| Revised real GPU B4 four-Search | NOT RUN | GPU 1 also hosts the ongoing evaluator and GPU 2 hosts legacy training |
| Revised 100-step fixed real-sample overfit | PASS | 100 updates, Loss 5.12946 → 2.07503, IoU 0.28999 → 0.60738; 4,565,206,016 peak allocated bytes; `output/v04_implicit_revision_overfit_gpu1/overfit_gpu_report.json` |
| Revised 200-sample Pilot | PASS | Batch 2, 200 independently sampled real samples, 100 updates, 31.75 s, 8,310,833,664 peak allocated bytes; `output/v04_implicit_revision_pilot_gpu1/pilot_gpu_report.json` |
| Revised checkpoint restore and update | PASS | Strict model/optimizer/scheduler restore at epoch 1/global step 100; one real update reached epoch 2/step 101; `output/v04_implicit_revision_resume_gpu1/resume_gpu_report.json` |
| Revised three-domain online path | PASS, diagnostic | Pilot epoch 1 checkpoint, original GPU runner on training-internal Red-NIR `whitecup3` 425 frames, VIS `automobile4` 201, NIR `car13` 145; original metric extractor reports AUC/DP@20 71.35/96.71, 55.06/75.62, 80.13/99.31 respectively. Files: `output/v04_implicit_revision_pilot_gpu1/online_check/` |
| Revised formal 30-epoch Batch 2 run | RUNNING | Physical GPU 1, launcher PID 923947, worker PID 923948; `output/v04_hot2023_implicit_slot_b2_gpu1/`; first observed log epoch 1 iteration 150/10000 with finite loss |
| Revised official evaluation | NOT RUN | No revised formal epoch checkpoint exists yet |

The first GPU attempt failed at `.cuda()` before any update because the new temporal helper was named `_apply`, shadowing PyTorch's internal `nn.Module._apply`. It was renamed to `_attend_valid`; both retry runs passed. The first resume diagnostic completed its update and saved epoch 2, but its probe used `beta_raw` as the representative SCTM parameter; that scalar did not change in this one step. A direct checkpoint comparison found that visual/spectral Query and other SCTM parameters did change. The probe now uses the visual Query for this topology, and a copied epoch-1 checkpoint was restored in a separate directory for a passing retry. Original Pilot files were retained.

The complete model CPU checks used random model parameters and tensors. The GPU checks loaded 393 AQATrack and 50 ViPT state entries through the existing audited transfer functions plus SAM2 Tiny. Single random-batch losses and the three single-video Pilot metrics are diagnostics, **not** formal generalization results. No revised 30-epoch model AUC or DP@20 exists. The legacy v0.4 run and its live evaluation belong to a different topology.
