# SCFA validation, 2026-12-13

All Python execution used `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`, PyTorch 2.7.0+cu126. CUDA runs used physical RTX 4090 GPU 1 or 2 through approved sandbox-external execution. Ordinary Codex sandbox commands cannot see `/dev/nvidia*`; this is an execution isolation difference, not evidence of server driver failure.

| Gate | Status | Evidence |
| --- | --- | --- |
| SCFA contracts and old implicit revision | PASS | Seven SCFA tests, six existing implicit tests; includes BF16, conditional attention, alpha=0 identity and indexed grid ordering |
| Old and new strict model reconstruction | PASS | `tools/verify_v04_scfa_checkpoint.py`; real old epoch-1 checkpoint strict load and SCFA state/config strict in-memory reconstruction |
| Full-model residual influence and identity | PASS | Same Pilot weights: active SCFA versus `alpha=0` changed a four-Search output by up to 0.00044012; `alpha=0` versus SCFA-disabled model had maximum absolute error 0.0 for pre-temporal fusion, spectral context and all four Search Head outputs on GPU 1; one forward called SAM prior twice, SCFA twice and each ViPT block once; `output/v04_scfa_identity_gpu1.log` |
| Real four-Search B1/B2/B4 | PASS | `output/v04_scfa_gpu_smoke/`; B1/B2 were run before removal of the mathematically redundant key bias. The final bias-free topology passed B4 with 15/16/25 bands in one batch, Loss 1.31534, IoU 0.72217, 15,082 MiB peak allocated; frozen HiViT/ViPT/SAM unchanged |
| Fixed real-sample overfit | PASS | 100 GPU updates; Loss 3.42327→0.89885 and IoU 0.45514→0.73353; `output/v04_scfa_overfit_gpu1/overfit_gpu_report.json` |
| 200 real-sample Pilot | PASS | Batch 2, 100 updates, 26.17 s, 8,324,577,792 peak allocated bytes; `output/v04_scfa_pilot_gpu1/pilot_gpu_report.json` |
| Checkpoint restore and continued update | PASS | Epoch 1/global step 100 restored with AdamW and scheduler; one real update reached epoch 2/step 101; `output/v04_scfa_pilot_gpu1/resume_gpu_report.json` |
| Three-domain internal online tracking | PASS, diagnostic | Pilot epoch 1: Red-NIR `whitecup3` 425 frames AUC/DP@20 69.48/95.29%; VIS `automobile4` 201 frames 55.84/75.12%; NIR `car13` 145 frames 82.36/99.31%. Per-video JSON files are `output/v04_scfa_pilot_gpu1/online_*_metrics.json` |
| Formal 30-epoch Batch 4 training | RUNNING | `output/v04_hot2023_implicit_slot_scfa_b4_gpu2/`; GPU 2 showed 17,069 MiB used and 82% utilization; epoch 1 iteration 50/2500 was logged |
| Official HOT2023 validation | NOT RUN | Requires a completed formal SCFA epoch checkpoint; internal Pilot metrics above are not official results |

The Pilot first and final losses belong to different random samples and are not convergence evidence. The original v0.4 implicit-slot epoch 1–10 official validation evaluations were completed separately and do not measure SCFA. No formal SCFA improvement is claimed.
