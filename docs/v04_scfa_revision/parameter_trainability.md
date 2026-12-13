# SCFA parameter and gradient report

SCFA has 58,497 trainable parameters. `q`, bias-free `k`, `v`, two LayerNorms, output projection and residual scale `alpha` are included in AdamW before training. A real four-Search Batch 4 update on physical RTX 4090 GPU 2 had finite, nonzero SCFA gradients; `q.weight` L1 parameter change was 0.0063266 and `alpha` change was 0.00009958. The full gradient and per-parameter update record is `output/v04_scfa_gpu_smoke/b4_final.log`.

The same update found frozen HiViT, ViPT and SAM parameters unchanged, while Center Head and SCFA changed. A 100-update fixed-sample run changed `scfa_q` by L1 2.4484 and `scfa_alpha` by 0.008641; a 200-sample Pilot changed them by 0.46238 and 0.001708. These are optimization checks, not proof that SCFA improves tracking accuracy. The two residual scales, SCFA `alpha` and the existing SAM injection `alpha`, can attenuate upstream gradients; the last Pilot SCFA gradient norm was 1.24e-6.
