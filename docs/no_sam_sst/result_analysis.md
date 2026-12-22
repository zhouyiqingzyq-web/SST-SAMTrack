# Results and interpretation

R0c formal training is **RUNNING**; its predeclared epoch-30 official validation is **WAITING**. An independent exploratory epoch-11 online test completed over all 87 official validation sequences: ALL AUC 61.20%, DP@20 84.50%, OP50 75.83%, OP75 45.68%. The three domain results and per-sequence records are in `output/v052_r0c_no_sam_hot2023_full_b4/official_validation_epoch11/epoch_0011/metrics.json`. Red-NIR's interim AUC (46.39%) is below VIS (60.56%) and NIR (67.61%); this identifies a domain disparity, not its cause.

The existing R0a monitor has reported epochs 1–7 over 87 official validation sequences. These are exploratory interim checkpoints. The primary SAM2 ablation comparison will use R0a epoch 30 versus R0c epoch 30 with the same official protocol. Until both evaluations complete, SAM2's effect on performance and compute remains undetermined.
