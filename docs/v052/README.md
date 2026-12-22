# SST-SAMTrack v0.5.2 engineering record

This version is based on the actual local v0.5.1 implementation. The official HOT2023 `training` directory is the complete training pool; the official `validation` directory is reserved for independent online evaluation. No internal development split is used. Historical versions, checkpoints, and logs remain in place.

Current status as of 2026-12-22 14:55 CST: R0a official full training is COMPLETED with 30 epoch checkpoints. Its independent official-validation monitor is RUNNING on physical GPU 0; epochs 1–6 passed across all 87 sequences, and epoch 7 was running at snapshot time. These interim epoch metrics are exploratory; epoch 30 remains the predeclared final checkpoint. R1b has B1/B4 real-data updates and a 100-step fixed-sample optimization check. R2a is a fixed-factor control. R3b has a real B1 update. R2b has a paired-view data/model/online route, CPU geometry checks, one real B1 update and a two-frame online smoke on GPU 3; B2/B4 and formal training remain NOT RUN. R4–R7 are NOT IMPLEMENTED.

Read [validation_report.md](validation_report.md) for exact evidence and [experiment_plan.md](experiment_plan.md) before starting any long experiment.
