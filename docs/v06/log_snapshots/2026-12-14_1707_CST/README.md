# v0.6 GPU run log snapshot

Captured at 2026-12-14 17:07 CST from the running v0.6 experiment. `snapshot_manifest.json` lists every archived source path, byte count and SHA-256, plus each archive checksum. Extract from the repository root with `tar -xzf <archive>.tar.gz`; archive paths start with `output/`.

The snapshot contains v0.6 training, diagnostic, monitor and evaluator logs plus status, metrics and launch metadata. Epochs 1–3 completed full 87-sequence HOT2023 validation at capture time. Epoch 4's `test.log` and the formal training log were still growing; their archived copies are time-point snapshots. Checkpoint weights, prediction files, plots and caches are excluded.

Official completed metrics are also available as readable JSON under `output/v06_hot2023_full_b4/epoch_eval_01_29_retry/epoch_NNNN/metrics.json` in this commit. The live server output remains the source for later epochs.
