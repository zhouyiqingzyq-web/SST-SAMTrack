# SCFA GPU output snapshot

Snapshot taken 2026-12-13 20:36 CST while training and validation evaluation were still running.

- Archive: `scfa_non_checkpoint_2026-12-13_2036.tar.xz`
- Files in archive: 867
- Archive size: 7,514,636 bytes
- SHA-256: `bb6a6b07d7eafa0e25efdcc224bb9da74af3e95f2ff4944689bff24c1a36e8a7`
- Excluded: the entire `checkpoints/` directory, including every model weight.
- Contents: training logs, launch metadata, pretrained mapping, epoch evaluation logs and metrics available at snapshot time, tracking results, and evaluation plots/data.

Extract with `tar -xJf scfa_non_checkpoint_2026-12-13_2036.tar.xz -C <destination>`.

This is a point-in-time archive. Evaluation results written after 20:36 CST require a later sync.
