# v0.5 code, conversation and non-checkpoint output snapshot

Snapshot made 2026-12-14 about 10:05 Asia/Shanghai for the private `zhouyiqingzyq-web/SST-SAMTrack` repository.

- Archive: `v05_noncheckpoint_2026-12-14_1005.tar.xz`
- SHA-256: `c7f0b51860bc79475f64387ebe2b81284899a5bc984843de64a7825e5f47ffcd`
- Compressed size: about 3.2 MiB; 510 archive entries, including directory entries.
- Included: the full v0.5 formal training log and launch log, pretrained mapping reports, completed epoch 1–4 HOT2023 validation metrics and per-sequence prediction files, monitor/status logs, v0.5 GPU smoke logs, Pilot non-checkpoint logs, and TensorBoard events.
- Excluded: all `checkpoints/` contents, all pretrained weights, original HSI images and GT files, generated Matplotlib caches, and the live epoch 5 `test.log` because that file was changing during snapshot creation. The archive contains no `.pth.tar` file.
- Epoch 5 was **RUNNING** when this snapshot was made; epochs 6–30 were not yet evaluated. Their future logs and metrics are not in this snapshot and require a later sync.

The corresponding code is stored as ordinary source files in this commit, and the v0.5 request/response summary is in `qa_record_2026-12-14.md`. The archive does not provide model weights; its metric JSON files include checkpoint SHA-256 values for matching to retained server checkpoints.

Inspect without extracting: `tar -tJf docs/v05/v05_noncheckpoint_2026-12-14_1005.tar.xz`. Extract to a new empty directory only, not over a live experiment output directory.
