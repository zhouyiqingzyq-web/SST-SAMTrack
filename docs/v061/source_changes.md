# Source changes

New: `sst_samtrack_v061/{nsra,structures,decoder,cstp,model,config}.py`; isolated E2–E6 and enhanced-CSTP YAML files; `tests/test_v061_nsra.py`, `tests/test_v061_decoder_cstp.py`; GPU and online verification tools.

Integration: `lib/config/sst_samtrack/config.py`, `lib/train/train_script.py`, `lib/train/base_functions.py`, `lib/train/actors/sst_samtrack.py`, `lib/train/trainers/base_trainer.py`, `lib/test/tracker/sst_samtrack.py`, `sst_samtrack/online.py`, and `tools/monitor_epoch_eval.py`. V061 has its own checkpoint `net_type`. Trainer permits v0.6.1 to extend only `TRAIN.EPOCH` while all other config and split metadata remain equal. v0.6 files and checkpoint loading branches were retained. `tools/mirror_verified_checkpoints.py` and its launcher provide an independent CPU-only SHA256-verified temporary backup of formal checkpoints after the observed historical output loss.

The current worktree's `.git` is an empty mounted directory, so `git status` and a local diff are unavailable. GitHub `main` was read on 2026-12-14 and was `5a7fedb16fb708321ec9554c98b8b4a9da352113` before these local edits. No upload is claimed.
