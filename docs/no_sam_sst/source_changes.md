# R0c source changes

- `sst_samtrack_v04/model.py`: optional SAM construction and feature path, with default-on backward compatibility. No-SAM skips template/search prior extraction, SCFA, injection and SAM feature-pack entries.
- `sst_samtrack_v04/spectral.py`: reuse the v0.3 `use_sam` switch. The implicit template encoder skips SAM-only pseudo-colour weights and image.
- `sst_samtrack_v04/config.py`, `sst_samtrack_v052/config.py`, `sst_samtrack_v052/model.py`: strict R0c configuration and checkpoint reconstruction. Old v0.5.2 checkpoints receive only the known default-on field.
- `lib/config/sst_samtrack/config.py`: registered `MODEL.V04.SAM_ENABLED`, default `true`.
- `lib/train/train_script.py`: AQATrack and ViPT remain mandatory; SAM2 checkpoint and transfer report are conditional.
- `lib/train/trainers/base_trainer.py`, `lib/test/tracker/sst_samtrack.py`: no-SAM resume/test avoids dereferencing a missing prior; historical training configuration gains the known default-on switch during strict comparison.
- `tools/verify_v052_real.py`, `tools/verify_v052_r0c_online.py`: real-data gradients, strict state-dict roundtrip and online smoke checks.
- `tools/monitor_epoch_eval.py`: SAM2 root argument is optional only for the exact R0c experiment.
- `experiments/sst_samtrack/v052_r0c_no_sam_hot2023_full_b4.yaml`: independent R0c formal experiment. All output paths are under project `output`.
