# Source changes and independent controls

| Change | Actual source | Purpose | Control |
|---|---|---|---|
| strict v0.5.2 route | `sst_samtrack_v052/{model,config}.py`; `lib/train/train_script.py`; `lib/test/tracker/sst_samtrack.py` | Separate class/checkpoint and prevent mixed version switches | v0.5.1 E0 route |
| official training | seven `experiments/sst_samtrack/v052_*.yaml`; `lib/train/base_functions.py` | Force 109-sequence training and no val loader | historical configuration archived |
| completed-step coverage | `lib/train/data/sampler.py`; `lib/train/coverage_v052.py`; `lib/train/trainers/ltr_trainer.py` | Record exact sampled sequence and frames after each optimizer step | no effect on model input/loss |
| checkpoint-consistent coverage | `lib/train/trainers/base_trainer.py`; `lib/train/coverage_v052.py` | Store exact coverage state in v0.5.2 checkpoint and restore a stale sidecar to checkpoint epoch | v0.5.2 only |
| R2b paired-view processing | `sst_samtrack_v052/processing.py`; `lib/train/base_functions.py`; Actor | Emit independent image-relative wide crop, local/wide extents, padding and flip metadata; supervise common-grid GT | inherited local-view parity and empty-target CPU checks |
| R2b geometry | `sst_samtrack_v052/dual_view_geometry.py`; `sst_samtrack/online.py` | Align local cells in image coordinates and map wide-grid boxes back to image | synthetic roundtrip and two-frame online smoke |
| R2b dense fusion | `sst_samtrack_v052/{dual_view_fusion,model}.py` | Template-to-wide attention and coordinate-aligned local residual on every wide grid cell, one shared Head | wide-only gradient CPU check; real B1 update, B2/B4 pending |
| R1a | `lib/train/actors/sst_samtrack.py` | Compare GT-center-conditioned regression, with predicted IoU logged separately | R0a |
| R1b | `sst_samtrack_v052/losses.py`; Actor | Direct legal GT-cell size/offset supervision; clip edge heatmap peak | R0a |
| R2a | `v052_r2a_hot2023_full_b4.yaml` | Fixed factor 6 at same 256 size | R0a factor 4 |
| R3a/b | v0.5.1 `spectral_matching.py` selected by new config; Actor loss for R3b | Reuse real multi-part attention and optional BCE loss | R0a/R3a |

The common Head, inherited local `sample_target` crop, online Hann decode, and box clipping remain in use. R2b adds a context-wide output grid and its inverse box mapping. R4–R7 model code has not been claimed. No prior version source or checkpoint has been overwritten.
