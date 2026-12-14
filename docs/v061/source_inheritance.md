# Source inheritance

| Component | Audited local source | v0.6.1 action |
| --- | --- | --- |
| Dynamic grouping | `lib/models/csstrack/csstrack.py`, `BandSelection` and `Band_selection_attn` | Retained 1×1 projection, GAP, cross-frame 32-D MHA, ReLU and Gram ordering; generalized 15/16/25, masks, Top-12, per-sample normalization. |
| Native CG | `lib/train/actors/csstrack.py` | Restored native-image self-expression MSE with per-image valid-band normalization. |
| BSSA and Hiera injection | `sst_samtrack_v06/bssa.py` and `sst_samtrack_v06/model.py` | Reused without changing stage boundaries or residual logic. |
| Original CSTP | `sst_samtrack_v06/cstp.py` | Reused as the default independent control. |
| Head | `sst_samtrack_v06/usstd.py` | Reused `DenseCenterHead` and GT-center supervision. |
| Multi-source decoder | `sst_samtrack_v06/usstd.py`, PyTorch `TransformerDecoderLayer` | Separate 6-layer standard PyTorch implementation and complete memory. |
| Data, sampler, Actor, trainer, online crop | Current inherited CSSTrack integration under `lib/train`, `lib/test`, `sst_samtrack/online.py` | Preserved with version routing and CG logging. |

External public reference repository commits beyond those vendored in this workspace were not verified in this pass; no unsupported inheritance claim is made.
