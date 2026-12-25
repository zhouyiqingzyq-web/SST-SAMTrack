# GitHub upload manifest — 2026-12-25

Uploaded to `zhouyiqingzyq-web/SST-SAMTrack/main` after the R0c no-SAM phase1 changes.

Included:
- R0d closed-loop configuration and center-scale feedback source.
- Target visibility metadata and invisible-target loss gating.
- Offline R0c center/scale/search coverage/Hann diagnostic tool and epoch-30 JSON result.
- CPU contract verification tool.
- Phase1 implementation and validation reports.

Validation performed locally:
- Python compilation passed.
- R0d configuration construction passed.
- R0d center/scale head output and nonzero finite gradient passed.
- R0c epoch30 offline diagnostic completed over 87 official validation sequences.

Excluded intentionally:
- Checkpoints and SHA256 sidecars.
- Raw HOT2023/IMEC data.
- Large binary plot/cache files and the 15GB local output tree.
- These remain local under `output/` and are referenced by their reproducible paths in the reports.
