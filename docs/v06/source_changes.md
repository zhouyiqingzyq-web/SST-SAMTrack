# v0.6 source changes

- `sst_samtrack_v06/usstd.py`: separate visual/native/ViPT/SAM/template source projections, standard two-layer Transformer decoder, GN Center/Size/Offset head.
- `sst_samtrack_v06/model.py`: versioned P1 model; existing v0.4 backbone frontend with three groups and separate dense sources; no P1 history.
- `sst_samtrack_v06/nsra.py`: P2 shared per-band descriptors, independent HiViT/SAM correlation heads, stable masked Top9/Top3, real-band gather, masked self-expression and continuous patch context. The P2 model recomputes pair-conditioned template groups and SAM features.
- `sst_samtrack_v06/bssa.py`: actual Hiera Tiny stage runner at block 2/9 and same-snapshot HiViT/ViPT/SAM bidirectional attention; stage updates enter subsequent backbone blocks and FPN. `stage=full` adds selected-band identity.
- `sst_samtrack_v06/cstp.py`: 3×4 target queries, group-specific spectral cross-attention, 12-token recursive causal state shared by joint training and online step.
- `sst_samtrack_v06/config.py`, `pretrained.py`: strict model metadata and AQATrack HiViT-only exact mapping. Original AQATrack CenterPredictor cannot map to the new GN head.
- `lib/config/sst_samtrack/config.py`, `lib/train/train_script.py`, `lib/train/base_functions.py`, `lib/train/actors/sst_samtrack.py`, `lib/test/tracker/sst_samtrack.py`: versioned training/test construction and original HOT2023 loader/Actor integration.
- `sst_samtrack_v04/model.py`: only for `stage=p1_usstd`, exposes low native source and skips unused group fusion. Existing v0.4/v0.5 branch retains its former execution.
- `sst_samtrack/online.py`: v0.6 only uses no Hann and zero boundary margin; older versions keep their original behavior.
- `experiments/sst_samtrack/v06_p1_*`, `v06_p2_*`, `v06_p3_*`, `v06_p4_*`, `v06_hot2023_full_*`: staged three-Search configs and independent outputs.

P1–P4 remain independent controls. `stage=full` includes real-band identity in BSSA and USSTD. This is an executable full candidate, but formal training and validation metrics are **NOT RUN**.
