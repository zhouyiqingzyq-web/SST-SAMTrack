# R0c baseline audit

Status: **R0c training RUNNING; official validation NOT RUN** (2026-12-22 CST).

## Source and assets

- The GitHub `main` branch was read through the GitHub application on 2026-12-22. Its HEAD was `ed2cfdcd6d40bbb0b61e4b0d7da2b5d7c9dfbc92`.
- The local `.git` directory is empty, so a local commit or whole-tree equality check is unavailable. The local v0.5.2 source and R0a YAML were inspected directly. No historical configuration, checkpoint or log was overwritten.
- R0a's formal output remains under `/tmp/sst_v052_r0a_full_seed42`. Its official validation monitor reported epochs 1–7 PASS over 87 sequences; epoch 2 AUC 62.94%, DP@20 85.38%. These interim results are exploratory. The predeclared comparison is epoch 30.
- R0a uses 109 official HOT2023 training sequences, 1 Template + 4 Search, Batch 4, 10000 sampled items per epoch, 30 epochs, and no training-time validation loader. Three domains have 15, 54 and 40 training sequences; official validation has 11, 46 and 30 sequences.

## Actual R0a forward route

`sst_samtrack_v052.model.SSTSAMTrackV052` inherits v0.5.1, v0.5 and v0.4. Implicit TCSA generates two pseudo-colour groups and native 128-dimensional spectral tokens. AQATrack HiViT encodes each group; four ViPT blocks encode the native token path. Two BSSI stages exchange HiViT and spectral information. The v0.4 base additionally constructed SAM2, extracted template/search SAM features and injected them into HiViT before its final blocks, even though optional late direct SAM fusion was disabled. v0.5 Group Temporal Decoder, Late Group Fusion and Spectral Matcher feed the 512-channel Center Head. R0a YAML does not enable the v0.5.1 dynamic groups, alternate SAM adapter or USSTD decoder.

## R0c single-variable change

R0c keeps the inherited R0a graph and protocol, except all SAM-specific modules and input paths are absent. It retains TCSA, two groups, native encoder, HiViT, ViPT, both BSSI stages, Group Temporal Decoder, Late Group Fusion, Spectral Matcher and Center Head. R0c starts from the same AQATrack and ViPT source checkpoints, not from an R0a trained checkpoint. The no-SAM switch defaults to `true` for old configurations and is `false` only in R0c.

The `output/v052_r0c_no_sam_hot2023_full_b4` directory contains all new training and test artifacts. The official validation is reserved for an online test of the predeclared epoch 30 checkpoint; it is not used for optimization or model selection.
