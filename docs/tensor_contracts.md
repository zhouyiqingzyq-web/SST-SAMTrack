# Tensor contracts — v0.2 implementation

| Object | Shape | Coordinates / rule |
|---|---|---|
| Template HSI | `[B,25,128,128]` | Native 15/16/25 bands padded to 25; `band_mask[B,25]` marks real bands. |
| Search HSI | `[B,T,25,256,256]` | Input slot order preserved; default target `T=4`. Inherited `TrackingSampler` supplies four searches with replacement; real CPU batches of size 1 and 2 passed. |
| Template box | `[B,4]` | Crop normalized `xyxy`; only initial target GT. |
| TCSA projected image | `[B,3,H,W]` | Learned target-conditioned projection, then SAM2 normalization in the backbone. |
| TCSA native pyramid | Four NCHW maps | Independent native spectral path; invalid bands are masked. |
| Hiera/FPN fusion | Template `[B,256,8,8]`; search `[B*T,256,16,16]` | Stride 16 for 128/256 input; checked on CPU Tiny. |
| Pre-temporal `J`,`S` | `[B,T,256,16,16]`, `[B,T,128,16,16]` | Searches are flattened to `B*T` for shared encoding, then restored. |
| Preliminary boxes | `[B*T,4]` | Shared original CenterPredictor, no search GT, Hann `cal_bbox`, detached; head BatchNorm temporarily in eval mode. |
| Anchor and search ROI tokens | `[B,4,256/128]`, `[B,T,4,256/128]` | 2×2 box ROI from pre-temporal `J/S`; box coordinates detached, feature values differentiable. |
| Joint context mask | `[B,T,(T+1)*4]` | Anchor plus other search slots; own slot excluded, known duplicate frame IDs masked. No cross-batch context. |
| SCTM output | `[B,T,256,16,16]` | Joint bidirectional train mode; online uses anchor and strictly older FIFO entries with shared weights. |
| Final head maps | `[B*T,1/2/2,16,16]` | Original CSSTrack score is already sigmoid-clamped; size sigmoid-clamped; offset raw. |
| Final boxes | Per slot `[B,4]` | Crop normalized `cxcywh`; `forward_clip` returns a list in original search slot order. |
| Actor loss boxes | `[T*B,Q,4]` | Search-major then batch-minor order, matching `search_anno.reshape(-1,4)`; `Q=1` for the inherited head. |
| Online state | Anchor + at most 4 recent entries | History tokens are from pre-temporal grids and final predicted boxes, appended only after localization. |

Training supervision uses GT crop boxes and all search slots. The registered Actor uses CSSTrack's focal, GIoU, and L1 terms without its model-specific `cg_res` loss. A batch-two pairing test and real update validated Actor flattening. Native data uses original geometric transforms but replaces RGB-only intensity/normalization operations.
