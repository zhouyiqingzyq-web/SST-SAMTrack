# v0.6 tensor contracts

| Tensor | Shape | Meaning |
| --- | --- | --- |
| Template | `[B,25,128,128]` | Native padded cube, band mask `[B,25]` |
| Search | `[B,3,25,256,256]` | Three causally ordered training slots |
| HiViT groups | `[B,3,256,512]` per Search | P1 soft groups; P2 onward real-band Top9 |
| Native / ViPT | `[B,256,128]` each | Low native and deep enhanced spectral source |
| SAM | `[B,256,256]` | P1/P2 use existing prior; P3 onward stage-interacted Hiera/FPN |
| Template identity | `[B,64,128]` | Initial independent native template |
| Decoder / maps | `[B,256,256]`, `[B,1/2/2,16,16]` | Center/size/offset |
| Predicted box | `[B,4]` | Normalized `cx,cy,w,h` |
| P2 HiViT / SAM indices | `[B,3,3]` / `[B,3]` per pair | Valid real bands, same Z/X indices within pair; overlap across branches allowed |
| P2 continuous context | `[B,64/256,128]` for Z/X | Per-band patch tokens mixed by each relation matrix |
| P4 recursive state | `[B,12,256]` | Three groups × four queries; updated by current inputs and previous state only |

All three Search predictions are supervised. GT center is used by the Actor for regression-cell selection only; no GT box enters the model. P2 onward adds `CG_WEIGHT × Lcg`, where `Lcg` averages both heads and all pair instances. P4 onward uses a fixed 12-token recursive state. `stage=full` also passes selected band indices into BSSA and USSTD; padded bands remain masked in NSRA and native encoding.
