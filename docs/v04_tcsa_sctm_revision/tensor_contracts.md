# Revised tensor contracts

| Value | Shape | Source |
| --- | --- | --- |
| Template/Search | `[B,25,128,128]` / `[B,T,25,256,256]` | Original sampler and processing; invalid bands padded before collation |
| Band mask/domain | `[B,25]` / `[B]` | Per sample; 15, 16 or 25 valid bands |
| Native template windows | `[B,23,64,128]` | Conv3D plus spectral-window attention |
| Valid windows | `[B,23]` | All three physical bands valid; 13/14/23 true windows |
| Implicit template query/spatial attention | `[B,128]` / `[B,64]` | Masked window mean then learned spatial pooling |
| Tracking/spectral Search tokens | `[B,T,256,512]` / `[B,T,256,128]` | BSSI, SAM injection, group fusion |
| Learned visual/spectral queries | `[4,512]` / `[4,128]` | Global trainable embeddings; no ROI position meaning |
| Search target tokens | `[B,T,4,512]` / `[B,T,4,128]` | One shared spatial attention for both values |
| SCTM output | `[B,T,256,512]` | Prefix histories only; exact input on empty rows |

The old topology's `template_box`, ROI Anchor and anchor-bearing `HistoryState` remain available only under `REVISION: legacy`. The new topology's `TemporalHistory` stores visual/spectral pre-temporal tokens, frame ID and validity, without a box.
