# Source and inheritance audit

| Source | Revision use | Status |
| --- | --- | --- |
| `sst_samtrack_v04/spectral.py` | Adds implicit template pooling; retains 3D windows, window attention and domain adapters | Implemented |
| `sst_samtrack_v03/spectral.py` | Retains smooth-centre projection equations; explicit ROI statistics remain in legacy only | Checked locally |
| `sst_samtrack_v04/implicit_temporal.py` | New learnable spectral/visual query and anchor-free prefix history | Implemented |
| `sst_samtrack/temporal.py` | Reuses original SCTM attention/ConvFFN, applying it only to rows with real history | Public module unchanged |
| `sst_samtrack_v04/model.py` | Routes by revision; old path preserved | Implemented |
| Actor and `OnlineTracker` | Do not pass template box to the revised model; keep GT crop and loss protocol | Implemented |
| HiViT, ViPT ViT, BSSI, SAM2 and Center Head | Existing v0.4 modules unchanged | Existing implementation |

External CSSTrack, AQATrack, DaSSP-Net, ViPT, SSTtrack, ODTrack and SAM2 source commits have **not** been re-audited for this revision. Existing v0.4 pretrained mapping reports still describe inherited backbone and head transfer; the new implicit condition and queries are randomly initialized.
