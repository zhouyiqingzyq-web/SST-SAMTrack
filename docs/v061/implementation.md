# Implementation and tensor contracts

`sst_samtrack_v061/nsra.py` projects compact valid 15/16/25-band inputs with independent 1×1 convolutions and shared 32-D, eight-head attention. The projection is applied after GAP; `tests/test_v061_nsra.py` checks forward and backward equivalence against Conv-then-GAP. Physical positions are recovered after count-partitioned mixed-batch computation. The off-diagonal Gram matrix is normalized per sample for ranking, then row-normalized for self-expression and Context. Top-12 is discrete; localization gradients use the continuous Context path.

`FeaturePack` uses per Template–Search pair tensors: HiViT Search `[B,3,256,512]`, Native and ViPT Search `[B,256,128]`, SAM Search `[B,256,256]`, Native Template `[B,64,128]`, HiViT Template `[B,3,64,512]`, ViPT Template `[B,64,128]`, SAM Template `[B,64,256]`, group indices `[B,3,3]` and `[B,3]`. The decoder requires 12 temporal tokens `[B,12,256]`. Training flattens `[batch,search]` in that order; online uses search count one.

Alignment uses source and role embeddings, actual 16×16 or 8×8 learned positions, group embeddings, ordered three-band embeddings and temporal-slot embeddings. Temporal tokens have no spatial position. The same branch adapter is shared by its Template and Search tokens. No box or future frame enters the model's temporal state.

The enhanced CSTP is optional (`CSTP_MODE=enhanced`). `CSTP_SPATIAL_DEPTH` and `CSTP_TEMPORAL_DEPTH` default to 1+1; separate 2+1 and 2+2 configurations are provided. The full v0.6.1 baseline keeps `CSTP_MODE=original` for a controlled decoder comparison.

The inherited official HOT2023 training loader was checked against the manifest: Red-NIR 15 sequences, VIS 54, NIR 40 (109 total). It samples three Search slots per item, with 10,000 items per formal epoch. Official validation is a separate 87-sequence online test set and is not part of this training loader.
