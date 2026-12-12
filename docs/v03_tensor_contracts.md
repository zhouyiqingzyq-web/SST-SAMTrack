# v0.3 implemented tensor contracts

The inherited Actor provides `template_images[1,B,C,H,W]`, `search_images[T,B,C,H,W]` and normalised template `xywh`. It pads native bands to `Cmax=25`, converts the initial template box to `xyxy`, and calls the model with Z `[B,25,128,128]`, X `[B,T,25,256,256]`, `band_mask[B,25]`. Default `T=4`; frame IDs are optional. The model returns one dictionary per Search, then the Actor concatenates predictions in Search-major order to match GT `[T*B,4]`.

| Tensor | Actual shape at B,T,G,Cmax=1,4,2,25 | Rule |
| --- | --- | --- |
| TCSA group weights | `[1,2,3,25]` | Masked softmax over valid bands; shared by template and searches. |
| Template / search groups | `[1,2,3,128,128]` / `[4,2,3,256,256]` | Searches folded as `B*T` only around per-image encoding. |
| Conv3d windows | Z `[B,Cmax-2,64,128]`; X `[B*T,Cmax-2,256,128]` | Invalid adjacent-band triplets are masked before spectral aggregation. |
| Native spectral context | Z `[1,64,128]`; X `[4,256,128]` | Every spatial patch aggregates valid spectral windows. |
| Per-group HiViT joint tokens | `[4,320,512]` | `direct` layout: 64 template tokens then 256 search tokens. |
| SAM FPN prior, when enabled | Z `[1,64,256]`; X `[4,256,256]` | Official Hiera/FPN stride-16 level selected by inherited audited wrapper. |
| BSSI prompt states | visual `[4,320,512]`, spectral `[4,320,128]` | Exact aligned `direct` Z/X layout; injected before blocks 5 and 12. |
| Group fusion | visual `[1,4,256,512]`, spectral `[1,4,256,128]` | Learnable group softmax; no cross-batch reduction. |
| Template anchor | visual `[1,4,512]`, spectral `[1,4,128]` | Initial GT box is used only on independent template features. |
| Search query tokens | visual `[1,4,4,512]`, spectral `[1,4,4,128]` | Both values use the same GT-free attention weights. |
| Final feature / maps | `[4,512,16,16]`, score `[4,1,16,16]`, size/offset `[4,2,16,16]` | Inherited CenterPredictor; per-slot box `[B,4]` normalized `cxcywh`. |

V1 fixed three-band input is a controlled tracking-prior baseline and does not consume the native full-band encoder. V2 learns multiple projections but deliberately leaves the native residual out. V3–V6 retain the independent native spectral path. The online history uses pre-temporal query tokens; it is updated only after the final predicted box and never reads current/future GT. Search frame IDs are optional, with default joint bidirectional training and no temporal position bias.

With `HIVIT_INPUT_NORM=true`, each `[B,G,3,H,W]` group (or V1 `[B,3,H,W]`) is transformed by the original three-channel mean `[0.485,0.456,0.406]` and std `[0.229,0.224,0.225]` immediately before the shared HiViT. The flag is part of the saved `V03Config`; checkpoints without it default to `false`. Native `[B,C,H,W]` and the SAM-specific three-channel image are not transformed by this HiViT step. SAM's own pixel mean/std remain inside its frozen encoder wrapper.
