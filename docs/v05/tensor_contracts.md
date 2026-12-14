# v0.5 tensor contracts

| Tensor | Shape | Source/use |
| --- | --- | --- |
| Template / Search | `[B,25,128,128]` / `[B,T,25,256,256]` | Cmax padding after original crop/augmentation; valid mask `[B,25]` |
| Search frame IDs | `[B,T]` | Real IDs from sampler; increasing for new full-training configs; duplicates cannot serve as history |
| HiViT groups | `[B,T,2,256,512]` | Distinct groups retained after BSSI and SAM injection |
| Template/Search spectral | `[B,T,64,128]` / `[B,T,256,128]` | Same deep native plus ViPT representation |
| SAM Search prior | `[B,T,256,256]` | One encoder pass per image, shared across groups |
| Group target tokens | visual `[B,T,2,4,512]`, spectral `[B,T,2,4,128]` | Shared spatial softmax attention per visual/spectral pair |
| History | per group up to 3 earlier slots × 4 tokens | Query requires `frame_id(history) < frame_id(current)` |
| Final Head feature | `[B*T,512,16,16]` | Original CenterPredictor, stride 16 |

Query attention logits use FP32 softmax and a nonnegative `softplus(beta)` spectral cosine term. Empty memory returns the exact input group feature. The temporal branch returns an **increment**, so late fusion adds `Gate(Fg,Sx) * (decoded-Fg)` without double-counting the static group feature. The matching auxiliary BCE loss is disabled by default (`MATCH_LOSS_WEIGHT=0`). `gt_center` regression uses GT only inside training loss; inference still decodes from predicted score, size and offset maps.
