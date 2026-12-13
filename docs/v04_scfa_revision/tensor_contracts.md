# SCFA tensor contracts

| Tensor | Template | Search | Origin |
| --- | --- | --- | --- |
| Native deep spectrum `S` | `[B*T,64,128]` | `[B*T,256,128]` | Reverse-updated ViPT plus native low-level residual |
| SAM FPN prior `P` | `[B*T,64,256]` | `[B*T,256,256]` | `pyramid[2].flatten(2).transpose(1,2)` |
| SCFA attention | `[B*T,64,64]` | `[B*T,256,256]` | Spectral query, SAM key/value |
| Adapted prior | `[B*T,64,256]` | `[B*T,256,256]` | Residual SAM tokens |

Template and Search remain separate SCFA calls. Their outputs concatenate to 320 tokens and broadcast to `G=2` shared HiViT group paths. Spatial order is row-major; the model checks FPN grid sizes `(8,8)` and `(16,16)` against native spectral tokens. The focused test verifies indexed 2D grid flattening, Template/Search offset, group broadcast and Search grid recovery. FP32 attention logits/softmax are computed with autocast disabled. SCFA rejects nonfinite values and token/feature mismatches.
