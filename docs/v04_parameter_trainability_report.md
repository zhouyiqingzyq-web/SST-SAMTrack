# v0.4 parameter trainability

Counts from constructing the four-block/Tiny model in `SSTtrack_newenv` are recorded in `v04_parameter_counts.json`.

| Component | Total parameters | Trainable parameters |
| --- | ---: | ---: |
| TCSA | 356,977 | 356,977 |
| HiViT | 65,953,152 | 0 |
| Spectral ViT and input map | 28,699,648 | 348,160 |
| ViT-to-native map | 99,968 | 99,968 |
| Two BSSI stages | 143,556 | 143,556 |
| GroupFusion | 462,338 | 462,338 |
| SAM2.1 prior | 27,219,136 | 0 |
| SAM prior injection | 100,033 | 100,033 |
| SCTM-Query | 2,745,227 | 2,744,707 |
| Center Head | 4,704,645 | 4,704,645 |
| **Full model** | **130,484,681** | **8,960,385** |

The full total also includes the standalone `deep_scale` parameter. The 520 unused SCTM time-bias values are frozen. The inherited optimizer builder checked that each trainable parameter appears in exactly one group. Real GPU Batch 1 and mixed-domain Batch 2 steps produced finite, nonzero gradients in TCSA, BSSI, ViT input mapping, SAM adapter, SCTM and Center Head. A frozen HiViT parameter remained unchanged after optimizer updates. The frozen SAM and ViPT trunks remain in the autograd path so upstream adapters can receive gradients.
