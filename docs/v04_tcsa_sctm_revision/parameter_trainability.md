# Parameter state for the implicit-slot candidate

Constructed in `SSTtrack_newenv` with four ViPT blocks and SAM2.1 Tiny, without loading pretrained tensors for this counting check.

| Module | Total | Trainable |
| --- | ---: | ---: |
| TCSA, including implicit condition | 372,594 | 372,594 |
| HiViT | 65,953,152 | 0 |
| Spectral ViT | 28,699,648 | 348,160 |
| ViT-to-native | 99,968 | 99,968 |
| BSSI | 143,556 | 143,556 |
| Group fusion | 462,338 | 462,338 |
| SAM prior | 27,219,136 | 0 |
| SAM injection | 100,033 | 100,033 |
| New query temporal | 2,696,204 | 2,695,684 |
| Center Head | 4,704,645 | 4,704,645 |
| **Complete model** | **130,451,275** | **8,926,979** |

The 520 disabled time-bias table values remain allocated in the inherited SCTM. The optimizer builder covered all 8,926,979 trainable scalars once, in one active parameter group (236 tensors, LR 1e-4). Frozen HiViT, ViPT blocks and SAM prior remain in the forward path. The new implicit condition and learned visual/spectral queries have no pretrained source and require fresh training.
