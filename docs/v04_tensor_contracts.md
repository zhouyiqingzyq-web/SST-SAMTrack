# v0.4 tensor contracts

**Version note:** The table below is the legacy v0.4 contract. The box-free candidate's query and history contracts are in [v04_tcsa_sctm_revision/tensor_contracts.md](v04_tcsa_sctm_revision/tensor_contracts.md).

| Tensor | Shape | Meaning |
| --- | --- | --- |
| Template | `[B,25,128,128]` | Native bands in sensor order, zero padded after Processing |
| Search | `[B,4,25,256,256]` | Four crops for the same video/target sample |
| `band_mask` | `[B,25]` | First 15, 16, or 25 true entries by domain |
| `domain_id` | `[B]` | Red-NIR 0, VIS 1, NIR 2 |
| Template native tokens | `[B,64,128]` | 8 × 8 Conv3D spectral-window aggregate |
| Search native tokens | `[B,256,128]` | 16 × 16 Conv3D spectral-window aggregate |
| HiViT joint tokens | `[B × 4 × G,320,512]` | 64 Template + 256 Search, `G=2` |
| Shared spectral ViT tokens | `[B × 4,320,768]` | Prefix blocks 0–3, no RGB patch embedding or CE pruning |
| Group fusion output | `[B,4,256,512]` | Shared Center Head and SCTM input |
| Spectral context | `[B,4,256,128]` | Enhanced native state for SCTM |

The three-window Conv3D kernel and stride are `(3,16,16)` and `(1,16,16)`. Window attention runs along the spectral-window axis at each spatial patch. A window is valid only when all three input bands are valid. Invalid channels are set to zero before convolution; invalid windows receive zero attention and aggregation weight. Every valid band must belong to at least one valid triplet.

Red-NIR PNG data are a 4 × 4 mosaic with the last cell unused. Decoding retains the first 15 cells in their original physical order. VIS uses all 16 cells of a 4 × 4 mosaic. NIR uses all 25 cells of a 5 × 5 mosaic. The source PNG values are scaled by 1023. GT coordinates are in the decoded image coordinate system; the inspected files did not require an additional mosaic-cell division.

`TrackingSampler` adds `band_mask`, `domain_id`, and `num_bands` after STARKProcessing and before LTRLoader collates samples. The Actor refuses v0.4 batches without these fields. Domain metadata are explicit at evaluation; the `sst_hot2023_all` runner uses the domain carried by each Sequence. Wavelength information is not present in the audited local HOT2023 files, so the optional model argument is unused and no wavelengths are invented.
