# R0c architecture and tensor contracts

The R0c input is a padded native tensor `[B,25,H,W]`, a valid-band mask `[B,25]`, and domain IDs `[B]`. Training uses one 128×128 template and four 256×256 searches. Valid native bands remain in sensor order. The implicit TCSA produces two three-channel pseudo-colour views per image and native tokens of dimension 128. Template and search native grids contain 64 and 256 tokens respectively.

HiViT processes the two views with shared weights; ViPT processes one shared native path. The two BSSI interactions operate before HiViT main blocks 5 and 12. Final per-group search features are `[B,T,2,256,512]`; native/spectral search tokens are `[B,T,256,128]`. Group fusion and the inherited group temporal decoder produce the 512-channel 16×16 Center Head input. The head's center, size and offset outputs use the inherited R0a loss and online decoding.

`V04TemplateState.sam_prior`, `SpectralTemplateV04.sam_weights` and `.sam_image` are `None` in R0c. The returned feature pack has no `sam_template` or `sam_search` keys. R0c rejects SCFA, direct SAM fusion, alternate SAM adapters, dynamic groups and alternate decoders. No SAM2 module, checkpoint or root is needed for construction or online inference.

Only R0c has been implemented. TSSC, ASTI and SST-CD are planned as separate candidates and are **NOT RUN**. Their tensor and causal contracts must be established after the R0c final comparison; no benefit is assumed.
