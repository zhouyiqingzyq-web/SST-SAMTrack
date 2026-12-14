# v0.6 staged experiment plan

1. **P1 decoder control:** three old soft HiViT groups and three Search frames; separate native, enhanced ViPT, SAM and template memory; GN head with GT-center training. B1/B2/B4 and 200-item Pilot passed.
2. **P2 NSRA:** two independent dynamic Top9/Top3 real-band heads; retain all bands in native/ViPT. Mixed-mask and localization-only correlation gradients passed; 200-item Pilot passed.
3. **P3 BSSA:** synchronized ViPT↔HiViT and ViPT↔SAM interactions at Hiera block 2/9. Later Hiera/FPN consumption and real B1/B4 passed.
4. **P4 CSTP:** 3 groups × 4 query tokens, fixed `[B,12,256]` recursive state, three-Search train unroll and causal online step. B1/B4, 100-step overfit, 200-item Pilot, Trainer resume and three-domain online diagnostic passed.
5. **P5 full model:** adds selected-band identity to P3 BSSA and USSTD. Real B1/B2/B4, online parity, corrected 200-item Pilot, 100-step real-sample overfit, Trainer resume and three-domain online diagnostics passed. Formal 30-epoch training started on GPU 2 in `output/v06_hot2023_full_b4/`. Official validation remains NOT RUN until a formal checkpoint is available.

All formal choices use a train-derived development split if needed. Official HOT2023 validation is test only. Do not infer improvement from v0.5 metrics, one-step loss or Pilot training loss. Formal config `v06_hot2023_full_b4.yaml` retains 10,000 sampled items/epoch, 30 epochs and every-epoch checkpoints. The projected checkpoint footprint is about 20.8 GiB; 44 GiB was free at launch on 2026-12-14. Monitor free space as training advances.
