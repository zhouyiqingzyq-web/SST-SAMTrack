# Independent experiments

R0a is the SAM2 full-training control. R0c changes only SAM2 removal. Both use the predeclared epoch 30 checkpoint for primary official validation comparison; interim per-epoch tests are descriptive.

After R0c finishes and the source references are audited, add independent candidates: N1 target-conditioned cross-backbone interaction, N2 anchor-conditioned spectral temporal interaction, N3 spectral-spatial-temporal decoder, N4 shallow spatial detail for scale, N5 variable-band consistency, N6 parameter-efficient backbone adaptation, N7 dual-view context, and N8 full-frame candidate path. Test N1+N2 separately for complementarity. Integrate only candidates supported by real comparisons into R0d-Full. Keep sampling, losses, splits and test rules fixed for each controlled comparison.

Current status: R0c **RUNNING**, N1–N8 and R0d-Full **NOT RUN**. Reference-code audit and official performance analysis are **NOT RUN**; no external architecture is claimed as implemented.
