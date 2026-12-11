# Experiment plan

This plan follows v0.2. Original CSSTrack `1 template + 4 search` sampling, jitter, crop, optimizer, schedule and evaluator are now connected for the native 16-band CPU path. They require GPU, held-out and original-baseline regression before formal experiments. The contiguous-frame diagnostic loader remains for smoke tests only.

1. Pin an official SAM2.1 commit and install it in an isolated CUDA environment; verify `sam2.__file__`, checkpoint hash, exact wrapper parity at 128 and 256, and GPU forward/backward.
2. Audit official train/validation/test splits and all frames for 15, 16, and 25 bands. Resolve six IMEC25 training annotation mismatches without silent truncation. Confirm sensor scales, band order, wavelength metadata, and 25-band annotation coordinate scale.
3. Complete 100-step real-sample overfit and 200-sample GPU pilot. Inspect module gradient/update norms, convergence and NaNs. Use a fixed evaluation sequence and checkpoint resume with optimizer/scheduler state.
4. Run closed-loop online evaluation using only the first-frame GT; report AUC, DP@20, FPS with GPU synchronization, memory, and per-sequence results.
5. Compare B0 original CSSTrack, B1 DaSSP-Net, B2 SAM2 box-prompt baseline, B3 fixed-projection SAM2 encoder, A1 learnable projection, A2 target conditioning, A3 native spectral path, A4/A5 BSSI directions, A6 bidirectional BSSI, T1 ordinary temporal attention, T2 spectral bias, and optional T3 compatible SAM2 temporal initialization. Match data, head, schedule and evaluation where the architecture allows. Do not claim temporal SAM2 transfer until semantic/head/layout compatibility is proven.
6. Test T4 joint bidirectional versus parallel causal (with real frame IDs), T5 context dropout 0 versus 0.1, and T6 online anchor-only versus history K=1/4/8. Quantify the training preliminary-box versus online final-box context shift on real sequences.

No numerical accuracy target is assumed. The current CPU probe is not a pilot or overfit experiment.
