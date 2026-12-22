# Trainability and compute evidence

The constructed R0c model has 106,844,119 total parameters, including 12,538,439 trainable parameters. The frozen HiViT and ViPT parameters were unchanged after a real optimizer step in the B1 and B4 checks. TCSA, both BSSI prompts, group decoder, spectral matcher and Center Head each received nonzero gradients and updates in the mixed-domain B4 check. All three domain adapters were activated by the observed 15/16/25-band batch.

Peak allocated GPU memory was 3729 MiB for B1 and 13111 MiB for B4 during the isolated one-step checks. These are PyTorch allocated-memory figures, not total device occupancy. Full-model FLOPs and steady-state online FPS are **NOT RUN**; neither is inferred from the training log's FPS.
