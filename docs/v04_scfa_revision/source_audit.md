# Source and checkpoint audit for SCFA

SCFA itself is a new local implementation and has no migrated source checkpoint. `SAMSpatialPrior` retains the existing SAM2.1 Hiera/FPN constructor and audited loader in `sst_samtrack/backbone.py`; `StagedTrackingHiViT` and the Center Head retain the AQATrack transfer; `SpectralViTEncoder` retains the first four ViPT block transfer. The real GPU single-step script reported 393 AQATrack keys and 50 ViPT keys loaded, plus the existing SAM2 Tiny source path from the YAML. These counts are loader reports, not a claim of full-source-network coverage.

The original BSSI `SAMTrackingInjection`, source dataset/sampler/processing/Actor/Trainer, evaluation runner and metric extractor remain in use. The code changes are limited to the new adapter, optional SAM FPN grid return, a configuration switch, BSSI stage-2 wiring, strict evaluation-config comparison and diagnostic probes. Historical v0.4 checkpoint epoch 1 from `output/v04_hot2023_implicit_slot_b4_s10k_gpu2/` loaded with `strict=True` and no SCFA state keys. SCFA-enabled state and configuration also reconstructed with `strict=True` in memory; the Pilot checkpoint subsequently restored through the real Trainer.

This report does not infer upstream license terms or exact source commits from loader counts. See the existing v0.4 source and pretrained reports for their separate provenance audit.
