# v0.4 SCFA revision

This candidate adds a Spectral-Conditioned Foundation Adapter (SCFA) inside the second BSSI stage. It is enabled only by `MODEL.V04.SCFA_ENABLED`; the existing `implicit_slot` model and checkpoints remain separate. The model still uses one Template, four Search crops, two shared HiViT groups, four ViPT blocks, frozen SAM2 Tiny and one Center Head.

Implementation: `sst_samtrack_v04/spectral_sam_adapter.py`; integration: `sst_samtrack_v04/model.py`. See [architecture](architecture.md), [contracts](tensor_contracts.md), [source audit](source_audit.md), [trainability](parameter_trainability.md), [validation](validation_report.md) and [experiment plan](experiment_plan.md).

The SCFA experiment uses `experiments/sst_samtrack/v04_hot2023_implicit_slot_scfa_b4.yaml` and writes to `output/v04_hot2023_implicit_slot_scfa_b4_gpu2/`. Existing v0.4 checkpoints are never used as a fresh-training resume point for this topology.
