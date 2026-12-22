# Pretrained weight transfer

R0c fresh construction requires AQATrack HiViT and ViPT checkpoints. The real GPU B1 and B4 checks loaded 393 AQATrack keys and 50 ViPT keys using the existing audited loaders. Mapping artifacts from the formal launch are in `output/v052_r0c_no_sam_hot2023_full_b4/v052_aqatrack_mapping.json` and `v052_vipt_mapping.json`. R0c never reads a SAM2 checkpoint and its model state has no SAM2 parameters.

The source paths and full source checkpoint digests are recorded by the mapping JSON files where available. The current GPU smoke results establish successful transfer and actual model execution. They do not establish superior tracking accuracy. No R0a trained checkpoint was used to initialize R0c.
