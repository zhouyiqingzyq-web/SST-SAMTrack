# Checkpoint compatibility

v0.6.1 serializes `net_type=SSTSAMTrackV061` and a complete `V061Config`. The trainer and test runner reject v0.6 checkpoints for v0.6.1, and v0.6 paths still instantiate the unmodified original `SSTSAMTrackV06`. The baseline transfers only audited AQATrack HiViT, ViPT blocks and SAM2 base weights at fresh initialization; it does not label a v0.6 full checkpoint as a v0.6.1 pretrained model.

The E6 Pilot saved `SSTSAMTrackV061_ep0001.pth.tar` and `ep0002.pth.tar` under `output/v061_e6_pilot_b4/checkpoints/train/sst_samtrack/v061_e6_pilot_b4/`. Both have matching SHA256 sidecars. The model-only strict state roundtrip used a temporary file and exact tensor equality. The Trainer resumed epoch 1 to epoch 2 with optimizer state. v0.6.1 permits only increasing `TRAIN.EPOCH` during resume; model, data split, manifest, other training settings and SAM initialization remain checked. New optional CSTP depth fields default to 1 for checkpoints written before those fields were added.

An actual v0.6 P1 Pilot checkpoint written before `MODEL.V061` registration and before the `CG_WEIGHT` field was present was reloaded with strict tensor state and continued from global step 50 to 100 on GPU 2. Only these absent default fields are normalized during v0.6 configuration comparison; a changed nondefault training setting still fails the guard.
