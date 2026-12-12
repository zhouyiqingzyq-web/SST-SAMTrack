# v0.3 pretrained weight audit

## Actual transfer

| Source | Path / SHA-256 | Target / result |
| --- | --- | --- |
| AQATrack | `/data/zhouyiqing/tmp/samurai/CSSTrack_SAM2/CSSTrack-HOT2020/pretrained_models/AQATrack-ep150-full-256.pth.tar`; `29d3c66a462e8d3ccde8f3069886d501c267e560ba20150b04ec4c6645dde24f` | **PASS**: 303/303 inherited tracking HiViT and 90/90 inherited 512-channel CenterPredictor state entries. 393 entries, 70,660,689 values; exact target tensor equality after load. Mapping: `v03_aqatrack_mapping.json`. |
| SAM2.1 Tiny | `/data/zhouyiqing/tmp/SST-SAMTrack/pretrained_models/sam2.1_hiera_tiny.pt`; `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` | The already audited v0.2 loader maps official image-encoder Hiera/FPN 162/162 state entries. V4/V6 construct the same modules under `sam_prior` and require this checkpoint on fresh construction; mask memory and decoder are excluded. The v0.3 V6 GPU smoke checkpoint records its load report. |
| ViPT | `/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar`; `9bbc343b7df1e3e0da779932131cdab6885795646d3b9bc70fa1f36c5bb14b30` | **NOT TRANSFERRED**: the original 768-dimensional ViT prompt/adapter does not share this model's 512/128-dimensional structures or semantics. No ViPT parameter is counted as loaded. |

Only AQATrack `backbone.*` and `box_head.*` source keys are eligible for direct v0.3 transfer. All required target keys must match name, shape and dtype; a single mismatch fails fresh initialization. `sst_samtrack_v03/pretrained.py` checks SHA-256, loads each target module strictly and verifies post-load tensor equality. It does not apply whole-network `strict=False` loading. The 393-key machine-readable mapping is generated in `docs/v03_aqatrack_mapping.json` and copied into fresh diagnostic outputs. The AQATrack head source is fully compatible here because v0.3 retains the source 512-dimensional input; v0.2's 256-dimensional head could load only its 69 compatible tail entries.

Fresh training loads AQATrack and, for V4/V6, SAM2 before optimizer construction. Resume and evaluation instantiate the architecture without rereading either base weight, then load the full v0.3 checkpoint strictly. Base checkpoints are not a substitute for a v0.3 resume checkpoint. v0.2 checkpoints have a different `net_type` and cannot be loaded as v0.3.
