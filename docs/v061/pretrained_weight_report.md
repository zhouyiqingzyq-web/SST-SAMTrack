# v0.6.1 pretrained initialization audit

The separate E6 Pilot initialized the inherited frozen trunks with these files. Values are from the actual mapping reports and epoch-2 checkpoint metadata, not inferred from filenames.

| Source | File | SHA256 | Loaded |
| --- | --- | --- | --- |
| AQATrack HiViT | `/data/zhouyiqing/tmp/samurai/CSSTrack_SAM2/CSSTrack-HOT2020/pretrained_models/AQATrack-ep150-full-256.pth.tar` | `29d3c66a462e8d3ccde8f3069886d501c267e560ba20150b04ec4c6645dde24f` | 303 keys, 65,953,152 elements |
| ViPT blocks | `/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar` | `9bbc343b7df1e3e0da779932131cdab6885795646d3b9bc70fa1f36c5bb14b30` | 50 keys, 28,597,248 elements |
| SAM2.1 Hiera Tiny/FPN | `/data/zhouyiqing/tmp/SST-SAMTrack/pretrained_models/sam2.1_hiera_tiny.pt` | `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` | 162/162 matched keys; reported coverage 1.0 |

AQATrack Center Head is deliberately excluded because the v0.6.1 dense head architecture differs. The CSSTrack projection, multi-source decoder and optional enhanced CSTP are newly initialized and trainable. Actual one-step checks confirmed frozen HiViT, ViPT block and SAM2 trunk tensors remained unchanged after the optimizer update. Mapping JSON files: `output/v061_e6_pilot_b4/v061_aqatrack_mapping.json` and `v061_vipt_mapping.json`.
