# v0.4 pretrained transfer report

The fresh v0.4 Pilot loaded three local checkpoints before optimizer construction. Model checkpoint resume and evaluation reconstruct the architecture and strictly restore the full `SSTSAMTrackV04` state without loading these base checkpoints again.

| Source | Absolute path | SHA-256 | Transferred |
| --- | --- | --- | --- |
| AQATrack tracking HiViT/CenterPredictor | `/data/zhouyiqing/tmp/samurai/CSSTrack_SAM2/CSSTrack-HOT2020/pretrained_models/AQATrack-ep150-full-256.pth.tar` | `29d3c66a462e8d3ccde8f3069886d501c267e560ba20150b04ec4c6645dde24f` | 393 keys, 70,660,689 parameter values |
| ViPT visual tracker | `/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar` | `9bbc343b7df1e3e0da779932131cdab6885795646d3b9bc70fa1f36c5bb14b30` | 50 keys, 28,597,248 values: prefix blocks 0–3 and Z/X positions |
| SAM2.1 Hiera-Tiny | `/data/zhouyiqing/tmp/SST-SAMTrack/pretrained_models/sam2.1_hiera_tiny.pt` | `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` | 162/162 image encoder and FPN state entries |

The source-to-target parameter records are in `v04_aqatrack_mapping.json`, `v04_vipt_mapping.json`, and `v04_sam2_mapping.json`. AQATrack and ViPT loaders checked every mapped tensor after loading. All 162 SAM2 image encoder/FPN tensors were exactly equal to the official source in the frozen Pilot checkpoint. ViPT's RGB patch embedding, original prompt modules and tracking head were excluded; its four-block terminal norm and native-to-ViT map were newly initialized and trainable. The ViPT source is an original ViPT tracking checkpoint, not a DaSSP-Net checkpoint trained on HOT2023. No additional high-spectral pretraining is claimed.

The frozen backbone tensors receive no optimizer updates. The 128-to-768 spectral input mapping, BSSI, domain adapters, SAM prior injection, GroupFusion, SCTM and Center Head remain trainable. A 12-block option exists but is **NOT RUN** as a separate pretrained model experiment.
