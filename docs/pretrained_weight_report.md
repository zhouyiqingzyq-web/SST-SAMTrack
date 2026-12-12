# Pretrained weight audit

Actual CPU checkpoint reads and exact post-load tensor checks. This is an initialization audit, not a GPU training result.

The approved GPU Batch-1 checkpoint now independently records the actual fresh initialization used for GPU training: SAM2.1 Base-Plus Hiera/FPN `306/306` keys (SHA-256 `a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5`) and AQATrack CenterPredictor tail `69` keys (SHA-256 `29d3c66a462e8d3ccde8f3069886d501c267e560ba20150b04ec4c6645dde24f`). The GPU Pilot resume skipped base-weight reload and restored the complete SST state. ViPT was audited as a standalone 69-key CenterPredictor-tail source; it was disabled in the main GPU run because its eligible target keys overlap AQATrack's, and its prompt/TCSA transfer remains zero.

| Source | Local path | Bytes | SHA-256 | State field | Loaded keys | Loaded parameter elements (excl. buffers) | Status |
| --- | --- | ---: | --- | --- | ---: | ---: | --- |
| sam2 | `/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2/checkpoints/sam2.1_hiera_base_plus.pt` | 323,606,802 | `a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5` | `model` | 306 | 69,106,816 | PASS |
| aqatrack | `/data/zhouyiqing/tmp/samurai/CSSTrack_SAM2/CSSTrack-HOT2020/pretrained_models/AQATrack-ep150-full-256.pth.tar` | 943,467,801 | `29d3c66a462e8d3ccde8f3069886d501c267e560ba20150b04ec4c6645dde24f` | `net` | 69 | 1,163,397 | PASS |
| vipt | `/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar` | 417,299,721 | `9bbc343b7df1e3e0da779932131cdab6885795646d3b9bc70fa1f36c5bb14b30` | `net` | 69 | 1,163,397 | PASS |
| sam2 (Tiny) | `/data/zhouyiqing/tmp/SST-SAMTrack/pretrained_models/sam2.1_hiera_tiny.pt` | 156,008,466 | `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` | `model` | 162 | 27,219,136 | PASS |

SAM2 Base-Plus and Tiny each have 100% Hiera and FPN target-key coverage for their respective architectures. The Tiny checkpoint came from the official URL listed in the inspected SAM2 `download_ckpts.sh`: `https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt`. Its complete per-key mapping is in `pretrained_weight_mapping_tiny.json`.
AQATrack Center Head key coverage: 69/90; ViPT standalone Center Head key coverage: 69/90.


SAM2 Hiera and FPN load with exact architecture and 100% target-key coverage. AQATrack and ViPT use the same inherited `CenterPredictor` implementation as the target; only conv2 through conv5 of each score, size and offset branch transfer. The first convolution and its BatchNorm are excluded because their inputs come from different backbone feature bases (AQATrack 512, ViPT 768, SST 256 channels). Backbone, query, prompt and adapter parameters are rejected on structural or semantic grounds.

ViPT prompt/adapters transfer **zero** parameters to TCSA/BSSI. Standalone ViPT head-tail transfer is valid; enabling both tracking checkpoints gives ViPT zero additional parameters under the no-overwrite rule, so the combined P4 variant is not a distinct three-source initialization. The located file is named `ViPT_all.tar`, not the requested `Vipt.pth.tar`; its `net` keys match the inspected ViPT source, but its original training provenance is not independently documented. SAM2 memory attention transfer is disabled because its mask memory and attention structure differ from SCTM. No effective SAM2 temporal transfer is claimed.

| Model module | Total parameters | Trainable | Frozen |
| --- | ---: | ---: | ---: |
| spectral | 622,475 | 622,475 | 0 |
| backbone | 69,915,204 | 808,388 | 69,106,816 |
| match | 329,473 | 329,473 | 0 |
| box_tokens | 83,074 | 83,074 | 0 |
| temporal | 560,139 | 560,139 | 0 |
| head | 2,935,173 | 2,935,173 | 0 |

See `pretrained_weight_mapping.json` for every source key, source/target shape and dtype, decision, and rejection reason. The weights remain at their original local locations and are not included in this repository.
