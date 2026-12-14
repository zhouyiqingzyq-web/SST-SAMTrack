# v0.5 reference source audit

| Source | Locally inspected implementation | Use in v0.5 | Version/license evidence |
| --- | --- | --- | --- |
| Embedded CSSTrack | `lib/models/csstrack/csstrack.py`: `BandSelection`, `SSTAttentionFusion`, `forward_head`; `lib/models/layers/head.py`: `CenterPredictor` | Preserve inherited Head and use delayed group concat as a design reference; no decoder weights transferred | Embedded source has no local Git commit metadata; license must be checked before any additional copying |
| AQATrack | Existing audited mapping in `sst_samtrack_v03/pretrained.py` | Fresh v0.5 HiViT/Head transfer; observed 393 mapped entries in GPU smoke | Checkpoint source path is in YAML; this work did not relicense or copy new AQATrack classes |
| DaSSP-Net | Local `lib/models/vipt/vit_ce_prompt_all.py` `VisionTransformerCE`, `Prompt_block_New`; `domain_adapter.py` `Jing_conv_task` | Existing v0.4 ViPT/BSSI path retained; v0.5 late fusion is independent code | Local Git `dd78e70`; no local LICENSE file found in the inspected tree; verify upstream before code copying |
| ViPT | Existing `sst_samtrack_v04/spectral_vit.py` checkpoint mapping | Existing four pretrained ViT blocks; observed 50 mapped entries in GPU smoke | Original checkpoint provenance is `ViPT_all.tar` per YAML/mapping; no new ViPT code copied |
| SAM2.1 | Local `sam2/modeling/backbones/hieradet.py` `Hiera`, `image_encoder.py` `ImageEncoder`/`FpnNeck` | Existing frozen Tiny encoder and SCFA retained; optional late SAM residual uses adapted FPN tokens | Local Git `76ba195`; local `LICENSE` is Apache-2.0 |
| SSTtrack | Local `/data/zhouyiqing/tmp/SSTrack/SSTtrack-master` available; existing v0.4 source audit | Conceptual static/dynamic comparison only | No new class or weight copied in v0.5 |
| SpectralTrack, ProFiT, SSF-Net | No matching local implementation found during P0 | Template matching and late fusion are independent implementations motivated by published descriptions | **NOT VERIFIED** as source migrations; no license or checkpoint claims made |

New `PredictionFusion`, `GroupQueryEncoder`, `GroupTemporalDecoder`, `LateGroupFusion`, `SpectralMatcher` are original code in `sst_samtrack_v05/`. Their contracts are in `tensor_contracts.md`; numerical and GPU checks are in `validation_report.md`.
