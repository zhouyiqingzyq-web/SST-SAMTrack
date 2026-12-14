# v0.6 source and weight audit

| Source | Locally verified scope | Use in P1 |
| --- | --- | --- |
| CSSTrack/AQATrack | `lib/models/csstrack/csstrack.py`, `lib/models/csstrack/hivit.py`, `lib/train/actors/csstrack.py`; local `AQATrack-ep150-full-256.pth.tar` exists | Exact HiViT backbone mapping, 303 keys in real GPU check. The incompatible old CenterPredictor is intentionally excluded. |
| DaSSP-Net/ViPT | `sst_samtrack_v04/spectral_vit.py`; local `ViPT_all.tar` exists | Exact four-prefix-block/position mapping, 50 keys in real GPU check. |
| SAM2.1 | `sst_samtrack_v03/sam_prior.py`; local Tiny checkpoint exists | Frozen Hiera/FPN spatial prior through existing SCFA. |
| v0.4/v0.5 | `sst_samtrack_v04/{model,spectral,interaction}.py`, `sst_samtrack_v05/{model,group_temporal,fusion,spectral_matching}.py` | P1 reuses versioned frontend only. |

Pilot mapping files: `output/v06_p1_usstd_hot2023_pilot_b4/v06_aqatrack_mapping.json` records AQATrack SHA-256 `29d3c66a462e8d3ccde8f3069886d501c267e560ba20150b04ec4c6645dde24f`, 303 HiViT keys / 65,953,152 elements. `v06_vipt_mapping.json` records ViPT SHA-256 `9bbc343b7df1e3e0da779932131cdab6885795646d3b9bc70fa1f36c5bb14b30`, 50 keys / 28,597,248 elements. SAM2 Tiny is loaded by the existing exact `SAMSpatialPrior` loader; its report is stored in the Pilot checkpoint metadata. These counts cover the mapped structures, not all source checkpoint tensors.

Reference source commits/licenses for external ProFiT, SUTrack, TGTrack, UETrack, ODTrack and DRSST-Net have **NOT RUN** locally in this stage. No private project data was sent to them.
