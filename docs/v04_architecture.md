# SST-SAMTrack v0.4 architecture

**Version note:** This document describes the original `MODEL.V04.REVISION: legacy` topology. The separate box-free candidate is documented in [v04_tcsa_sctm_revision/README.md](v04_tcsa_sctm_revision/README.md). Existing checkpoints remain legacy.

The independent implementation is `sst_samtrack_v04/`; v0.2 and v0.3 model files remain intact. The HiViT tracking backbone performs joint template/search token encoding. TCSA makes two smooth-center pseudo-colour groups from ordered native bands and one SAM image. Its native branch uses a 3D patch convolution, spectral-window attention, target-conditioned window aggregation, and one of three domain adapters. Native 128-dimensional tokens map into a ViPT-pretrained 768-dimensional ViT prefix.

For each template/search pair, shared HiViT handles both groups. HiViT blocks 0–4 and ViT blocks 0–1 precede BSSI stage 1; HiViT blocks 5–11 and ViT blocks 2–3 precede BSSI stage 2. The latter stage injects one shared SAM2.1 FPN prior per image. HiViT blocks 12–19 complete tracking discrimination. Each BSSI stage sends spectral values to group tracking tokens and sends the group-aggregated tracking state back to one shared spectral ViT state. The spectral ViT is run once per pair, independent of group count.

Nonlinear group scoring combines the enhanced 512-dimensional group features using the template target query. A 128-dimensional deep native spectral state remains available as a residual and to SCTM-Query. The independent template stem supplies the temporal anchor. The inherited CenterPredictor uses one 512-dimensional input and a 256-dimensional hidden width for all Search frames.

Training continues to use one Template and four Search crops from CSSTrack's Dataset → TrackingSampler → STARKProcessing → LTRLoader → Actor → Trainer path. Inference uses the first-frame GT once, crops subsequent Search regions around the previous prediction, and only appends the current frame to history after prediction. The inherited Hann window, box decoding, coordinate mapping, clipping, and evaluation tools remain in use.

The initial candidate uses two groups, four ViPT prefix blocks and SAM2.1 Hiera-Tiny. A 12-block ViT is supported by the model but has not been run as a separate training experiment. The full v0.4 document provenance is GitHub commit `f33a3223c842b42a56f4692d095fb3fb1175f64c`.
