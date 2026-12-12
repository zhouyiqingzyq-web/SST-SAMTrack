# v0.4 source audit

The v0.4 task book and five supporting documents were read from the private GitHub repository at commit `f33a3223c842b42a56f4692d095fb3fb1175f64c`. The v0.3 baseline cited by the task is `db6565660a3e0a9169a19bb9747ffabfbb3a34a2`. In this Codex filesystem view `.git` is an empty read-only mount, so local `git status` and commit verification return “not a git repository”; no reset or checkout was performed.

| Source | Reused boundary | v0.4 action |
| --- | --- | --- |
| CSSTrack/AQATrack | HiViT `hivit_base`, joint Z/X tokens, `CenterPredictor`, Sampler, STARKProcessing, Actor losses, Trainer, online runner | `StagedTrackingHiViT` wraps the original main blocks without changing their parameters; original training and test paths remain |
| DaSSP-Net, local commit `dd78e70e9abd1b3f340d442819927bef8a26c593` | ViPT/DaSSP `CEBlock`, spectral prompt and domain adaptation concepts | Dense, no-pruning ViPT prefix and shared bidirectional BSSI; no full DaSSP tracker or independent prediction head |
| ViPT `ViPT_all.tar` | 768-dimensional ViT blocks 0–3 and Z/X position parameters | Strict block/position transfer with post-load tensor equality |
| SAM2.1 | Hiera-Tiny trunk and FPN neck | Frozen spatial prior at `pyramid[2]`, one extraction per image |
| v0.3 | Smooth-centers pseudo-colour projection, template query, SAM prior adapter, SCTM-Query and online history | Retained under an independent v0.4 model package |

**Numerical check:** In `SSTtrack_newenv`, the local inherited `CEBlock` and DaSSP's actual `CEBlock` (with its unconfigured optional TMoE/prompt branches and CE pruning disabled) produced exactly equal output for the same weights and input: maximum absolute error `0.0`. The DaSSP attention source adds optional paths; its base QKV → attention → projection equation matches the inherited block under this configuration.

The existing v0.2/v0.3 code paths were left selectable. Common Actor, loader and test changes are gated by `MODEL.V04.ENABLED` or the explicit HOT2023 dataset names. The official HOT2023 validation directory is registered only as a test source; train/internal-val sampling requires the separate manifest rooted in the official training directory.
