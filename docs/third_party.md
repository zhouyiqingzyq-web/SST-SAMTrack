# Third-party provenance

- **SAM2.1**: external runtime import from a local source tree. The inspected nested source includes Apache License 2.0. This repository does not bundle it or its checkpoint. Record the exact official SAM2 commit before publication or redistribution.
- **CSSTrack**: 129 HOT2020 source/config files were copied from a read-only local copy labeled upstream commit `00cccaa336183fc4a909e106b3000d5954d9e017`. The local copy did not contain a root license file; redistribution status must be resolved before public release. Per-file SHA-256 and changes are in `docs/inheritance_manifest.tsv`.
- **DaSSP-Net**: inspected at Git `dd78e70e9abd1b3f340d442819927bef8a26c593`. No root license file found. No code copied.
- **Data and checkpoint**: used only through local paths, excluded by `.gitignore`, never uploaded.
# v0.3 source note

v0.3 directly imports the inherited CSSTrack tracking HiViT, token-layout helpers and CenterPredictor. Its masked Conv3d spectral windows and Q/K visual, V spectral prompt follow mechanisms inspected in DaSSP-Net but are newly implemented at different dimensions. The v0.3 SAM prior imports the already audited local SAM2 Hiera/FPN source via the v0.2 constructor. No ViPT prompt/adapter weight is loaded. Source commits and unresolved license/provenance details are recorded in `v03_source_audit.md`.

