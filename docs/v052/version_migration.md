# Version isolation and recovery

v0.5.2 has its own `sst_samtrack_v052/` source, `MODEL.V052` switch, `SSTSAMTrackV052` checkpoint type, independent YAML names, and output directory requirement. Its training loader reads the official all-training manifest. Historical v0.5.1 E0/E1a configurations and internal split files remain unchanged and are never selected by v0.5.2.

To use v0.5.1, select its original YAML and `MODEL.V051` route. To use v0.5.2, select a `v052_*` YAML and a fresh output directory. Cross-version checkpoint initialization is restricted to an explicit diagnostic strict state load; the training entry does not silently resume old checkpoint types. A v0.5.2 resume must use its exact model-config metadata and its own checkpoint path. The current local `.git` mount is empty, so no Git reset, commit, or push was performed.
