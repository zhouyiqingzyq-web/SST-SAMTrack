# Known issues and limits

- The local `.git` directory is an empty mount. Local `git status` and commit creation are unavailable; the private remote main HEAD was read through the authorized GitHub connector.
- At about 18:14 CST, v0.6 formal checkpoints through epoch 16 and the retry evaluation monitor directory disappeared from `output/v06_hot2023_full_b4/`; soon the full run directory disappeared and the Trainer exited. The final-epoch monitor remained alive. Cause and recoverability are unknown. No files were deleted by this v0.6.1 work.
- `/data` free space was observed between 32 and 46 GiB. The v0.6.1 E6 formal run started only after the v0.6 Trainer had exited and 46 GiB was free. Thirty epoch checkpoints are estimated at about 23 GiB. Continued storage monitoring is necessary.
- A CPU-only verified checkpoint mirror runs on a separate `/tmp` disk to reduce loss risk from unexplained `/data` deletion. `/tmp` can be cleaned by the host; the mirror needs eventual transfer to durable storage. Its 0700 directory prevents other local users from reading the checkpoint files.
- The six-layer E6 formal candidate is RUNNING; official HOT2023 validation, FLOPs and final FPS are NOT RUN. E2–E5 and enhanced CSTP are not performance ablations until independently trained.
- `pytest` is not installed in `SSTtrack_newenv`; the existing standard-library `unittest` runner was used. No environment packages were changed.
