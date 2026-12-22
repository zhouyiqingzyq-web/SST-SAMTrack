# Official full training protocol

The read-only audit in `tools/audit_v052_full_training.py` enumerated both official roots. Native decoding of all 33,547 training frames and all 28,430 validation frames through `sst_samtrack.data.read_hsi` completed with no failure. Full per-sequence records are in `metrics/official_training_decode_audit.json` and `metrics/official_validation_decode_audit.json`.

| Official split | Red-NIR | VIS | NIR | Total |
|---|---:|---:|---:|---:|
| training sequences | 15 | 54 | 40 | 109 |
| training frames | 6,412 | 18,896 | 8,239 | 33,547 |
| training valid GT | 6,389 | 18,873 | 8,176 | 33,438 |
| validation sequences | 11 | 46 | 30 | 87 |
| validation frames | 3,500 | 20,074 | 4,856 | 28,430 |

All 109 training sequences have more than ten valid boxes and at least twenty frames, so all satisfy the current sampler sequence eligibility rule. The 33,329 potentially searchable valid frames exclude the first valid frame of each sequence, which has no earlier valid template. Invalid boxes remain in the manifest; the current visible-frame sampler does not use them as Search positives. Cross-domain same-name sequences remain distinct via domain-qualified keys.

The official validation has no invalid first-frame GT among its 87 sequences. Eleven VIS sequence names also appear in training. The read-only audit hashed 3,723 training and 3,203 validation PNG frames in those same-name pairs and found zero identical frame bytes; see `metrics/official_exact_overlap_audit.json`. This check does not prove semantic independence of visually similar recordings.

The loader was instantiated and sampled: 15/54/40 sequences; `val_loader is None`; sample tensors are Template `[1,B,25,128,128]`, Search `[4,B,25,256,256]`, band mask `[1,B,25]`, and ordered Search frame IDs `[4,B]`. `DATA.V05_MANIFEST` points to the existing all-training manifest; each directory name, frame count, and GT SHA256 matched the current filesystem. Its historical internal split files are not read by v0.5.2.

New v0.5.2 training records completed optimizer-step draws by domain-qualified sequence and exact Template/Search frame IDs in `v052_coverage_rankN.json`, including each epoch and cumulative unique Search coverage. This telemetry has been exercised on a real sampled batch; full 30-epoch coverage is NOT RUN. In distributed training, union all rank files before reporting global coverage. Random 10,000 samples per epoch do not imply a full frame traversal.

Official `validation` is only registered in the independent test runner. It is not a training loader, augmentation source, scheduler input, or checkpoint selection set. The predeclared final report checkpoint is epoch 30; other saved epochs are exploratory observations.
