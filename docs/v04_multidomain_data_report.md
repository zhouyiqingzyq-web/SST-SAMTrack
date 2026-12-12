# HOT2023 native multidomain data audit

Data root: `/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023`. The official `training` and `validation` directories are separate. The v0.4 training loader reads only `training`; official `validation` is registered only with the test runner. The training-internal split is fixed in `v04_hot2023_train_manifest.json` by hashing unique sequence names once across all three domains, so the same named video cannot be split between internal train and internal validation in another domain.

| Domain | Bands / PNG mosaic | Official training sequences / frames | Internal train | Internal val | Official validation sequences / frames |
| --- | --- | ---: | ---: | ---: | ---: |
| Red-NIR | 15 / 4 × 4, last cell discarded | 15 / 6,412 | 13 / 5,487 | 2 / 925 | 11 / 3,500 |
| VIS | 16 / 4 × 4 | 54 / 18,896 | 51 / 17,770 | 3 / 1,126 | 46 / 20,074 |
| NIR | 25 / 5 × 5 | 40 / 8,239 | 35 / 7,286 | 5 / 953 | 30 / 4,856 |

Every listed sequence had matching PNG and GT row counts. The decoded first samples were 16-bit PNGs with observed maxima 1024 (Red-NIR), 387 (VIS), and 1023 (NIR). The model uses the source project's 1023 radiometric divisor. Sample GT boxes were already in decoded image coordinates. Sequences with zero-size GT rows were retained; the original sampler marks those frames invisible. Counts of such rows were 23/23/63 in the three official training domains and 3/6/4 in official validation. No GT was edited or truncated.

Eleven generic VIS sequence names occur in both official splits. Their first frames and first GT rows differ. Comparing all same-size PNG candidates for each same-name pair found zero byte-identical frames; this is an exact-file overlap check, not a proof against visually similar or temporally related scenes. No official validation paths appear in the training manifest. Sensor wavelengths were not found in the audited files; domain IDs and band counts are explicitly carried instead.

**PASS:** A real LTRLoader batch mixed 15 and 25 bands after pre-collation padding and passed its mask/domain metadata to the Actor. Real GPU Batch 1 and Batch 2 four-Search steps completed. Internal-val online checks completed one full video per domain. **NOT RUN:** full official validation evaluation with a formally trained v0.4 checkpoint.
