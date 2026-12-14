# v0.5 P0 baseline and data audit (2026-12-13)

## Protocol and evidence

- Official HOT2023 `training`: Red-NIR 15 sequences/6412 frames, VIS 54/18896, NIR 40/8239, total **109/33547**. All are registered in `hot2023_full_train_manifest.json` and sampled with nonzero probability. One epoch of 10000 sampled template-plus-four-Search items is **not** a pass over all 33547 frames.
- Official `validation`: Red-NIR 11/3500, VIS 46/20074, NIR 30/4856, total **87/28430**. The v0.5 train loader returns `None` for validation; official validation is read only by the online evaluation runner. The historical v0.4 99/10 internal split is kept intact and never used by v0.5.
- Eleven VIS sequence names occur in both official splits. SHA-256 comparison of **every PNG** in each same-name pair found zero byte-identical frames. A shared name alone is not a reason to delete official sequences. This does not establish semantic independence of all frames and scenes.
- Frame/GT row counts and finite GT were checked for every sequence by `tools/audit_v05_hot2023.py`. 15/16/25 native bands retain original order; the inherited processing pads to 25 channels after cropping and before collation. The per-sample band mask and domain ID are carried to the Actor. The new sampler passes real Search frame IDs, uses no-replacement draws when enough candidates exist, then sorts Search slots by frame ID.
- Manifest SHA-256 at creation: `56b22d5e614be46d16056310a586464f3a40b8e1e8af34e7d0f821131da84a35`. Regenerate after any source data change.

## Historical evaluation, not a fair v0.5 comparison

The local v0.4 implicit-slot epoch 1–10 JSON files are retained under `output/v04_hot2023_implicit_slot_b4_s10k_gpu2/parallel_epoch_eval_01_10/`. Machine-readable values with checkpoint hashes and per-domain results are copied to `observed_v04_implicit_metrics.json`. Those checkpoints trained under the **historical internal training split**, so their official validation metrics are not a full-training architecture comparison. All 10 evaluations report 87 sequences; AUC spans 60.67–62.05%, DP@20 spans 82.42–84.03%.

The SCFA `output/v04_hot2023_implicit_slot_scfa_b4_gpu2/` directory was present earlier in this session but was absent during the final P0 scan. Earlier monitor output showed epochs 1–12 completed (epoch 1 AUC/DP@20 62.34/83.51%, epoch 6 62.73/84.47%, epoch 12 60.46/83.52%). These are historical observations, **not currently rechecked from local metric JSON or checkpoint**. The GitHub snapshot archive described in the v0.5 prompt is remote only; its binary content cannot be read with the available connector and was not extracted locally. No SCFA full-training claim follows from those numbers.

The inherited `tools/summarize_epoch_metrics.py` requires one prediction row per frame and `skip_missing_seq=False`. `get_auc_curve` and `get_prec_curve` average per-sequence curves equally over valid sequences, then AUC averages 21 overlap thresholds; DP@20 reads the 20-pixel precision threshold. Domain results use the same per-sequence averaging within each domain, so ALL is **not** frame-weighted or equal-domain-weighted.

## Failure hypotheses and limits

The v0.4 architecture fused two groups before its single temporal Query path, limiting the ability to keep group identity through history. That is a source-code fact, not proof of its effect on AUC. The old HOT2023 sampler omitted real frame IDs from the model input. v0.5 changes both under separate switches. No Oracle crop comparison, feature-distribution attribution, or formal full-training baseline result is yet available; these are **NOT RUN**. Existing v0.4/SCFA checkpoints, logs and outputs were not modified by this change.
