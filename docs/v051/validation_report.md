# v0.5.1 validation status (2026-12-19)

| Gate | Status | Evidence / limit |
|---|---|---|
| E0 same-state v0.5 legacy parity | PASS | Five output keys exact zero error, synthetic B1/T1; `output/v051_validation/v051_e0_parity_final.log` |
| Historical trained v0.5 checkpoint parity | BLOCKED | No v0.5 formal weight found; cannot repeat historical AUC |
| E1a causal recurrence, post-state append, BPTT | PASS | `tests/test_v051_temporal.py`; later loss reaches earlier slot; future isolation |
| E1a real B1/B4 four Search | PASS | mixed 15/16/25 B4; 15,524 MiB peak; `v051_e1a_gpu_b4.log` |
| E1b cross-group candidate | PASS smoke | real B1/T4 and B4/T4 steps; B4 peak 15,547 MiB, group decoder updated; `v051_e1b_gpu_b4.log` |
| E1a joint vs online, strict model round-trip | PASS | B1/T4 real NIR; max absolute output diff 0.000829 < 0.005; `e1a_online.log` |
| Trainer strict save/restore/continue | PASS | global step 1→2; optimizer CUDA, head changed; `e1a_trainer_resume.log` |
| E2a/E2b dense match, optional loss | PASS smoke | CPU source gradient and separate real B1/T4 and B4/T4 steps; B4 peaks 15,481 MiB each; matched training NOT RUN |
| E3a Top-9 | PASS smoke | mask/unique/pair gather; real B4 peak 9,865 MiB; selector updated 11 tensors |
| E3b Top-12 | PASS smoke | real mixed-domain B4 peak 13,173 MiB; strict round-trip and online max diff 0.001516 |
| E4a/b/c adapters/BSSI | PASS smoke | CPU content gradient and separate real B1/T4 and B4/T4 steps; B4 peaks 15,523/15,553/15,543 MiB; full OPE NOT RUN |
| E5a/b lightweight USSTD | PASS smoke | CPU all-source gradient and separate real B1/T4 and B4/T4 steps; B4 peaks 16,172/16,238 MiB; full OPE NOT RUN |
| Eleven isolated B4/T4 candidate gates | PASS one-step | Active candidate module and Head updated; frozen HiViT/ViPT/SAM unchanged. Details in `batch4_gpu_matrix.md` and machine summary |
| Internal sequence split | PASS manifest audit | 87 training / 22 development; same-name cross-domain binding |
| Official train/validation exact-byte audit | PASS scoped | 11 same-domain, same-name pairs; 0 identical PNG byte hashes; cross-name and perceptual duplicates NOT RUN |
| Official full-training loader regression | PASS | v0.5 and v0.5.1 both load 15/54/40 sequences; internal Pilot loads 12/43/32 |
| E1a internal 200-sample Pilot | PASS | 50 Batch-4 steps, one checkpoint with matching SHA256 `6b0fc4ea65db023e44ec3ce6527f6f3fece0b77e98d9d5fa496bbb13c0aa40a3` |
| Pilot checkpoint online three-domain short videos | PASS | NIR 88/88, VIS 151/151, Red-NIR 275/275 finite positive-size boxes; logs under `output/v051_validation/internal_*_online.log` |
| Pilot checkpoint configuration reconstruction | PASS | 606 MB saved checkpoint; 43 model configuration fields verified against Pilot YAML; inherited v0.5 mismatch and missing-field guards tested in `tests/test_v051_config.py` |
| E0 matched internal 200-sample Pilot | PASS engineering | 50 Batch-4 updates, seed 42, independent 590 MB checkpoint; one YAML difference from E1a: temporal mode |
| E0/E1a three-video internal online OPE | PASS diagnostic | 514/514 frames each; E0 AUC 17.84%, DP@20 7.09%; E1a AUC 17.89%, DP@20 7.85%; see `pilot_pair_diagnostic.md` |
| 100-step fixed real sample | PASS | first/last 10-step mean loss 2.0101→0.05338, 97.34% reduction; VIS/16 bands; 4,453 MiB peak; `e1a_fixed100.log` |
| E0/E1a matched internal full training | COMPLETED | Seed 42, Batch 4, 10,000 samples/epoch, 30 epochs, one Template/four Search; 30 checkpoints and SHA256 sidecars each. See `formal_internal_training.md` and logs under `/tmp/sst_v051_e{0,1a}_internal_full_b4_20261219/` |
| E0/E1a per-epoch internal development monitors | COMPLETED | All 30 checkpoints in each run reached PASS; each metric used 21 of 22 development sequences because `nir__car39` has an invalid first-frame box. See each `/tmp/.../epoch_eval_monitor/monitor.log` |
| E0 epoch-4 official HOT2023 validation | PASS | AUC 62.32%, DP@20 84.82%, frame-complete 87/87 sequences; see `e0_epoch4_official_validation_20261219.md` and saved `metrics.json` |
| E0/E1a official full-validation epoch sweeps | COMPLETED | All 60 epoch status files PASS, each 87/87 sequences; E0 epoch 30 AUC 58.08%, E1a 58.28%. See `performance_root_cause_20261220.md` and original metrics under `/tmp/sst_v051_e{0,1a}_internal_full_b4_20261219/official_validation_all_epochs/` |
| E0/E1a retrospective online error diagnosis | PASS diagnostic | Saved boxes from all 60 official runs checked against the next-frame crop geometry; E0 epoch 4/30 target-box exclusion 6.28%/9.60%, E1a 7.84%/10.31%. No inference rerun; see `tools/diagnose_v051_online_errors.py` and `metrics/online_error_diagnostic_20261221.json` |
| E0/E1a paired GPU online crop diagnosis | PASS diagnostic | GPU 2; nine distinct checkpoint/video runs across Red-NIR, VIS and NIR, covering four fixed videos (seven 150-frame prefixes and two complete 164-frame runs). Every normal run exactly reproduced its saved integer predictions. E0 epoch 30 `vis__card` normal/GT-previous-crop mean IoU 8.57%/58.04%; `rednir__rainystreet16` 44.57%/63.90% over 147 valid GT frames; `nir__car80` 43.63%/80.86%. Three invalid Red-NIR GT frames use the last valid GT only for counterfactual crops. E1a same-input empty-history decoder difference <1e-4 on tested VIS sequences. These GT-assisted results are diagnostic, not official AUC; the relative contribution to all 87 sequences remains unmeasured. See `performance_root_cause_20261220.md`, `tools/diagnose_v051_controlled_online.py`, and `output/v051_controlled_diagnostic/` |
| E6 | NOT RUN | Awaits controlled component selection and separate implementation/validation |
| HOT2023 official 109-sequence training | NOT RUN | E0/E1a weights were trained on the 87-sequence internal partition of official training |
| HOT2023 official 87-sequence validation | COMPLETED exploratory sweep | E0/E1a every-checkpoint queues PASS. Repeated exposure prevents treating the best observed epoch as an untouched final-test selection |
| FLOPs/FPS | NOT MEASURED | No formal end-to-end measurement yet |

The online parity check compares batched four-slot feature extraction with
sequential single-slot execution; small floating-point differences are
expected from different batch shapes. It does not measure actual tracking
accuracy. The Pilot uses an internal subset and random initialization of new
modules; its per-step loss/IoU must not be called official validation metrics.

One genuine failure occurred when the new internal dataset key was absent
from the inherited Tracker's band/domain map. It raised `KeyError` in
`lib/test/evaluation/tracker.py`; the route was added and all three short
videos then completed. `pytest` is unavailable in `SSTtrack_newenv`, so CPU
test files were executed directly with `PYTHONPATH=.`.

A full gradient audit of E1a B1 found 44 `requires_grad` tensors with no
gradient: eight adapters belonging to the two inactive sensor domains, plus
36 inherited `query_temporal` tensors bypassed by the v0.5 group decoder.
The active E1a TCSA, prompts, group decoder, matcher and Head had updates.
This inherited dead parameter set should be removed from future optimizer
groups in a separately versioned training comparison; changing the current
optimizer grouping would invalidate the saved Pilot's resume contract. See
`e1a_full_gradient_audit.log`.
