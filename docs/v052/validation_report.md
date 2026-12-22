# Engineering validation report — updated 2026-12-22 CST

`PASS` below means only the stated check passed. R0a interim official-validation evaluations exist; the predeclared epoch 30 final evaluation is not yet complete.

| Item | Status | Evidence / limit |
|---|---|---|
| Python compile and seven YAML/model-config parses | PASS | `py_compile`; all stages parse and require `official_full_train`, `TRAIN_ONLY=true` |
| Official training manifest | PASS | 109 sequences / 33,547 frames; 15/54/40 across three domains; existing manifest GT hashes match filesystem |
| Training native frame decode | PASS | all 33,547 frames through `read_hsi`; zero decode failures, `metrics/official_training_decode_audit.json` |
| Official validation metadata | PASS | 87 sequences / 28,430 frames; no training loader access |
| Official validation full decode | PASS | all 28,430 native frames decoded, zero failures; `metrics/official_validation_decode_audit.json` |
| Exact same-name split overlap | PASS | 11 shared VIS names; 3,723 training/3,203 validation PNGs hashed, zero identical frame bytes |
| Real train loader | PASS | 109 sequence objects, sampled B1/B2 tensors, `val_loader=None` |
| Actual sample coverage logging | PASS smoke | one real B2 batch emitted epoch and cumulative coverage; 30-epoch coverage NOT RUN |
| Coverage/checkpoint consistency | PASS | coverage state now embedded in each v0.5.2 checkpoint; a stale newer coverage sidecar is restored to the checkpoint epoch; two CPU recovery cases PASS |
| R0a graph and legacy checkpoint | PASS | 883 tensors match v0.5.1 E0; historical E0 epoch 4 `strict=True` load, SHA in baseline audit |
| R0a historical online parity | PASS diagnostic | GPU 2 RTX 4090, Red-NIR training video `ball&mirror7`, two online frames; historical internal-split E0 epoch 4 SHA `e6a2cd90286f667dcfaf2d5c6ff846a5ec60f5c26a12047d7ef0f5aad11d5d40`; v0.5.1 vs R0a max box/score difference 0; `tools/verify_v052_online_parity.py`. Not a full-training result |
| R1b CPU geometry/gradient | PASS | two `unittest` cases: B/T layout, off-grid/invalid, edge peak, direct size/offset gradient |
| v0.5.2 config/checkpoint guards | PASS | three `unittest` cases; old v0.5.1 config guard script also PASS |
| R0a B1 GPU update | PASS | GPU 2 RTX 4090, real Red-NIR B1/T4, 4,395 MiB; `metrics/sst_v052_r0a_b1_gpu.log` |
| R1b B1/B4 GPU updates | PASS | B4 sampled Red-NIR/VIS, finite loss, branch updates, frozen trunks unchanged, 15,480 MiB peak; logs under `metrics/` |
| R2a B1 GPU update | PASS | factor 6, real sample; engineering check only |
| R2b common-grid geometry | PASS | CPU extent/flip/padding/gradient tests and real paired-view loader path; `test_v052_dual_view_geometry.py`, `test_v052_dual_view_processing.py` |
| R2b dense fusion and empty-target loss | PASS smoke | wide-only cell native/template gradient, local-covered cell local gradient, invalid target finite empty-location loss; `test_v052_dual_view_geometry.py`, `test_v052_r2b_empty_target.py` |
| R2b B1 real update | PASS smoke | GPU 3, NIR 25-band B1/T4, loss finite, TCSA/fusion/Head updated, frozen trunks unchanged, 4,733 MiB peak; `metrics/sst_v052_r2b_b1_gpu3.log` |
| R2b joint/online and real online | PASS smoke | GPU 3, four-Search versus step max absolute difference 0.000791; NIR training sequence `car17` two frames, finite boxes; random R2b fusion, no accuracy claim; `metrics/sst_v052_r2b_online_gpu3.log` |
| R2b B2/B4 GPU, formal training and OPE | NOT RUN | GPU 3 extension blocked by automatic approval review usage limit; no extra GPU call executed |
| R3b B1 GPU update | PASS | dense matcher and match loss finite, 22 matcher tensors updated; engineering check only |
| R4–R7 model code | NOT IMPLEMENTED | Independent structural candidates remain future stages |
| v0.5.2 trainer checkpoint/restore | PASS smoke | GPU 2, one real B1 update, 617,405,763-byte checkpoint + SHA sidecar, strict model and optimizer restore, one continued update, coverage epoch sequence `[1,2]`, no val loader; `tools/verify_v052_trainer_resume.py` |
| R1b fixed-sample 100-step overfit | PASS engineering | GPU 3, one NIR 25-band training sample; first/last 10-step mean loss 0.26519→0.00898, peak 4,430 MiB; `metrics/sst_v052_r1b_overfit_gpu3.log`. This is optimization connectivity, not generalization |
| 200-sample pilot | NOT RUN | remains a separate training check |
| R0a formal 30-epoch training | COMPLETED | 30/30 checkpoints saved; launcher says `Finished training!`; epoch 30 checkpoint SHA256 matches its sidecar (`31f5c5c16f50630b337c07f54f9c10f95fa2bdd96d56838de296dce3285a81e3`) |
| R0a official validation, epoch 1 | PASS | 87/87 sequences, AUC 62.64%, DP@20 83.69%; `official_validation_all_epochs/epoch_0001/metrics.json` under the run directory |
| R0a official validation, epochs 2–6 | PASS | All 87 sequences per epoch. AUC: 62.94%, 62.86%, 62.10%, 61.44%, 61.11%; DP@20: 85.38%, 85.20%, 83.27%, 82.72%, 84.47%. See `log_snapshots/2026-12-22_1455_CST/epoch_*/metrics.json`. These are exploratory interim checkpoints. |
| R0a official validation, epochs 7–30 | RUNNING | At 2026-12-22 14:55 CST, epoch 7 was being evaluated on GPU 0. The sequential monitor checks checkpoint SHA256 before each test and reuses terminal status from epochs 1–6. Physical GPU 0 monitor PID 1908885; see snapshot monitor log and live `/tmp/sst_v052_r0a_full_seed42/official_validation_all_epochs/monitor.log`. |

All GPU smoke losses are different random training samples and must **not** be ranked. The R1b B4 sampled domain IDs `[0,0,0,1]` (15/16 bands); a single B4 batch containing all three domains and full-domain gradient parity remain NOT RUN. Real GPU tests used an approved unsandboxed execution path because the default sandbox cannot see the NVIDIA driver. GPU 0/1 jobs were left untouched, and R0a formal training uses GPU 2. On 2026-12-21, a further R2b B2 verification request for idle GPU 3 was rejected because automatic approval review hit a usage limit; it was not executed.

The first monitor attempt exposed a strict checkpoint schema mismatch: R0a checkpoints started before the inactive R2b `context_side_fraction` field existed. `sst_samtrack_v052/config.py` now supplies the original default 1.0 only when that field is absent from non-R2b checkpoints; R2b still requires the explicit field. A dedicated CPU guard passed (17-case v0.5.2 suite). Epochs 1 and 2 initial `FAIL` records and logs were preserved as `pre_fix_*` files, and the restarted monitor is running epoch 1. No performance conclusion follows from this compatibility repair.
