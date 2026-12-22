# SST-SAMTrack

**Current research baseline:** the actual local v0.5.1 E0 implementation and
its archived internal-split experiments. The independent v0.5.2 development
record is [docs/v052/README.md](docs/v052/README.md). It restores the official
HOT2023 full-training protocol (109 training sequences, no internal validation)
and records R0/R1/R2a/R3 engineering checks. v0.5.2 formal training and official
online metrics have **NOT RUN**. The v0.5 restoration note and all earlier
implementations remain preserved. Older status paragraphs below are historical
records and may describe past, no-longer-running jobs.

**New candidate:** The box-free v0.4 TCSA and slot-prefix SCTM revision is isolated by `MODEL.V04.REVISION: implicit_slot`. Its implementation, independent configuration, real GPU B1/B2, 100-step overfit, 200-sample Pilot, resume and three-domain online diagnostic are documented in [the revision report](docs/v04_tcsa_sctm_revision/README.md). Its independent Batch 2 formal run is **RUNNING** on GPU 1; it has no completed formal checkpoint or official HOT2023 result yet. Existing `legacy` v0.4 checkpoints and their running GPU 2 training/GPU 1 evaluation remain separate.

**Spectral–Spatial–Temporal Adaptation of Segment Anything Model for Hyperspectral Object Tracking**

The current v0.4 implementation is isolated in `sst_samtrack_v04/` and `experiments/sst_samtrack/v04_*.yaml`, following the private repository's v0.4 task book at commit `f33a3223c842b42a56f4692d095fb3fb1175f64c`. [Architecture](docs/v04_architecture.md), [tensor contracts](docs/v04_tensor_contracts.md), [source audit](docs/v04_source_audit.md), [weight transfer](docs/v04_pretrained_weight_report.md), [multidomain data](docs/v04_multidomain_data_report.md), [validation](docs/v04_validation_report.md), and [experiment commands](docs/v04_experiment_plan.md) record the implemented state. Real GPU four-Search steps, fixed-sample overfit, 200-sample Pilot, checkpoint resume, and one complete internal-validation video per HOT2023 domain passed. The 30-epoch three-domain Batch 4 run is **RUNNING** on GPU 2 in `output/v04_hot2023_train_b4_gpu2/`; no formal v0.4 test result is claimed yet. The earlier GPU 1 Batch 2 run and v0.3 training/evaluation were stopped at the user's request. Their sources, checkpoints, logs and completed evaluations remain intact.

The earlier v0.3 specification is [`SST-SAMTrack_Codex_Prompt_v0.3.md`](SST-SAMTrack_Codex_Prompt_v0.3.md). v0.3 is isolated in `sst_samtrack_v03/` and `experiments/sst_samtrack/v03_*.yaml`; the v0.2 model, 30-epoch checkpoints, logs and test results remain intact. v0.2 formal IMEC16 evaluation over 35 sequences gave AUC/DP@20 of 27.25/45.71% (epoch 10), 26.03/39.79% (epoch 20) and 26.73/41.00% (epoch 30). Its separate all-epoch save/evaluate rerun remains active.

v0.3 V1 loads the complete AQATrack tracking HiViT and 512-channel Center Head with exact no-hook backbone parity. V2–V6 add target-conditioned groups, masked native spectral windows, bidirectional deep prompts, an auxiliary SAM2.1 prior and query-based temporal context. An early G=2 Pilot exposed nearly identical soft groups; learnable valid-band-relative centers now separate them. The revised V6 passed real four-Search GPU gradients, 100 fixed-sample updates, a 200-sample Pilot and full resume plus one update. V2/V3/V5 each passed an isolated original-Trainer GPU smoke. A separate checkpointed input-normalization switch now matches the original CSSTrack three-channel HiViT preprocessing. Legacy pre-repair V6 and later v0.3 checkpoints were strictly reloaded using the saved model and training configurations. **The two V1 control runs were stopped on user request on 2026-12-12 during epochs 7 (raw) and 5 (normalized); they are incomplete. The normalized V6 30-epoch run remains RUNNING on GPU 2 in `output/v03_v6_norm_imec16/`. Raw V1 epochs 1/2/3 internal validation AUC were 14.12%/24.17%/17.31%, and DP@20 were 20.11%/39.20%/27.78%. No v0.3 final-test score exists yet.** See [v0.3 architecture](docs/v03_architecture.md), [weight report](docs/v03_pretrained_weight_report.md) and [validation report](docs/v03_validation_report.md).

The sections below document the preserved v0.2 implementation and its historical commands unless explicitly marked with a later version. For the active v0.4 run, use the v0.4 documents linked above rather than the historical commands below.

## v0.2 historical architecture

`TCSA` uses a shared per-band stem and an initial-box target/background descriptor. It emits a differentiable three-channel projection and a separate native spectral pyramid. A stage-wise wrapper runs external SAM2.1 Hiera blocks and injects bidirectional spectral/spatial attention after stages 3 and 4, then applies the official FPN. Template-search attention links the cached first-frame template with each search frame. `SCTM` performs parallel joint attention across all training searches, excluding the query's own slot and known duplicate frames. Online it attends causally to the immutable anchor and up to four processed history entries. The inherited CSSTrack `CenterPredictor` is shared between GT-free preliminary ROI extraction and final localization.

The code does not use mask annotations, SAM2 mask decoder, a reliability threshold, or a memory state machine. Synthetic checks established original head output and inherited crop equivalence for 15/16/25 channels. The original native 16-band Sampler/Processing/Loader, Actor, Trainer and evaluation runner have now completed the named GPU gates. The SAM2 source package must be supplied locally through `SAM2_ROOT`; no checkpoint or dataset is bundled.

## Environment

The checked interpreter is `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python` (Python 3.9.0, PyTorch 2.7.0+cu126). `SAM2_ROOT` must point to a directory containing `sam2/modeling/backbones/hieradet.py`. `SAM2_CHECKPOINT` must point to the matching official SAM2.1 checkpoint. The loader requires at least 98% exact image-encoder key/shape coverage and records a SHA-256 digest. The local verification used SAM2 source embedded in a Samurai checkout, so the upstream SAM2 commit has not yet been independently pinned. Ordinary Codex sandbox commands cannot see `/dev/nvidia*`; approved execution outside that sandbox can use all four RTX 4090s. See [GPU environment](docs/gpu_environment_report.md).

```bash
export SAM2_ROOT=/path/to/pinned/sam2
export SAM2_CHECKPOINT=/path/to/sam2.1_hiera_base_plus.pt
python tools/check_env.py
python tools/inspect_ckpt.py --config experiments/base_plus.yaml
python -m pytest tests -q
```

## Data

Supported input is an actual `[C,H,W]` HSI cube from `.npy` or an explicitly configured 4×4/5×5 mosaic. No RGB conversion is used in the native path. Padded bands are masked. Sensor-specific radiometric scaling and annotation scale must be set in the experiment config. The tested IMEC16 layout is `sequence/HSI/*.png` plus `groundtruth_rect.txt`; the IMEC25 layout is `sequence/imgs/*.tif` plus a root annotation file. For IMEC25 the observed annotation coordinates are in raw mosaic pixels, so `annotation_scale: 5` is used. Verify this for each source version. Fifteen-band real data has not yet been audited.

```bash
python tools/check_data.py --root /path/to/imec16/train --bands 16 --mosaic-cell 4 --scale 1023 --full
python tools/check_data.py --root /path/to/imec25/train --bands 25 --mosaic-cell 5 --scale 255 --annotation-scale 5 --full
```

`--full` decodes every frame; without it, first/middle/last are checked. Mismatched frame and annotation counts fail rather than being silently truncated. The formal native 16-band path uses CSSTrack's four-search `TrackingSampler`, `STARKProcessing`, and `LTRLoader`. `OracleClipDataset` remains a diagnostic contiguous-frame loader. Online crops use the preceding prediction and the inherited `sample_target` geometry.

For 25-band 5×5 mosaics, set `SST_IMEC25_TRAIN` and `SST_IMEC25_TEST` to vetted splits and use `experiments/sst_samtrack/base_plus_imec25.yaml` with dataset name `sst_imec25`. The complete local IMEC25 train root has six frame/annotation length mismatches and is rejected. A separate valid sequence was tested for one CPU Trainer step and four online frames. Explicit 15-band `.npy` cubes are supported by the dataset and model under `SST_HSI15_TRAIN`/`SST_HSI15_TEST`; no real 15-band split has been validated here.

## Training and evaluation

```bash
export SST_HOT2020_TRAIN=/path/to/imec16/train
export SST_HOT2020_TEST=/path/to/imec16/test
export SAM2_ROOT=/path/to/sam2/source
export SAM2_CHECKPOINT=/path/to/sam2.1_hiera_base_plus.pt
python tracking/train.py --script sst_samtrack --config base_plus --save_dir output --mode single
python -c 'from tracking.test_epoch import run_tracker; run_tracker("sst_samtrack", "base_plus", "experiment", dataset_name="sst_hot2020", sequence="bus", threads=0, checkpoint_path="/path/to/SSTSAMTrack_epXXXX.pth.tar")'
python -m tools.verify_trainer_resume --config experiments/sst_samtrack/base_plus.yaml --data-root "$SST_HOT2020_TRAIN" --output output/resume_probe
```

The inherited launcher and Trainer have passed the named GPU gates. SST checkpoints add scheduler, scaler when enabled, RNG, global step, seed, training/model configuration, a data split manifest digest, SAM2 load report and a SHA-256 sidecar. The digest covers root, sequence names/counts and radiometric settings; it is not a byte checksum of every frame. The GPU Pilot test-sequence metric is an engineering diagnostic, not a publication result. The required `SSTtrack_newenv` has the CSSTrack runtime dependencies; pytest was supplied only through temporary links for local tests.

## Multi-source checkpoint initialization (2026-12-11)

`MODEL.PRETRAIN` in the inherited YAML configuration independently controls `SAM2_ENABLED`, `AQATRACK_ENABLED`, `VIPT_ENABLED`, paths and the audited `center_tail` transfer scope. Environment overrides are `SAM2_CHECKPOINT`, `AQATRACK_CHECKPOINT` and `VIPT_CHECKPOINT`; `SAM2_ROOT` points to the external source package. SAM2 Hiera/FPN loads first, followed by compatible AQATrack or ViPT CenterPredictor conv2–conv5 tensors. The first head convolution and its BatchNorm remain newly initialized because the source feature widths differ. ViPT prompts/adapters and SAM2 memory attention do not transfer. AQATrack and ViPT head-tail sources overlap, so enabling both is rejected as a zero-effect third-source transfer. All loading and backbone freezing happen before optimizer construction.

For training resume, the entry verifies the saved SST-SAMTrack checkpoint hash and reconstructs its model configuration from that complete checkpoint. `SAM2_CHECKPOINT` and tracking base checkpoint files are not needed for this path; the same local SAM2 source package remains necessary to instantiate Hiera. The inherited Trainer then strictly restores model, optimizer, scheduler and split metadata.

The official Tiny checkpoint is locally available at `pretrained_models/sam2.1_hiera_tiny.pt` (ignored by Git); its 162/162 Hiera/FPN keys were value-verified. Base-Plus matched 306/306. See [weight audit](docs/pretrained_weight_report.md) and the per-key JSON mappings. Fresh GPU Base-Plus initialization recorded SAM2 `306/306` and AQATrack Center Head tail `69` keys. ViPT's standalone compatible head tail is audited but intentionally disabled in the combined run because it targets those same 69 keys.

The executed G1–G6 commands, real results and current formal process are in [GPU training report](docs/gpu_training_report.md); formal test and metric commands are in [GPU evaluation report](docs/gpu_evaluation_report.md). Run GPU work from an approved GPU-visible context or the actual remote terminal.

```bash
export SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2
export SAM2_CHECKPOINT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2/checkpoints/sam2.1_hiera_base_plus.pt
export AQATRACK_CHECKPOINT=/data/zhouyiqing/tmp/samurai/CSSTrack_SAM2/CSSTrack-HOT2020/pretrained_models/AQATrack-ep150-full-256.pth.tar
export SST_HOT2020_TRAIN=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/train
export SST_HOT2020_TEST=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test
export CUDA_VISIBLE_DEVICES=2

# The 20,000-sample, Batch-4, 30-epoch run is active in tmux session sst_imec16_b4_s20k.
# Inspect its log; do not start a second process in the same output directory.
tail -f output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log

# A separate monitor evaluates each checkpoint actually saved by this live run on GPU 1.
tail -f output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/monitor.log

# Example epoch-30 evaluation through the inherited runner, after that checkpoint exists.
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tracking/test_epoch.py --tracker_name sst_samtrack --tracker_param base_plus --save_name imec16_s20k_ep0030 --dataset_name sst_hot2020 --num_gpus 1 --threads 0 --checkpoint_path output/base_plus_gpu_imec16_b4_s20k/checkpoints/train/sst_samtrack/base_plus_gpu_imec16_b4_s20k/SSTSAMTrack_ep0030.pth.tar --device cuda
```

The test parameter must match the checkpoint model variant; `base_plus` constructs the Base-Plus architecture and loads the full trained checkpoint without rereading any base weight. Checkpoints are saved by the inherited Trainer at epochs divisible by 10 unless save-every-epoch is enabled. `tikzplotlib` and LaTeX are optional for PDF curve output. The previous 60,000-sample run stopped during epoch 1 without a checkpoint; the original isolated 20,000-sample v0.2 run completed at epoch 30 and was evaluated at epochs 10/20/30.

The current live run will save epochs 10, 20 and 30. The independent `sst_s20k_eval` tmux session checks each saved checkpoint's SHA-256 sidecar and runs the original full IMEC16 test evaluator on physical GPU 1, leaving GPU 2 for training. Its per-epoch AUC, DP@20 and sequence results appear under `output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/epoch_XXXX/` after each evaluation finishes. To save **all** epochs in a new run, use `base_plus_gpu_imec16_b4_s20k_each_epoch.yaml` and a new output directory; already-passed epochs in the live run cannot be recovered.

The user approved preserving that run and then starting a fresh 1–30 v0.2 run that saves and evaluates every epoch. The queued job did start and was actively producing one checkpoint per epoch at the start of v0.3 development. Its live status and per-epoch results are in `output/base_plus_gpu_imec16_b4_s20k_each_epoch/`; this document does not claim all 30 epochs are complete.

## Ablation switches

`model.target_condition`, `native_spectral`, `bssi`, `s_to_v`, `v_to_s`, `bssi_stages`, `temporal`, and `spectral_bias` are independently configurable. Use copies of the YAML files and keep data/schedule/seed identical across comparisons. SAM2 temporal weight transfer is not claimed: its 64-dimensional KV memory and one-head RoPE attention do not match the current 256-dimensional eight-head ROI-token SCTM.

## v0.4 SCFA candidate (2026-12-13)

The independent [SCFA revision report](docs/v04_scfa_revision/README.md) documents the explicit native-spectrum conditioning of SAM2 FPN tokens inside BSSI. The existing `implicit_slot` checkpoints and logs remain separate. Seven focused tests, strict old/new checkpoint reconstruction, a full-model zero-residual identity test, real GPU mixed-domain four-Search updates, 100 fixed-sample updates, a 200-sample Pilot, checkpoint continuation and one internal online diagnostic video per HOT2023 domain have passed. These diagnostics are not official validation performance. An independent 30-epoch Batch 4 run is **RUNNING** on physical GPU 2 at `output/v04_hot2023_implicit_slot_scfa_b4_gpu2/`; the configuration saves every epoch. See its log and [validation report](docs/v04_scfa_revision/validation_report.md) for observed progress and remaining work.
