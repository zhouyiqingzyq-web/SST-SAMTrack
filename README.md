# SST-SAMTrack

**Spectral–Spatial–Temporal Adaptation of Segment Anything Model for Hyperspectral Object Tracking**

The current specification is `SST-SAMTrack_Codex_Implementation_v0.2.md` and `SST-SAMTrack_Codex_Prompt_v0.2.md`. This is an in-progress research implementation. The CSSTrack HOT2020 source tree is inherited under `lib/`, `tracking/`, and `experiments/csstrack/`; the new model is registered in the inherited training and evaluation chains. One real-sample CPU Trainer update and resume, plus one 53-frame training-sequence evaluation, have run. GPU validation and complete P0–P7 execution remain blocked. See [engineering alignment](docs/engineering_alignment.md) and [validation report](docs/validation_report.md).

## Architecture

`TCSA` uses a shared per-band stem and an initial-box target/background descriptor. It emits a differentiable three-channel projection and a separate native spectral pyramid. A stage-wise wrapper runs external SAM2.1 Hiera blocks and injects bidirectional spectral/spatial attention after stages 3 and 4, then applies the official FPN. Template-search attention links the cached first-frame template with each search frame. `SCTM` performs parallel joint attention across all training searches, excluding the query's own slot and known duplicate frames. Online it attends causally to the immutable anchor and up to four processed history entries. The inherited CSSTrack `CenterPredictor` is shared between GT-free preliminary ROI extraction and final localization.

The code does not use mask annotations, SAM2 mask decoder, a reliability threshold, or a memory state machine. Synthetic checks established original head output and inherited crop equivalence for 15/16/25 channels. The original native 16-band Sampler/Processing/Loader, Actor, Trainer and evaluation runner completed CPU diagnostics; formal GPU protocol validation remains outstanding. The SAM2 source package must be supplied locally through `SAM2_ROOT`; no checkpoint or dataset is bundled.

## Environment

Python 3.10+, PyTorch, PyYAML, OpenCV, NumPy, and the dependencies of the pinned external SAM2.1 source. `SAM2_ROOT` must point to a directory containing `sam2/modeling/backbones/hieradet.py`. `SAM2_CHECKPOINT` must point to the matching official SAM2.1 checkpoint. The loader requires at least 98% exact image-encoder key/shape coverage and records a SHA-256 digest. The local verification used SAM2 source embedded in a Samurai checkout, so the upstream SAM2 commit has not yet been independently pinned.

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

The inherited GPU training launcher is registered but **not GPU-verified** because this host reports no CUDA device. The inherited Trainer saves model, optimizer, epoch and statistics; SST checkpoints add scheduler, scaler when enabled, RNG, global step, seed, training/model configuration, a data split manifest digest, SAM2 load report and a SHA-256 sidecar. The digest covers root, sequence names/counts and radiometric settings; it is not a byte checksum of every frame. The one-step CPU checkpoints and training-sequence metric are engineering diagnostics, not publication results. Use a compatible environment with the inherited CSSTrack dependencies; the default Python here lacks torchvision.

## Ablation switches

`model.target_condition`, `native_spectral`, `bssi`, `s_to_v`, `v_to_s`, `bssi_stages`, `temporal`, and `spectral_bias` are independently configurable. Use copies of the YAML files and keep data/schedule/seed identical across comparisons. SAM2 temporal weight transfer is not claimed: its 64-dimensional KV memory and one-head RoPE attention do not match the current 256-dimensional eight-head ROI-token SCTM.
