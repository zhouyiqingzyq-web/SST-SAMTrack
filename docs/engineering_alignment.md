# Engineering alignment — v0.2 (2026-12-11)

The local CSSTrack HOT2020 source at `/data/zhouyiqing/tmp/MUST/baselines/official_csstrack_00cccaa` labels upstream commit `00cccaa336183fc4a909e106b3000d5954d9e017`; this label is not independently verified from a Git checkout. The [inheritance manifest](inheritance_manifest.tsv) records 129 inherited files, their original/new paths and SHA-256 values: 118 exact and 11 modified. New files are listed below. The working directory has no project Git commit.

| Inherited file | Required modification | Verification and fairness effect |
|---|---|---|
| `lib/models/__init__.py` | Defer HiViT import until baseline construction to allow new model import in the CPU audit environment. | No baseline mathematics changed; original baseline execution remains NOT RUN. |
| `lib/train/data/image_loader.py` | Make `jpeg4py` optional, keeping OpenCV fallback. | JPEG baseline regression NOT RUN. |
| `lib/utils/box_ops.py` | Inline xyxy box area because the default CPU Python lacks torchvision. | Original GIoU was used in real sample updates; numerical torchvision comparison NOT RUN. |
| `lib/train/data/sampler.py` | Add optional selected frame IDs to the sample metadata, preserving `random.choices` and original search distribution. | Four unordered searches observed. Duplicate-frame masking can use IDs; no new sampler. |
| `lib/train/base_functions.py` | Register native HSI dataset, remove RGB-only intensity/normalization transforms for it, and add SAM2 parameter grouping. | Original `TrackingSampler`, `STARKProcessing`, and `LTRLoader` still run. Radiometry changes are necessary for native data and change the input domain from the RGB-like baseline. |
| `lib/train/train_script.py` | Register SST model and Actor; keep original Trainer, optimizer and schedule entry. | One real CPU update through `LTRTrainer` passed for batch 1 and batch 2. CUDA launcher NOT RUN. |
| `lib/train/run_training.py` | Record the launcher's existing seed on Settings for checkpoint metadata. | Sampling and initialization remain unchanged. |
| `lib/train/trainers/base_trainer.py`, `ltr_trainer.py` | Save SST-only resume metadata, hash sidecar and global step; restore optimizer/scheduler/scaler/RNG; optional every-epoch save for diagnostics. | Real sample save/resume verified. Baseline branch remains compatible by construction; baseline regression NOT RUN. |
| `lib/test/evaluation/datasets.py`, `tracker.py` | Register native 16-band dataset and decode path for new tracker only. | 53-frame sequence completed through inherited runner; baseline image reader is unchanged for other trackers. |

New model and integration files: `sst_samtrack/{model,spectral,backbone,temporal,head,geometry,online}.py`, `lib/train/dataset/{hsi3d_native,hsi_sequence_native}.py`, `lib/train/actors/sst_samtrack.py`, `lib/config/sst_samtrack/config.py`, `lib/test/tracker/sst_samtrack.py`, `lib/test/parameter/sst_samtrack.py`, `lib/test/evaluation/{sst_hot2020dataset,sst_hsidataset,local}.py`, and `experiments/sst_samtrack/*.yaml`. The new dataset/reader is needed because the inherited HOT2020 test dataset assumes a different annotation path and converts the mosaic to per-frame 8-bit normalized values. The generic native adapter supports explicit 15-band cubes and 25-band 5×5 mosaics while keeping the original Sampler and Processing. `local.py` uses environment variables and contains no private path.

`CenterPredictor`, `sample_target`, box conversion, focal/GIoU/L1 loss, `LTRTrainer`, `BaseTracker`, and the evaluation output format are inherited. The original tracking sampler selects four searches with replacement, so the joint Actor keeps search-major/batch-minor flattening. A two-sample regression caught and fixed an incorrect predicted-box shape; a real batch-two CPU update then passed.

The checkpoint adds a digest of the data root, sequence names/counts and radiometric settings, plus the full training configuration and SAM2 checkpoint report. Resume rejects a changed split. This digest is a manifest identity check, not a checksum of every frame's bytes. A vetted valid IMEC25 sequence completed one CPU four-search update and four online frames. The complete IMEC25 split remains blocked by six annotation-length mismatches.

`tools/train.py`, `sst_samtrack/data.py:OracleClipDataset`, and `tools/eval.py` remain diagnostic alternatives. Formal experiments should use `tracking/train.py` and the inherited evaluation runner after GPU gates pass. No public source or data was uploaded.
