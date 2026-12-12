# v0.4 implicit TCSA and slot-prefix SCTM revision

This is an **independent v0.4 topology** selected by `MODEL.V04.REVISION: implicit_slot`. The existing `legacy` topology, running GPU training, checkpoints and evaluation results remain separate. The new YAML is `experiments/sst_samtrack/v04_hot2023_implicit_slot_b4.yaml`; use a new output directory when training it.

See [the architecture figures](architecture_diagrams.md), [tensor contracts](tensor_contracts.md), [source audit](source_audit.md), [parameter state](parameter_trainability.md), [validation](validation_report.md), and [controlled comparisons](ablation_plan.md).

## Data flow

```mermaid
flowchart LR
  Z[Template native bands] --> W[Masked 3D windows and window attention]
  W --> Q[Masked window mean and learned spatial attention: q_z]
  Q --> P[Smooth-centre group and SAM projections]
  Q --> A[Conditional native-window aggregation]
  P --> H[Shared HiViT tracking groups]
  A --> V[ViPT spectral ViT]
  H <--> B[Two BSSI stages]
  V <--> B
  B --> F[Group fusion: F and S]
  F --> E[Learned visual and spectral queries]
  E --> C[Slot-prefix SCTM, no ROI anchor]
  C --> Head[Shared Center Head]
```

The original Actor still reads GT for crop processing and localization loss. In this topology it does **not** pass the template box to the model. The online tracker uses the first GT to crop the initial template and uses the previous prediction for each later Search crop; it does not pass the cropped box into TCSA or SCTM. `q_z` comes from native template windows and is shared by all four Searches of one sample.

```text
             M1 M2 M3 M4
Search 1      0  0  0  0
Search 2      1  0  0  0
Search 3      1  1  0  0
Search 4      1  1  1  0
```

With `HISTORY=3`, the context grows from 0 to 4, 8 and 12 target tokens. Empty context returns the original tracking feature exactly. Online inference appends pre-temporal tokens only after the Center Head prediction and bounds the FIFO at three processed slots.

## Status

| Item | Status | Evidence |
| --- | --- | --- |
| Box-free TCSA and cached template query | PASS | Source and fixed-crop box-independence check; maximum q/group/prediction difference 0.0 |
| Learnable visual/spectral queries and prefix SCTM | PASS | Six `unittest` cases; parallel/online comparison, gradients and BF16 query attention |
| Four-Search complete model forward | PASS (CPU structural check) | Four finite Center Head outputs; no pretrained weights loaded in this check |
| Complete model backward | PASS (CPU, T=2) | Finite loss; new TCSA, query, beta, gamma and Center Head gradients observed |
| Old v0.4 checkpoint compatibility | PASS | Epoch 1 legacy checkpoint loaded with `strict=True`, 776 keys |
| Real GPU four-Search B1/B2 | PASS | GPU 1 real HOT2023 sampler/Actor updates; see [validation report](validation_report.md) |
| Real GPU 100-step overfit, 200-sample Pilot and resume | PASS | Separate GPU 1 artifacts; see [validation report](validation_report.md) |
| Real GPU B4 | NOT RUN | Current GPU 1 evaluator and GPU 2 trainer preserved |
| Three-domain online diagnostic | PASS | One training-internal held-out video per domain with Pilot checkpoint |
| Formal Batch 2 training | RUNNING | Physical GPU 1; `output/v04_hot2023_implicit_slot_b2_gpu1/`, launcher PID 923947 |
| Formal HOT2023 evaluation of this revision | NOT RUN | No new revision epoch checkpoint exists yet |

Run the isolated checks with:

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
OMP_NUM_THREADS=1 XDG_CONFIG_HOME=/tmp/sst_codex_config PYTHONPATH=. \
  /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python \
  tests/test_v04_implicit_revision.py -v
```

The earlier design documents named in the pasted request (`SST-SAMTrack_Codex_Prompt_v0.4.md` and `docs/v04_upgrade/*`) are absent from this local workspace snapshot. This revision used the pasted task, current source and checked-in v0.4 reports. No remote source was uploaded or modified.

## Training and future evaluation commands

The validated Batch 2 run was started on physical GPU 1 on 2026-12-12, alongside the existing legacy GPU 2 training and GPU 1 evaluator; none was stopped. The new output path is separate. The same command resumes from the latest complete checkpoint in its own directory after the current process has ended.

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
CUDA_VISIBLE_DEVICES=1 SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2 \
  /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tracking/train.py \
  --script sst_samtrack --config v04_hot2023_implicit_slot_b2_gpu1 \
  --save_dir /data/zhouyiqing/tmp/SST-SAMTrack/output/v04_hot2023_implicit_slot_b2_gpu1 \
  --mode single --use_wandb 0
```

Once a **revised** checkpoint exists and an epoch has been selected using only the training-internal held-out split, the inherited online test entry accepts:

```bash
cd /data/zhouyiqing/tmp/SST-SAMTrack
CUDA_VISIBLE_DEVICES=1 SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2 \
SST_HOT2023_VALIDATION=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/validation \
  /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tracking/test_epoch.py \
  --tracker_name sst_samtrack --tracker_param v04_hot2023_implicit_slot_b2_gpu1 \
  --save_name v04_implicit_final --dataset_name sst_hot2023_all \
  --checkpoint_path /data/zhouyiqing/tmp/SST-SAMTrack/output/v04_hot2023_implicit_slot_b2_gpu1/checkpoints/train/sst_samtrack/v04_hot2023_implicit_slot_b2_gpu1/SSTSAMTrackV04_ep0030.pth.tar \
  --device cuda --num_gpus 1 --threads 0
```

The checkpoint in the test command is a **future expected path**, not an existing result. Its epoch should be replaced with the internally selected epoch after that experiment is actually trained.
