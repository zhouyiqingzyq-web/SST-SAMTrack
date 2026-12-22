# Formal protocol and reproducible commands

The R0c YAML inherits R0a's official full-training protocol: all 109 legal HOT2023 `training` sequences, domain ratio 1:1:1, one template plus four searches, 10000 random sampled items per epoch, Batch 4, 30 epochs, AdamW and the inherited learning-rate schedule. `TRAIN_ONLY=true` prevents a validation loader. Every epoch saves a complete checkpoint and SHA256 sidecar. These sampled items are not a sequential traversal of every frame.

Interpreter: `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`.

Training (physical GPU 1):

```bash
CUDA_VISIBLE_DEVICES=1 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tracking/train.py --script sst_samtrack --config v052_r0c_no_sam_hot2023_full_b4 --mode single --save_dir /data/zhouyiqing/tmp/SST-SAMTrack/output/v052_r0c_no_sam_hot2023_full_b4
```

The same command uses the Trainer's strict resume when the independent output directory contains R0c checkpoints. Do not run a second copy while training is active.

The source snapshot captured during epoch 1 is `output/v052_r0c_no_sam_hot2023_full_b4/source_snapshot_r0c_20261222.tar.gz`, SHA256 `c0072a4a36187d960b14fc66a14e82ca87b628a16e3762228e616946cc3e5565`. It contains source/configuration and documentation, not external data or pretrained weights. The training process loaded these modules before the snapshot; no R0c source was edited between launch and snapshot except documentation and the monitor argument requirement.

The epoch-30 official validation monitor command is recorded verbatim in `output/v052_r0c_no_sam_hot2023_full_b4/official_validation_epoch30/launch_metadata.json`. It tests all 87 official validation sequences after the checkpoint SHA256 is verified and GPU 1 has at least 20 GiB free. Test logs, per-sequence results and metrics will remain in the same project output tree. The monitor does not use SAM2 root or checkpoint.
