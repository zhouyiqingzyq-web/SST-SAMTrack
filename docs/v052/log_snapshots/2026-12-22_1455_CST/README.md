# R0a training and official validation snapshot

Captured on 2026-12-22 14:55 CST from `/tmp/sst_v052_r0a_full_seed42`. The training and evaluation logs in this directory are copied snapshots, not live files. `*.log.gz` are gzip-compressed complete files as read at capture time. `epoch_0007/test.log.gz` is a partial log because epoch 7 was RUNNING. `manifest.json` records every copied file's size and SHA256. Checkpoints, image data and pretrained weights are excluded.

The user asked to move the existing per-epoch evaluation to GPU 0, clarifying that “epoch: 0” referred to the GPU number. The previous GPU 2 monitor was stopped after its test child was confirmed absent. A new GPU 0 monitor began with the same results directory; completed epochs 1 and 2 were reused. At this snapshot, epochs 1–6 passed and epoch 7 was running. Full details and exact metrics are in `status.json` and `metrics.json` for each epoch.

## Relevant visible question and answer

**User:** “继续在epoch：0上测试评估”

**Clarification:** “迁移评估到 GPU 0”

**Assistant:** “已将 v0.5.2 R0a 的逐轮评估迁移到 **GPU 0**。新监控进程 PID **1908885** 正在运行，epoch 3 已在 HOT2023 官方 validation 上开始在线测试；后续会依次评估剩余权重。epoch 1、2 的已完成结果已保留，不会重复测试：AUC 分别为 **62.64%**、**62.94%**。当前 epoch 3 尚未得出指标。进度见监控日志。”

**User:** “当前项目版本的程序以及日志以及上述问答回复上传至GitHub仓库”

This record contains the visible exchange relevant to this snapshot. It does not claim to reproduce unavailable conversation turns or any private reasoning/tool transcript.
