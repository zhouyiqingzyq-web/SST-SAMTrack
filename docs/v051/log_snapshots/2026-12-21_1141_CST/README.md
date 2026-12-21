# v0.5.1 E0/E1a 日志快照（2026-12-21 11:41 CST）

本目录保存 E0 与 E1a 两组训练日志（无损 gzip 压缩）、内部开发集逐轮监控日志、HOT2023 官方 validation 逐轮监控日志，以及从 60 个原始 `metrics.json` 提取的逐轮 AUC、DP@20、序列数与 checkpoint SHA256。原始文件均来自 `/tmp/sst_v051_e{0,1a}_internal_full_b4_20261219/`；`manifest.json` 记录快照文件的源路径、字节数和 SHA256。训练权重、原始影像、逐帧预测和每轮大体积 `test.log` 不在本快照中。

两组官方 validation 的 60 个逐轮 `metrics.json` 均为 PASS，每轮覆盖 87/87 条序列。E0 总监控日志记录了 29 轮 PASS；第 4 轮先前独立完成，见 `e0_official_epoch4_monitor.log`。E1a 总监控记录 30 轮 PASS。E0 第 30 轮 AUC 58.08%、DP@20 80.26%；E1a 第 30 轮 AUC 58.28%、DP@20 80.50%。训练仅使用官方 training 的 87 条内部训练序列，官方 validation 的逐轮结果属于重复使用后的探索性诊断。详细分析见 `../../performance_root_cause_20261220.md`。

`previous_reply.md` 保存本次同步请求之前的助手回答原文与本轮新增分析，不将 GT 辅助裁剪数值表述为正式在线指标。
