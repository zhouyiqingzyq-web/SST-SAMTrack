# 上次回答与后续核查记录

## 上次回答原文

已继续完成 v0.5.1 E0/E1a 性能诊断整理，更新了[性能原因报告](/data/zhouyiqing/tmp/SST-SAMTrack/docs/v051/performance_root_cause_20261220.md)和[验证状态](/data/zhouyiqing/tmp/SST-SAMTrack/docs/v051/validation_report.md)。

已完成的 GPU 2 配对推理覆盖 Red-NIR、VIS、NIR 三域共四条视频。E0 第 30 轮在 `rednir__rainystreet16` 上，正常裁剪与上一帧 GT 辅助裁剪的平均 IoU 分别为 **44.57% / 63.90%**；在 `nir__car80` 上为 **43.63% / 80.86%**。这些结果支持搜索窗反馈误差是所测视频的性能限制之一，但 GT 辅助结果**不是正式在线测试指标**，尚不能量化它对全部 87 条序列的贡献。

验证方面，诊断脚本通过 `py_compile`；9 组权重与视频组合均为 `PASS_DIAGNOSTIC`，正常路径与原测试保存的整数框逐帧一致。Red-NIR 的 3 帧无效 GT 及反事实裁剪所用的备用规则也已写入报告。未改动训练、权重或原评估任务。

## 本轮后续核查

从 E0/E1a 官方 validation 的第 4 与第 30 轮 `metrics.json` 做逐序列配对：E0 有 58/87 条 AUC 下降，E1a 有 50/87 条下降；E0 的 VIS 为 35/46 条下降。第 30 轮 E1a 相对 E0 仅有 44 条较高、42 条较低、1 条相同。上述是事后探索性比较，不能作为预先确定的模型选择结果。逐序列数据与解释已补入 `../../performance_root_cause_20261220.md`。
