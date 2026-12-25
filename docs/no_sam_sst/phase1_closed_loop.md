# R0c 无 SAM2 第一阶段：闭环与中心尺度诊断

状态：源码已实现，CPU 契约与离线诊断已完成；真实 CUDA 训练、B1/B4 梯度检查和正式 R0d 在线测试为 NOT RUN。

## 已核实的数据流

训练由 `STARKProcessing` 围绕当前 Search GT 加中心/尺度扰动生成裁剪，随后将裁剪后的框映射到 256 像素搜索坐标。R0c 的 Actor 直接对该框计算 focal、GIoU 和 L1。在线由 `sst_samtrack/online.py` 用上一帧预测框调用与 `sample_target` 一致的裁剪几何，再解码 CenterHead；Hann 窗在 CenterHead 解码前乘到 score map。两条路径的裁剪中心来源不同，这是闭环分布差异的直接源码依据。

## 本轮源码改动

- `lib/train/data/processing.py` 记录 `search_target_visible`：裁剪后目标框与有效搜索区域无交集时标为 false。
- `lib/train/actors/sst_samtrack.py` 在 `TRAIN.IGNORE_INVISIBLE_TARGET=true` 时对不可见 Search 关闭中心热图和框回归监督，并记录可见/不可见计数。这样不会强迫背景窗口回归裁剪外的目标。
- `sst_samtrack_v052/model.py` 注册独立 `r0d` 阶段，继承严格无 SAM2 R0c 结构。
- `experiments/sst_samtrack/v052_r0d_closed_loop_hot2023_full_b4.yaml` 是独立配置，保留 R0c backbone/预算，只启用有效监督门控和零初始化中心—尺度解耦分支，不覆盖 R0c。
- `sst_samtrack_v052/center_scale.py` 提供零初始化的解耦尺度反馈，挂在继承的 CenterHead 外层；R0d 仅增加独立尺度校正分支，中心热图/offset 仍由原始 head 产生。
- `tools/diagnose_r0c_closed_loop.py` 只读取已保存预测和 HOT2023 GT，重建预测框驱动的 Search 窗，输出中心误差、对数尺度误差、GT 覆盖率、Hann 权重及小目标/快速运动/尺度变化/完全失覆盖分层。GT 仅用于离线诊断。

## R0c epoch 30 离线诊断

输入：`output/v052_r0c_no_sam_hot2023_full_b4/official_validation_epoch30/epoch_0030/metrics.json`，87 条官方 validation，28,327 个连续有效帧对。结果写入 `/tmp/r0c_diag_test.json`，可用以下命令复现：

```bash
SST_HOT2023_VALIDATION=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/validation \
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tools/diagnose_r0c_closed_loop.py \
  --metrics output/v052_r0c_no_sam_hot2023_full_b4/official_validation_epoch30/epoch_0030/metrics.json \
  --output output/v052_r0c_no_sam_hot2023_full_b4/r0c_epoch30_closed_loop_diagnostic.json
```

初次运行得到：全部帧平均中心误差 22.88 px、对数尺度误差 0.354、目标覆盖率 0.918、完全失覆盖率 7.62%；小目标（短边 <40 px）完全失覆盖率 8.70%；快速运动（相邻 GT 中心位移 >20 px）18.18%；尺度变化（任一边长比例 >1.25）15.54%。这些是预测框与 GT 的回顾性几何统计，不是新的跟踪 AUC，也不能替代正式训练实验。

## 未完成

1. 需要在官方 training 全部 109 条序列上做预测误差回放，记录 GT 扰动与预测回放的中心/尺度/覆盖分布。
2. 需要将 `r0d` 在合法 CUDA 上做 B1/B4 反向、checkpoint 恢复、在线序列回归和 30 轮正式训练；当前环境的 GPU 访问未获批准。
3. 中心—尺度联合状态头的正式二因素实验尚未开始；本轮先隔离监督有效性，避免把新光谱/时序模块混入因果比较。

CPU 契约可复现：

```bash
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tools/verify_r0d_cpu.py
```
