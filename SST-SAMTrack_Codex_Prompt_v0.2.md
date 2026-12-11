# SST-SAMTrack 正式科研工程开发任务（v0.2 完整修订版）

请完整阅读当前工作区内最新的 `SST-SAMTrack_Codex_Implementation_v0.2.md`（2026-12-10 修订版），以其为唯一有效的完整技术与工程实施规范。此前关于训练 Search 强制帧号排序、同帧分组、逐帧递归及训练 FIFO 的要求已取消。不要继续按旧版实现。

项目正式名称：**SST-SAMTrack: Spectral–Spatial–Temporal Adaptation of Segment Anything Model for Hyperspectral Object Tracking**。

## 1. 总体任务与工程原则

在授权工作区内实际建立独立、完整、可训练、可测试、可复现的高光谱单目标跟踪项目。模型方法创新，外围工程继承；源码复用优先，最小必要修改。以实际可运行的 CSSTrack 为唯一主工程基线（没有本地版本时以官方 CSSTrack-HOT2020 为起点），参考 DaSSP-Net、SSTtrack 多域数据、训练和评估实现，利用 SAM2.1、SAMURAI、SAM2Long 的模型技术。逐仓库审计真实源码、commit SHA、许可证、调用链、参数、张量维度及权重；不混合不同项目的 lib 包，不覆盖已有工程及用户未提交修改。

## 2. 外围工程硬性继承要求

除模型总体结构、内部模块、内部交互及模型内数据流外，尽量源码级保持 CSSTrack、DaSSP-Net、SSTtrack 共性实现一致：

- Dataset、原生高光谱解码、Sampler、Processing、DataLoader、TensorDict、采样分布与序列划分。
- 围绕每帧 GT 的中心/尺度扰动、Template/Search 裁剪、Resize、Padding、增强、坐标映射、热图标签生成；仅处理原生波段所必需的通道兼容问题。
- 原多 Search 联合输入、Actor 接口、定位损失及统计、Trainer、优化器、学习率调度、梯度裁剪、DDP/AMP、日志、TensorBoard、权重保存与断点恢复。
- YAML 配置、模型注册、预训练与测试权重加载、原 Center Head、score/size/offset map、cal_bbox、Hann Window。
- 测试时首帧模板初始化、围绕上一帧预测框裁剪、坐标回映及边界裁剪、Tracker/BaseTracker、原评估入口、跟踪结果保存、AUC、DP@20、成功率与精度曲线、数据集官方评估协议。
- 原目录、公共函数、工具脚本和训练测试 CLI；仅补充必要的诊断工具，不另建第二套正式训练或评估框架。

按任务书 L0 原样继承、L1 最小适配、L2 新模型设计进行逐文件管理。保留原配置及原模型可运行性。正式对照配置优先保持 1 Template、4 Search、128/256 裁剪尺寸、原扰动及采样参数、训练预算；显存调试另设配置，变更须记录。

## 3. 三大核心模块

- TCSA：目标条件化原生光谱编码、可学习三通道空间投影及独立原生光谱特征路径，支持 15/16/25 波段和有效波段 mask。
- BSSI：迁移 SAM2.1 Hiera/FPN 预训练空间表征，在 Stage 3/4 实现真正的双向空谱交互，增强后特征进入后续 stage；实现模板搜索关联。冻结主干时保留适配器梯度。
- SCTM：光谱条件化跨帧特征关联，训练多 Search 并行联合，在线当前帧查询已处理历史。训练和测试共享 SCTM、Box Token Encoder、Center Head 参数。默认自研 SCTM，SAM2 时序权重仅经真实语义/维度兼容性核查后迁移，独立消融。

无额外 Mask GT、无人工可靠性阈值、无复杂记忆状态机、无不必要 Diffusion/Mamba/MoE/Kalman。所有核心分支真实参与计算及梯度；支持独立消融。不能虚构权重加载或训练结果。

## 4. 多 Search 并行联合训练（重点修订，强制）

保持原 sampler 和 GT jitter/crop。默认 1 Template + 4 Search，不要求 Search 连续、按真实帧号排序或逐帧执行。真实帧号可选，不是默认 forward 的必需输入。原 slot 顺序保持不变；正确区分 batch 与 search 维。

Template 编码一次；全部 Search 并行完成 TCSA、BSSI、模板搜索匹配，形成前时序 J/S 网格。默认 `joint_bidirectional`：在样本内每个 Search 以自身 dense feature 为 Query、模板 anchor 与其他 Search 的目标 tokens 为 Key/Value；光谱偏置进入注意力 logits。排除自身 slot，真实帧号已知时屏蔽同帧重复 crop 互读，未知时保留原采样，不强制重采样。所有 slot 都参与监督，不跨 batch 混合。

默认用共享原 Center Head 在前时序 J 上生成不依赖 Search GT 的初步预测框，detach 框坐标，以共享 Box Token Encoder/ROIAlign 从 J/S 提取上下文。初步解码不另建 head、不额外监督；核查重复调用的计算和 BN 统计。最终预测仍由共享原 Center Head 完成。GT 用于原裁剪、模板初始化及定位监督，不直接用于默认 Search 上下文构造。

训练不维护在线 FIFO、不逐帧递归、不要求 BPTT，不强制时间编码。随机 context dropout 仅在模型内作用于非 anchor token（建议起始 0.1，可置零）；可选 `parallel_causal` 使用真实帧号 mask 并行实现，无需排序。默认双向训练允许样本内相对未来的 Search 特征，不将其称作严格因果训练。所有 Search 一次联合 forward、联合 loss/backward，按原训练器更新优化器，保持原 Actor flatten 和损失聚合规则。不得仅监督最后一个 Search。

## 5. 在线推理（严格因果）

保持原 Tracker 初始化、测试预处理、上一预测框 search crop、Hann、原 Center Head cal_bbox、query 聚合、map_box_back、clip_box、结果保存与评估。初始模板和 anchor 只生成一次。当前帧 Query 读取 anchor + 已处理历史（FIFO 默认 K=4），使用与训练完全共享的 SCTM 参数。当前帧最终定位后，从前时序 J/S 网格及正确 crop 坐标下的最终预测框抽取 token、缓存供后续帧使用；预测前不得写入。历史 detach、序列间 reset、容量有界。只允许首帧 GT 初始化，绝对禁止测试当前/未来 GT 或未来图像参与预测。实际评估双向训练与在线因果推理的上下文分布差异。

## 6. 实施与验收

按完整任务书 P0—P7 实际开发：源码/环境审计、原生数据、SAM2.1 基线、TCSA/BSSI、SCTM、完整训练链路、真实视频在线推理、正式训练及消融。必须真实执行数据/裁剪/坐标/评估回归、GPU 梯度检查、4 Search 联合训练、无帧号输入、乱序/重复帧、不同 Search 数、样本隔离、ROI 与光谱偏置梯度、关闭随机因素后的 slot 置换等变性、共享参数验证、100 步真实样本过拟合、200 样本 GPU pilot、checkpoint 保存恢复及真实序列跟踪。仅可选并行因果训练模式测试未来上下文隔离；在线一律验证未来帧隔离。未完成、失败或缺少数据/权重/GPU/权限时标记 NOT RUN/FAIL/BLOCKED，记录实际日志，不伪造结果。关键验收未通过不得直接正式训练。

## 7. 最终交付与保密

实际创建和修改完整源码、配置、原入口适配、单元/回归测试及文档，不能只输出计划、伪代码或空壳。提交 `docs/source_audit.md`、`docs/engineering_alignment.md`、`docs/architecture.md`、`docs/tensor_contracts.md`、`docs/experiment_plan.md`、`docs/validation_report.md`、`docs/third_party.md`。逐文件记录来源 commit、原路径、新路径、继承等级、修改原因及真实验证，提供可复查 Git diff、真实训练测试命令、日志、权重路径和剩余问题。所有非模型外围变更必须说明必要性及对公平性的影响。

严格保密：不向外部上传、推送或公开未授权代码、数据、权重、论文、日志、凭据及实验结果；不覆盖原项目、已有修改及虚拟环境。涉及破坏性操作、环境重建或外发须获授权。先检查真实环境及资源，不猜测 GPU 或路径。

现在开始按照最新 v0.2 完整任务书进行实际源码审计、工程继承、模型实现、调试和验证。不要再次只给总体方案分析。
