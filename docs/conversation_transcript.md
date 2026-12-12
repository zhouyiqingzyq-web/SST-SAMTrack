# SST-SAMTrack 对话记录

来源：本地 Codex 会话日志中可读取的用户与助手可见文本消息。
不包含工具调用、工具输出、内部推理、系统提示和环境元数据。时间为 UTC。

## 1. 用户 · 2026-12-10T14:09:53.140Z

SST-SAMTrack。SST-SAMTrack 正式科研工程开发任务

请完整阅读当前工作区中的 `SST-SAMTrack_Codex_Implementation.md`，将其作为本项目的核心技术设计规范和工程实施任务书。

项目正式名称：

**SST-SAMTrack: Spectral–Spatial–Temporal Adaptation of Segment Anything Model for Hyperspectral Object Tracking**

## 一、总体任务

基于 CSSTrack、DaSSP-Net、SAM2.1、SAMURAI、SAM2Long、SSTtrack、DRSST-Net 等公开项目源码，建立独立、完整、真实可训练、可测试、可复现的高光谱单目标跟踪科研工程。

以 CSSTrack 为基础工程框架，利用 DaSSP-Net 的多域光谱适配技术，迁移 SAM2.1 的预训练空间表征及经过兼容性验证的时序参数，实现三个核心创新模块：

1. TCSA：Target-Conditioned Spectral Adaptation。
2. BSSI：Bidirectional Spectral–Spatial Interaction。
3. SCTM：Spectral-Conditioned Temporal Modeling。

保留统一的 Center-based Tracking Head。

## 二、实施要求

首先全面学习、分析和审计相关开源项目的真实源码、网络结构、模块调用关系、训练流程、测试流程、张量形状、权重加载方式及依赖关系。

严格按照 Markdown 任务书中的总体架构、模块细节、模块内部数据流、模块间数据流、张量契约和训练推理逻辑实施。

不要只输出分析报告、技术建议、伪代码或项目目录。需要实际创建和修改源码文件，完成真实工程实现。

保留现有工程及数据，不覆盖、不删除原始项目，不擅自破坏已有虚拟环境。

## 三、硬性技术约束

- 支持原生15、16、25波段高光谱数据。
- 不依赖额外Mask GT监督。
- 保留独立的原生光谱信息路径。
- 不引入人工可靠性门限及复杂记忆状态机。
- 不引入不必要的Diffusion、Mamba、MoE或Kalman模块。
- SAM2.1预训练参数必须真实加载并检查匹配情况。
- 冻结Backbone时确保光谱适配器仍能获得真实梯度。
- 历史信息必须符合严格因果性，测试时不得使用当前帧及未来帧GT。
- 所有核心模块必须实际参与前向传播与训练，不允许空壳模块或无效分支。
- 所有模块支持独立消融。
- 不伪造训练、测试、梯度、精度或性能结果。
- 严格保密，不向外部上传未公开代码、数据、模型、论文及实验结果。

## 四、执行与验证

按照任务书规定的 P0—P7 顺序开展工程实现。

每完成一个阶段，实际执行相应测试，记录真实运行命令、结果、错误原因及修复情况。发现问题时优先定位并修复，不要在关键链路未验证通过时直接开始正式训练。

尤其需要完成真实GPU前向与反向传播、三模块梯度检查、100步真实样本过拟合、200样本GPU pilot、checkpoint保存与恢复、真实序列在线跟踪，以及完整的训练测试链路验证。

对于当前环境无法完成的部分，明确标记BLOCKED或NOT RUN，并说明缺失条件，不得使用虚构结果代替。

## 五、最终交付

最终交付完整的SST-SAMTrack源码工程、训练配置、训练和测试命令、消融配置、测试程序、模型架构说明、模块数据流说明、源码继承说明、依赖环境说明、实验计划及真实工程验证报告。

现在开始按照任务书进行源码审计和实际工程开发，而不是再次重复总体方案分析。

## 2. 助手 · 2026-12-10T14:10:03.999Z

我先完整读取任务书并盘点现有源码、数据、权重和运行环境，然后从 P0 开始落地实现与验证。每阶段会记录实际执行结果；需要 GPU 或外部源码但当前缺失的环节会明确标记。

## 3. 助手 · 2026-12-10T14:10:51.801Z

任务书已读完。当前目录只有规范文件；本机默认 Python 是 CPU 版 PyTorch，`nvidia-smi` 也无法访问驱动。邻近目录存在 CSSTrack、DaSSP-Net 和部分 SAM2 源码，我会先只读审计这些本地副本，并在当前工作区建立独立工程。

## 4. 助手 · 2026-12-10T14:12:41.525Z

源码审计确认：本地 SAM2 副本包含 2.1 配置及一个 base+ 权重，但没有发现 Tiny/Small 权重；CSSTrack 的 Center Head、训练 actor 和跟踪器接口已定位。由于 CSSTrack 本地副本未见明确许可证，我会独立实现兼容的数据与中心头接口，通过外部 SAM2 包加载官方编码器，避免复制未确认许可的源码。

## 5. 助手 · 2026-12-10T14:16:59.353Z

核心前向链已落地：TCSA 双路径、按 Hiera stage 插入的 BSSI、模板搜索交互、因果历史 SCTM 和中心头已经串接。接下来先做 CPU 形状与梯度测试，修复接口或数值问题；GPU、真实数据和完整训练会单独按实际环境状态报告。

## 6. 用户 · 2026-12-10T14:27:26.721Z

继续

## 7. 助手 · 2026-12-10T14:27:34.442Z

继续验证已实现的代码。我会先运行单元测试和本地真实 16 波段样本的 CPU 训练步，处理发现的问题，再补齐审计与验证记录。

## 8. 助手 · 2026-12-10T14:29:34.997Z

单元测试已通过（4/4），关闭 BSSI 后，stage wrapper 与本地 SAM2 官方图像编码器的四层 FPN 输出逐元素一致。真实 16 波段样本的首个训练步正在运行；首次启动暴露了脚本导入路径问题，已修复并重跑。

## 9. 助手 · 2026-12-10T14:37:12.507Z

真实样本链路已有首个可核查结果：本地 IMEC16 训练集识别出 40 个序列、12,839 帧，抽查的 120 帧解码与框均通过；SAM2.1 base+ 图像编码器权重匹配 306/306。CPU 上完成了 1 个训练步、一次 checkpoint 恢复后的后续步骤，以及 2 帧在线跟踪调用。它们只证明链路可运行，尚不代表模型收敛或有效跟踪精度。

## 10. 助手 · 2026-12-10T14:40:19.778Z

25 波段数据也已定位并实际解码抽查。审计发现该训练集有 6 个序列的帧数与标注行数不一致；数据加载器现在会在训练时拒绝这些序列，检查工具会列出具体序列和计数，避免静默错配。下一步整理源码继承、张量流和 P0–P7 状态，并复测梯度记录。

## 11. 助手 · 2026-12-10T14:48:00.185Z

完成了首条完整在线序列验证：使用仅训练 1 步的 CPU checkpoint，在本地 IMEC16 训练集 `bus` 序列上从首帧初始化并跟踪全部 53 帧，AUC 为 0.0353、DP@20 为 0.0189，模型部分约 3.37 FPS。数值很低，符合当前模型尚未训练完成的状态；我会在报告中明确标为工程闭环验证，不能作为科研性能结论。

## 12. 助手 · 2026-12-10T14:53:40.749Z

目前新增的解码测试也通过了，累计 6/6：覆盖真实格式接口所需的 15 通道 `.npy`、25 波段 5×5 mosaic 波段顺序，以及模型与因果历史测试。16 波段训练集的全帧解码扫描正在运行；结束后我会把全量结果写入验证报告。

## 13. 助手 · 2026-12-10T15:00:48.487Z

16 波段训练集全帧扫描已完成：40 个序列、12,839/12,839 帧解码通过，未发现非有限值或无效框。训练与测试集有 10 个同名序列，因此不能只凭名称判断是否重复；对两侧各序列的首、中、末帧共 225 个文件做 SHA-256 抽查，未发现跨 split 相同文件。25 波段有效序列的全帧扫描仍在运行。

## 14. 助手 · 2026-12-10T15:03:44.417Z

25 波段扫描还在执行，当前没有新的错误输出。测试现已补充按 batch 混合有效历史的情况：无合法历史的样本严格返回原始特征，未来帧 token 不参与过去帧注意力，6 项测试仍全部通过。

## 15. 助手 · 2026-12-10T15:08:59.985Z

25 波段有效序列的全帧扫描结束：49 个标注长度匹配的序列、11,682/11,682 帧解码通过。工具仍以失败状态退出，因为另外 6 个序列的帧数与 GT 行数不符；这些序列没有被当作可训练样本。现在继续扫描 16 波段测试 split 的全部帧，并更新最终验证报告。

## 16. 用户 · 2026-12-10T15:10:27.134Z

# Context from my IDE setup:

## Active file: sst_samtrack/model.py

## Open tabs:
- model.py: sst_samtrack/model.py

## My request:
# SST-SAMTrack 正式科研工程开发任务（v0.2 最新修订版）

请完整阅读当前工作区内的两个文件：

- `SST-SAMTrack_Codex_Implementation_v0.2.md`
- `SST-SAMTrack_Codex_Prompt_v0.2.md`

将最新修订版作为本项目统一的技术设计和工程实施规范，替代此前所有存在冲突的旧版本要求。

项目正式名称：

**SST-SAMTrack: Spectral–Spatial–Temporal Adaptation of Segment Anything Model for Hyperspectral Object Tracking**

## 一、核心任务

基于 CSSTrack、DaSSP-Net、SSTtrack、SAM2.1、SAMURAI、SAM2Long 等公开项目的真实源码，构建独立、完整、可训练、可测试、可复现的高光谱单目标跟踪科研项目。

首先深入学习、理解及审计上述项目的真实源码、工程目录、类与函数、调用关系、模型结构、数据流、张量维度、训练和测试机制。

随后实际开展工程继承、模型实现、接口适配、调试和验证，而不是仅输出概念分析、伪代码和项目目录。

## 二、最高优先级工程开发原则

模型方法创新，外围工程继承；源码复用优先，最小必要修改。

除了模型总体结构、模型内部方法、模块内部结构、模块间交互及模型内部数据流之外，其余共性工程内容必须尽可能与 CSSTrack、DaSSP-Net、SSTtrack 等高光谱目标跟踪开源项目对标和一致。

以 CSSTrack 为唯一主工程基线，以 DaSSP-Net 和 SSTtrack 为重点补充参考。

优先继承：

1. 数据集读取、加载、原生高光谱数据解码。
2. Dataset、Sampler、Processing、DataLoader、TensorDict。
3. 围绕真实目标框的中心扰动、尺度扰动、采样、裁剪、Resize、Padding和数据增强。
4. Template与多个Search的联合组织及处理机制。
5. Train Actor、通用定位损失和训练统计。
6. Trainer、反向传播、优化器、学习率调度、梯度裁剪。
7. 训练日志、TensorBoard、权重保存和断点恢复。
8. YAML配置、训练参数、测试参数及预训练加载流程。
9. 原Center Head、热图标签、边界框转换及解码。
10. 测试时围绕上一帧预测框的搜索区域裁剪。
11. Hann Window、坐标回映、边界裁剪及在线跟踪状态更新。
12. Tracker、BaseTracker、测试入口及多GPU评估。
13. AUC、DP@20、成功率曲线、精度曲线及官方评估协议。
14. 原工程目录、文件组织、公共函数和工具脚本。

不重复开发已有功能，不随意改变原工程数据处理及训练测试协议，不进行无意义的大规模重构。

## 三、模型创新模块

严格按照最新版完整任务书中的结构、数据流和张量契约实现：

- TCSA：Target-Conditioned Spectral Adaptation。
- BSSI：Bidirectional Spectral–Spatial Interaction。
- SCTM：Spectral-Conditioned Temporal Modeling。

使用 SAM2.1 Hiera 及 FPN 预训练空间表征，结合原生光谱适配、双向空谱交互和跨帧时序特征关联。

预测头优先直接复用 CSSTrack 原 Center Head。

支持原生15、16、25波段输入，不依赖额外 Mask GT，不引入人工可靠性门限、复杂记忆状态机及其他不必要模块。

## 四、多Search联合训练专项要求

这是本次v0.2修订的核心内容。

保留CSSTrack原有的1个Template和4个Search联合训练方式，以及原采样分布、扰动、裁剪和数据增强机制。

训练阶段：

- 不强制连续帧采样。
- 不强制真实帧号排序。
- 不强制按照时间顺序逐帧执行。
- 不强制维护在线历史FIFO。
- 不强制使用时间位置编码。
- 不重新设计Sampler和DataLoader。

Template尽量只编码一次。

多个Search并行完成TCSA、SAM2.1空间表征提取、BSSI及模板搜索关联，随后通过SCTM完成多Search联合跨帧特征学习。

默认采用joint_bidirectional跨帧关联机制。每个Search以自身空谱特征为Query，以Template anchor及其他Search目标Token为Key和Value，通过光谱条件化注意力学习帧间目标关联及互补信息。

默认使用共享Center Head产生不依赖Search GT的初步预测框，通过共享Box Token Encoder提取上下文特征。具体实现按照任务书执行，不新建独立预测头。

避免自身slot关联及跨样本信息串扰。真实帧号仅作为可选信息，用于已知重复帧屏蔽、时间编码或并行因果消融，不作为默认训练的必要条件。

所有Search均通过共享Center Head完成最终定位，参与联合损失计算。保留原Actor的输出组织、监督及损失聚合方式。

每个Batch执行联合前向传播、联合损失、反向传播及原训练器优化流程，不对每个Search分别进行独立优化器更新。

训练阶段重点学习帧间目标特征的关联性、互补性、光谱判别性及外观变化，不需要严格模拟在线逐帧推理过程。

## 五、在线测试专项要求

在线测试保持严格因果性。

首帧初始化Template及目标anchor。

后续帧围绕上一帧预测框进行搜索区域裁剪，并保持原CSSTrack的Hann Window、Center Head解码、坐标回映及边界裁剪流程。

当前Search作为Query，Template及已处理历史帧目标Token作为Key和Value，通过与训练阶段共享参数的SCTM完成时序特征增强。

当前帧完成最终定位后，才从前时序空谱特征及最终预测框对应区域中提取目标Token，更新有限容量历史FIFO，供后续帧使用。

测试过程中不得使用当前帧或未来帧Ground Truth，不得访问未来图像。

训练与测试共享TCSA、BSSI、SCTM、Box Token Encoder及Center Head，不构建两套独立网络。

## 六、实际工程实施与验证

按照完整任务书P0—P7阶段开展：

- 源码与环境审计。
- 原生高光谱数据链路验证。
- SAM2.1预训练基础跟踪模型。
- TCSA和BSSI实现。
- SCTM多Search联合时序模块。
- 完整训练链路验证。
- 真实视频在线跟踪。
- 正式训练与消融实验。

必须真实执行：

- 原工程数据、扰动、裁剪及坐标转换对标。
- 真实GPU前向及反向传播。
- 三大核心模块梯度检查。
- 4个Search联合训练。
- 无帧号、乱序、重复帧及不同Search数量测试。
- 跨帧特征关联与样本隔离测试。
- 训练测试共享参数验证。
- 100步真实样本过拟合。
- 200样本GPU pilot。
- 权重保存与断点恢复。
- 真实视频在线跟踪及指标计算。
- 在线未来帧信息隔离检查。
- 原基线工程回归验证。

对于缺少运行条件的部分，明确标记BLOCKED或NOT RUN；不得伪造任何源码检查、训练日志、梯度、精度或性能结果。

## 七、最终交付

交付完整源码、模型结构、配置文件、训练测试命令、消融配置、验证工具及以下文档：

- `docs/source_audit.md`
- `docs/engineering_alignment.md`
- `docs/architecture.md`
- `docs/tensor_contracts.md`
- `docs/experiment_plan.md`
- `docs/validation_report.md`
- `docs/third_party.md`

逐文件记录原项目、原始路径、新工程路径、commit SHA、继承关系、具体修改及真实验证结果。

所有模型之外无法保持一致的共性内容必须明确说明修改必要性及对实验公平性的影响。

严格保密，不向外部上传未公开源码、模型、数据、权重、论文、日志及实验结果。保留原有工程、已有修改和虚拟环境。

现在开始按照最新版v0.2完整任务书开展实际源码审计、工程继承、模型实现、调试和验证，不要再次停留在概念方案分析阶段。

## 17. 助手 · 2026-12-10T15:10:35.750Z

收到 v0.2 修订。它改变了训练时序机制：默认改为 1 Template + 4 Search 的并行联合关联，在线推理仍保持因果历史。我会先完整读取两个新文件，再按新规范调整现有实现；当前仍在运行的只读数据扫描可以继续完成。

## 18. 助手 · 2026-12-10T15:16:03.773Z

v0.2 的模型时序路径已改为并行联合前向：Template 编码一次，Search 在 `B×T` 维折叠后并行编码；同一个 SCTM 在训练时读取 anchor 和其他 Search token，在线时读取 anchor 与已处理历史。初步框由共享 Center Head 无 GT 解码，Box Token Encoder 在两条路径复用。新增的 Search 数量、乱序/重复帧、置换等变性、自身 slot 排除、样本隔离和可选因果模式测试目前 12/12 通过。

## 19. 助手 · 2026-12-10T15:16:56.946Z

我会先核对 v0.2 两份任务书、当前源码和已有测试记录，接着沿现有实现推进下一项可验证的工程工作。

## 20. 助手 · 2026-12-10T15:17:35.992Z

v0.2 已核对：当前代码有并行多 Search 的模型路径，但训练、测试入口仍是独立原型，尚未接入 CSSTrack 原工程。环境也没有可用 CUDA。我先审计本地 CSSTrack 的真实入口和文件，再做最小接入。

## 21. 助手 · 2026-12-10T15:18:59.044Z

审计确认了两处会影响 v0.2 对齐的差异：当前预测头是自写 GroupNorm 版本，线上解码也没使用原 Hann Window。我会接入 CSSTrack 的 `CenterPredictor`，并把原版解码用于初步框与线上定位。

## 22. 助手 · 2026-12-10T15:24:05.819Z

原 Center Head 接入后，真实 IMEC16 样本的 CPU 联合反传已跑通，TCSA、BSSI、SCTM 都有梯度。当前验证只是一轮原型训练；GPU、原 Sampler 和 Trainer 链路仍需分别验证。

## 23. 助手 · 2026-12-10T15:30:06.316Z

4 Search 配置下的真实 IMEC16 CPU 单步联合训练已通过，四个 Search 一次前向和一次优化器更新，三模块梯度均非零。它仍使用诊断数据加载器；我会在报告中把这一点与原 CSSTrack 训练链路区分开。

## 24. 助手 · 2026-12-10T15:41:20.562Z

下一步我会把新模型的 Actor 接到已继承的 CSSTrack 数据契约：保留原 Sampler 与 Processing，只为原生波段和模型调用增加必要适配。当前环境缺少原训练入口依赖且无 CUDA，接入后的真实训练状态会单独标注。

## 25. 用户 · 2026-12-11T01:04:17.617Z

# Context from my IDE setup:

## Active file: sst_samtrack/model.py

## Open tabs:
- model.py: sst_samtrack/model.py

## My request:
继续

## 26. 助手 · 2026-12-11T01:04:23.492Z

我继续完成昨天开始的 CSSTrack 接入：先检查新增 Actor、原生数据适配和原训练入口是否能导入，再修复实际报错，最后更新验证记录。

## 27. 用户 · 2026-12-11T01:09:33.783Z

# Context from my IDE setup:

## Active file: sst_samtrack/model.py

## Open tabs:
- model.py: sst_samtrack/model.py

## My request:
继续

## 28. 助手 · 2026-12-11T01:09:44.685Z

原 CSSTrack 的 `TrackingSampler → STARKProcessing → LTRLoader → 新 Actor` 已用真实 IMEC16 样本跑通一次四 Search 联合反传，三模块都有梯度。继续处理原 Trainer 的 checkpoint 恢复：源码目前会跳过 optimizer 状态，我会仅对新模型补齐恢复，并验证保存与续训。

## 29. 助手 · 2026-12-11T01:11:02.946Z

## 交接摘要

**任务依据**：已完整阅读 `SST-SAMTrack_Codex_Implementation_v0.2.md` 和 `SST-SAMTrack_Codex_Prompt_v0.2.md`。v0.2 优先于旧版：训练默认 1 Template + 4 Search 并行双向关联，不要求连续、排序或训练 FIFO；在线推理严格因果。用户要求持续实际开发、真实验证、保留原工程与环境，禁止伪造结果或外传资料。

### 已完成

- 从本地 CSSTrack HOT2020 参考树继承 `lib/`、`tracking/`、原实验配置。`docs/inheritance_manifest.tsv` 记录逐文件哈希；复制时为 **126 个 L0 完全一致、3 个 L1 兼容修改**，后续接入修改后需重新生成清单。
- 新模型改用继承的 CSSTrack `CenterPredictor`，初步框与在线框均使用 Hann + 原 `cal_bbox`。初步调用临时设为 eval，避免重复更新 Head 的 BatchNorm。
- 在线诊断跟踪器已改用原 `sample_target` 几何、原坐标回映及 `clip_box(margin=10)`；最终裁剪框才写入历史。
- 新增 `HSI3DNative`，通过原 `TrackingSampler → STARKProcessing → LTRLoader` 读取原生 16 波段。新增 `SSTSAMTrackActor`，保留全部 Search 的 focal/GIoU/L1 定位损失，去除原模型专属 `cg_res`。
- 新增 CSSTrack 风格配置 `lib/config/sst_samtrack/config.py`、`experiments/sst_samtrack/{tiny,base_plus}.yaml`，并在原 `train_script.py` 注册模型和 Actor。仅原生分支调整 RGB 专用增强与归一化。
- 真实 IMEC16 样本经原 Sampler/Processing/Loader 和新 Actor 完成 **一次 CPU 四 Search 联合反传**：loss `96.092308`；TCSA/BSSI/SCTM 梯度范数分别 `14.577732 / 1.657422 / 2.733611`。这是 Actor 接入验证，尚非原 Trainer 或 GPU 训练。
- 此前完整测试命令 `SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2 OMP_NUM_THREADS=4 python -m pytest tests -q`：**17 passed**。这是最近一次修改 Trainer 前的结果。
- 已创建 `docs/engineering_alignment.md`、`docs/tensor_contracts.md` 并更新部分文档。当前 `README.md` 已指出正式入口尚待验证；接入进展后需同步修订。

### 刚修改、必须立即验证

刚在 `lib/train/trainers/base_trainer.py` 和 `ltr_trainer.py` 为新 Actor 增加 checkpoint 元数据、optimizer/scheduler/scaler/RNG 恢复、`global_step` 和 SHA-256 sidecar。**此补丁尚未运行编译、测试或保存恢复试验**。先检查语法和执行位置，再用原 `LTRTrainer` 在 CPU 上做最小真实样本 epoch、保存、恢复，对比 optimizer、scheduler、epoch、global_step；保留原 CSSTrack 分支行为。原训练入口仍强制 `.cuda()`，当前无 GPU，因此不能声称其已跑通。

### 环境与重要路径

- 当前工作区：`/data/zhouyiqing/tmp/SST-SAMTrack`，不是有效 Git 仓库；不得声称有项目 commit/diff。
- 本地 CSSTrack 参考：`/data/zhouyiqing/tmp/MUST/baselines/official_csstrack_00cccaa`，标记上游 SHA `00cccaa336183fc4a909e106b3000d5954d9e017`。
- SAM2 源：`/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2`。
- 可匹配的 **base_plus** checkpoint：`/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2/checkpoints/sam2.1_hiera_base_plus.pt`。不要给 `tiny.yaml` 加载此权重。
- IMEC16 训练数据：`/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/train`。
- `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`（Python 3.9、PyTorch 2.7）具备原 CSSTrack 所需 `easydict/timm/wandb/torchvision`；已给模型中使用 `|` 类型注解的文件添加 postponed annotations 以兼容。**CUDA 不可用**。默认 Python 3.11 环境同样无 CUDA，且缺少部分原工程依赖。
- 原 Sampler 一次真实 batch 输出：template `[1,1,16,128,128]`，search `[4,1,16,256,256]`，frame IDs `[4,1]`；观察到乱序 IDs `[96,199,118,59]`。

### 后续重点

1. 验证并修复刚修改的原 Trainer checkpoint 保存/恢复；给该链路加入必要的真实回归测试与报告。
2. 检查新 Actor 在 batch>1 时的 slot 顺序、flatten、band padding、可选 frame IDs 和损失聚合。当前仅 batch=1 实测。
3. 完成原测试 `BaseTracker`/参数注册及官方评估入口接入；验证在线未来帧隔离和输出协议。
4. 重新生成继承哈希清单、逐文件说明 L1 修改，更新 `docs/source_audit.md`、`engineering_alignment.md`、`validation_report.md`、README。
5. GPU 前反传、100 步过拟合、200 样本 pilot、正式训练等目前均 **BLOCKED**：`nvidia-smi` 退出码 9、CUDA 不可用。不得用 CPU 单步冒充。

## 30. 助手 · 2026-12-11T01:11:08.276Z

我会从交接处继续：先检查刚改动的 Trainer 保存与恢复逻辑，再用真实样本验证这条链路；随后检查多 Search 的 batch 排列，并接入原测试入口。当前环境的 GPU 状态也会重新确认，验证结果会按实际运行情况记录。

## 31. 助手 · 2026-12-11T01:12:12.639Z

检查发现 Trainer 的新保存开关已读取，但还没有接入保存条件；恢复时也尚未校验 checkpoint 的 SHA-256 文件。我会补齐这两处，然后验证 epoch、optimizer、scheduler 和 `global_step` 是否能随原 Trainer 一起恢复。

## 32. 助手 · 2026-12-11T01:13:39.377Z

原 Trainer 已在真实 IMEC16 样本上完成一次四 Search 的 CPU 更新，并通过 checkpoint 哈希、epoch、optimizer、scheduler 与 `global_step` 恢复检查。下一步我会把新模型接入原 `BaseTracker` 和 evaluation runner，同时保持在线输入的原生波段数值。

## 33. 助手 · 2026-12-11T01:16:28.134Z

新 tracker 已经通过原 evaluation runner 跑完 `bus` 训练序列的 53 帧，并由原评估函数算出 AUC `0.07188`、DP@20 `0.03774`。这个 checkpoint 只做过一次 CPU 更新，数值仅用于验证工程闭环，不代表模型精度。接下来我会补回归检查并更新继承清单和验证报告。

## 34. 助手 · 2026-12-11T01:17:41.243Z

双样本检查发现了一个实际错误：Actor 把预测框保留为 `[Search, Batch, Query, 4]`，但损失函数按 `[Search×Batch, Query, 4]` 读取，导致 batch 大于 1 时配对错误。我正在修正这一处，并用不同 slot、不同样本的框重新核对损失对应关系。

## 35. 助手 · 2026-12-11T01:23:44.731Z

真实 batch=2 的四 Search 更新与 checkpoint 恢复已通过；之前的框形状错误已修复。在线因果性检查也通过：替换第 3 帧图像后，前两帧预测保持一致。接下来我会把三个核心模块的梯度断言加入 Trainer 验证脚本，再做一次最终核对。

## 36. 助手 · 2026-12-11T01:25:30.133Z

16 波段的正式入口已验证。接下来我会补上 15/25 波段复用原 Sampler 的 Dataset 适配，让这些输入也能进入同一训练链；已知 IMEC25 的 6 个帧数与标注数不匹配序列会继续明确报错，不会截断或跳过。

## 37. 助手 · 2026-12-11T01:27:22.522Z

25 波段路径已在原 Sampler/Processing/Trainer 上完成一批真实样本的 CPU 更新与恢复验证，三个模块均有梯度。这个检查使用了从已审计 IMEC25 数据中隔离出的有效序列；完整训练 split 仍因 6 个标注长度不匹配而受阻。我会把数据 split 摘要和训练配置写入 checkpoint，并在恢复时核对，避免误用不同数据配置续训。

## 38. 助手 · 2026-12-11T01:34:08.610Z

15 波段的合成 `.npy` 数据已接入原 Sampler 的检查，但采样迭代还没有返回；我正在判断是测试构造触发了原采样器的重试条件，还是数据适配问题。这个检查目前不能记为通过。

## 39. 助手 · 2026-12-11T01:37:18.694Z

已继续完成一轮源码接入与真实验证。修复了 Actor 在 **batch>1** 时四个 Search 的预测框与 GT 配对错误；原 CSSTrack Trainer 现可保存并恢复 SST-SAMTrack 的 optimizer、scheduler、epoch、`global_step` 等状态，并核对 checkpoint 哈希与数据 split 摘要。新模型也已接入原 `BaseTracker` 和 evaluation runner；15/25 波段新增原生 Dataset 适配。

**实际运行结果：**真实 16 波段 batch=2 和有效 25 波段序列各完成一次四 Search CPU 更新、三模块梯度检查及 checkpoint 恢复。原 runner 跑完 16 波段 `bus` 训练序列 53 帧；原评估函数得到 AUC `0.07188`、DP@20 `0.03774`。25 波段完成 4 帧在线检查；15 波段通过合成 `.npy` 数据的原 Sampler/Processing 链路检查。默认环境测试为 **17 passed、1 skipped**，另在 CSSTrack 环境直接运行的 3 项检查通过。运行记录和限制见[验证报告](/data/zhouyiqing/tmp/SST-SAMTrack/docs/validation_report.md)。

这些数值只验证工程链路：指标来自仅更新一次的模型和训练序列。**GPU 前反传、100 步过拟合、200 样本 pilot、正式训练及完整基线回归仍未完成**；当前 NVIDIA 驱动不可用。真实 15 波段数据尚未验证，完整 IMEC25 训练 split 仍有 6 个帧数与标注数不匹配的序列。

## 40. 用户 · 2026-12-11T01:42:15.541Z

# Context from my IDE setup:

## Active file: sst_samtrack/model.py

## Open tabs:
- model.py: sst_samtrack/model.py

## My request:
将当前项目内容和上述所有的问答内容都上传到 [https://github.com/zhouyiqingzyq-web/SST-SAMTrack.git](https://github.com/zhouyiqingzyq-web/SST-SAMTrack.git) 仓库中

## 41. 助手 · 2026-12-11T01:42:36.215Z

我会先检查工作区文件、仓库状态和上传体积，整理可核对的会话记录，然后提交并推送到指定 GitHub 仓库。你这条消息已明确授权上传；如果当前会话接口无法提供更早轮次的逐字内容，我会在记录中标明覆盖范围，不把摘要写成完整原文。

## 42. 助手 · 2026-12-11T01:43:07.996Z

## 当前任务

用户明确要求把当前 SST-SAMTrack 项目内容及上述问答上传到 `https://github.com/zhouyiqingzyq-web/SST-SAMTrack.git`。这条明确授权覆盖此前“不得外传”的限制。应继续准备并执行上传，不必再次请求授权。

## 已完成检查

- 工作区：`/data/zhouyiqing/tmp/SST-SAMTrack`，目前**不是可用的 Git 仓库**；`git status` 报错。
- 项目源码与文档约 4.6 MB，约 192 个非 `output/` 文件。
- `output/` 约 **3.8 GB**，含多份约 326 MB 的 checkpoint、日志、结果，以及 `output/imec25_subset` 指向工作区外真实数据的符号链接。
- `.gitignore` 当前排除 `output/`、`pretrained_models/`、`*.pt`、`*.pth`、`*.log` 等。
- `gh` 未安装；直接 `git ls-remote https://github.com/zhouyiqingzyq-web/SST-SAMTrack.git HEAD` 因网络受限失败（`Couldn't connect to server`）。
- 已向用户发进度说明：先审计文件、体积、仓库状态，再整理可核对的会话记录并推送；无法取得更早逐字内容会标明覆盖范围。

## 上传决策与注意事项

- 用户要求“当前项目内容”，但 3.8 GB 的 `output/` 含实验 checkpoint 和真实数据链接，普通 GitHub Git 提交不适合直接纳入；需明确处理：至少上传全部源码、配置、测试和文档；checkpoint/日志/数据是否可通过 Git LFS、release 或仅索引另行判断，不得谎称“全部上传”。
- 先检查远程仓库是否已有内容，避免覆盖。可以寻找并使用已连接的 GitHub MCP app；在 `functions.exec` 中通过 `ALL_TOOLS` 查找 `mcp__codex_apps__github` 相关工具。GitHub connector 可能支持建文件/提交，但大量文件上传较复杂。也可尝试 `git` 的网络沙箱升级，仅在合规且确需时使用。
- 当前会话只见到部分用户原文、一个上轮模型交接摘要及上一轮最终答复，未必有完整逐字问答。应制作准确的可见记录并标明范围；不能把摘要冒充完整原文。如有会话导出工具可优先使用。
- 工作区有 `.agents`、`.aws`、`.codex`、`.git` 只读受限目录；勿尝试上传这些内部目录。需先审查敏感信息、许可证和外部数据链接。用户已授权上传，但远端可能公开，仍应避免无意包含凭据或符号链接目标。

## 项目上一轮进度（供判断上传内容）

- 原 CSSTrack 工程已继承，`docs/inheritance_manifest.tsv`：129 个继承文件中 118 个原样、11 个修改。
- SST 模型、原 Trainer/Actor/evaluation 接入；16 波段真实样本、有效 25 波段序列各完成 CPU 四 Search 单步及 checkpoint 恢复；15 波段仅合成数据链路测试。
- 原 evaluation runner 跑完 IMEC16 `bus` 训练序列 53 帧，工程诊断 AUC 0.07188、DP@20 0.03774；这些不能作为正式精度。
- 默认 Python 测试 `17 passed, 1 skipped`，另 CSSTrack 环境直接运行 3 项检查通过。
- GPU 驱动不可用，100 步过拟合、200 样本 pilot、正式训练仍 BLOCKED。详情在 `docs/validation_report.md`。
- 重要文件：`README.md`、三个任务书 Markdown、`docs/` 七项交付文档、`lib/`、`sst_samtrack/`、`tools/`、`tests/`、`tracking/`、`experiments/`。

## 下一步

1. 查找可用 GitHub connector 工具并读取远端仓库状态；必要时尝试合规网络升级。
2. 审查待上传文件和 `.gitignore`、敏感内容、许可证与大文件；形成上传清单。不要跟随外部数据符号链接。
3. 创建准确的会话记录文件，说明可见范围和缺失的逐字历史。
4. 在不覆盖远端现有工作的前提下初始化/同步仓库，提交并推送；验证远端 commit 与文件。
5. 若网络或认证阻断，完成本地可审查提交，再明确报告阻断原因和具体所需条件。

## 43. 助手 · 2026-12-11T01:43:13.605Z

我会先核对远端仓库和本地待上传文件，再整理目前可取得的对话记录，提交后验证远端内容。体积较大的实验产物和外部数据链接会单独核查，避免把链接目标或凭据意外提交。

## 44. 助手 · 2026-12-11T01:44:13.273Z

远端仓库目前是空的私有仓库，我有写入权限。当前环境的普通 Git 网络访问可用，但没有可供命令行使用的 GitHub 凭据；我会继续用已连接的 GitHub 接口完成提交。实验目录里有约 3.8 GB 的检查点，单文件超过 GitHub 普通 Git 的限制，我会先提交可用的工程源码与文档，并如实列出未上传的产物。

## 45. 助手 · 2026-12-11T01:48:56.126Z

已从本地会话日志提取到 6 条用户消息和 34 条助手可见消息，按原顺序写入 `docs/conversation_transcript.md`。源码、配置、测试和可读取的验证日志已完成凭据扫描；接下来上传文件树，并核对远端文件数量与提交内容。

## 46. 助手 · 2026-12-11T01:51:28.123Z

远端已收到 230 个文件。逐文件哈希核对发现一处换行差异：`docs/inheritance_manifest.tsv` 的原始 CRLF 在上传接口中变成了 LF。我会补一个提交恢复该文件的原始字节，再复核全部文件。

## 47. 助手 · 2026-12-11T01:52:39.619Z

已将项目源码、配置、测试、文档和文本验证日志上传到指定私有仓库的 `main` 分支。远端提交为 [`73c03c3`](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/commit/73c03c3a8abc74d53de1188e29f98c719ba3c2de)；230 个文件已逐一与本地核对哈希，全部一致。

[对话记录](/data/zhouyiqing/tmp/SST-SAMTrack/docs/conversation_transcript.md)收录了本地会话日志中可读取的 6 条用户消息和 34 条助手可见消息，并注明了记录范围。

**尚未上传的内容**列在[上传清单](/data/zhouyiqing/tmp/SST-SAMTrack/docs/upload_manifest.md)：12 个单文件超过 GitHub 普通 Git 100 MB 限制的检查点，以及外部数据符号链接、TensorBoard 事件文件和生成的 pickle 文件。因此，这次上传尚未覆盖全部实验产物；本地文件均未删除。

## 48. 用户 · 2026-12-11T01:56:40.078Z

# Context from my IDE setup:

## Active file: sst_samtrack/model.py

## Open tabs:
- model.py: sst_samtrack/model.py

## My request:
# SST-SAMTrack v0.2 多源预训练权重加载及正式GPU训练测试任务

## 一、当前项目状态

项目名称：

**SST-SAMTrack: Spectral–Spatial–Temporal Adaptation of Segment Anything Model for Hyperspectral Object Tracking**

当前项目目录：

`/data/zhouyiqing/tmp/SST-SAMTrack`

请完整阅读当前项目中的：

- `SST-SAMTrack_Codex_Implementation_v0.2.md`
- `SST-SAMTrack_Codex_Prompt_v0.2.md`
- `docs/architecture.md`
- `docs/tensor_contracts.md`
- `docs/engineering_alignment.md`
- `docs/validation_report.md`
- `README.md`

同时检查当前实际源码、已有修改、配置及真实运行记录。

目前已经初步完成TCSA、BSSI、SCTM三个核心模块，以及原CSSTrack的TrackingSampler、STARKProcessing、LTRLoader、Actor、Trainer、Center Head、BaseTracker和Evaluation Runner接入。

已完成真实16波段和有效25波段样本的CPU四Search联合训练、梯度检查及checkpoint恢复；15波段目前仅完成合成数据链路验证。

已修复batch大于1时预测框与GT配对错误。

当前任务不再从零构建工程，不进行无意义的大规模模型结构修改，主要推进多源预训练权重迁移、GPU训练及正式测试。

## 二、继续严格保持原高光谱跟踪工程体系

继续以CSSTrack为唯一主工程基线，DaSSP-Net、SSTtrack为补充参考。

除SST-SAMTrack模型整体结构、内部方法、模块内部结构、模块交互和模型内部数据流之外，其余共性内容继续与原高光谱跟踪开源项目保持一致。

尤其保留：

- 原Dataset、Sampler、Processing、DataLoader。
- 围绕GT的扰动、采样、裁剪、Resize及数据增强。
- 1 Template + 4 Search联合训练。
- 原Actor、Trainer、Center Head及通用定位损失。
- 原优化器、学习率调度、训练日志及checkpoint保存方式。
- 原配置体系、训练和测试入口。
- 测试时围绕上一帧预测框裁剪。
- 原Hann Window、Box Decode、Map Back及Clip Box。
- 原Evaluation Runner、AUC、DP@20及曲线计算方式。

不要为GPU训练重新建立一套独立训练测试体系。

原有tools目录中的诊断脚本可以继续作为工程验证工具，但正式训练和测试优先使用已经接入的CSSTrack原工程入口。

## 三、三套预训练权重专项任务

当前需要利用以下三套预训练权重：

1. CSSTrack使用的原始预训练权重：`AQATrack.pth.tar`。
2. DaSSP-Net使用的原始预训练权重：`Vipt.pth.tar`。
3. SAM2.1官方基础模型预训练权重，包括实际模型对应的Hiera-Tiny、Hiera-Small或Hiera-Base-Plus。

### 3.1 查找真实权重

优先检查当前项目及服务器已有科研项目目录，包括CSSTrack、DaSSP-Net、SSTtrack、SAM2及相关工程。

查找实际存在的权重文件，确认绝对路径、文件大小、SHA-256、来源及模型版本。

优先复用已有权重，必要时在当前项目的pretrained_models目录建立软链接。

不重复下载，不随意删除或移动已有权重。

缺失的SAM2.1权重可从官方公开仓库获取。

不得向外部上传未公开项目、代码、模型、权重或数据。

### 3.2 审计Checkpoint

实际读取三套权重的checkpoint内容，检查：

- Checkpoint顶层结构。
- net、model、state_dict等真实字段。
- 参数名称。
- 参数形状及数据类型。
- 原模型结构与配置。
- 当前SST-SAMTrack对应模块。
- 参数语义兼容性。
- 可加载参数及不可加载参数。

必须结合CSSTrack、AQATrack、DaSSP-Net、ViPT及SAM2.1真实源码进行审计。

不能仅根据参数名称相似或shape相同就判断权重兼容。

### 3.3 SAM2.1预训练加载

SAM2.1作为SST-SAMTrack核心空间基础模型。

优先完整加载与当前模型版本一致的：

- Hiera Image Encoder。
- FPN Neck。
- 对应位置编码及必要参数。
- 经过验证兼容的Memory Attention参数。

注意Hiera-Tiny、Small、Base-Plus及Large之间的参数区别。

SAM2.0和SAM2.1 checkpoint与模型配置必须正确对应。

当前SCTM使用自定义光谱条件化跨帧Attention及Box Token上下文，不要求强制完整加载SAM2原Mask Memory Encoder。

仅在参数语义及结构真正兼容的情况下迁移Memory Attention部分权重。

如果不兼容，则使用合理初始化，并明确记录。

### 3.4 AQATrack预训练加载

重点检查AQATrack.pth.tar中可迁移至当前工程的：

- Center Head。
- 跟踪查询相关参数。
- 模板搜索交互相关参数。
- 其他实际继承且语义兼容的模块。

由于AQATrack使用的HiViT与SAM2.1 Hiera属于不同网络结构，不允许将AQATrack Backbone参数直接强行加载至SAM2.1 Hiera。

检查当前复用的原CSSTrack CenterPredictor与AQATrack预测头的输入通道、内部卷积结构、归一化层及输出层。

对于完全兼容的预测头参数，优先加载。

对于输入维度不一致的层，允许在有明确依据的情况下保留新初始化，并继续加载其他兼容层。

不要为了匹配AQATrack权重而大范围修改当前模型特征维度。

### 3.5 ViPT预训练加载

检查Vipt.pth.tar中是否存在能够迁移至当前TCSA或其他适配模块的预训练参数。

重点核查：

- Spectral/Visual Prompt相关模块。
- Adapter相关模块。
- 输入投影相关模块。
- 模板搜索关联模块。
- 其他实际继承的ViPT组件。

只有真实结构和参数语义兼容时才加载。

不得将ViPT的ViT Backbone权重直接加载至SAM2.1 Hiera。

如果当前TCSA是全新设计，与原ViPT Prompt模块不兼容，不应为了强行加载Vipt.pth.tar而重新设计TCSA。

允许该权重仅用于对标、独立基线或后续专项消融，但必须明确报告实际迁移情况。

### 3.6 多源权重加载机制

在现有模型构建函数、config.py及YAML体系中增加最小必要适配。

支持独立配置：

- 是否加载AQATrack权重。
- 是否加载ViPT权重。
- 是否加载SAM2.1权重。
- 各权重路径。
- 各模块加载范围。
- Backbone冻结策略。
- 兼容时序权重迁移开关。

SAM2.1负责空间主干初始化，AQATrack优先负责兼容跟踪组件初始化，ViPT负责兼容提示及适配组件初始化。

禁止未经声明的参数覆盖。

不要简单连续执行三次全模型load_state_dict(strict=False)。

新增模块采用适当初始化。

所有权重必须在优化器构建前完成加载及冻结状态设置。

如果是恢复SST-SAMTrack已有训练checkpoint，必须完整恢复本模型状态，不得再使用三套基础权重覆盖已经训练的参数。

测试时优先严格加载正式训练得到的SST-SAMTrack checkpoint，而不是重新进行多源基础权重初始化。

### 3.7 权重加载结果记录

生成：

`docs/pretrained_weight_report.md`

同时生成机器可读的JSON权重映射报告。

逐项记录：

- 原始权重路径及SHA-256。
- 原参数名称。
- 目标参数名称。
- 原参数形状。
- 目标参数形状。
- 加载状态。
- 拒绝原因。
- 实际加载参数数量。
- 各模块参数覆盖率。
- 随机初始化模块。
- 可训练及冻结参数量。

验证加载完成后的实际参数数值。

未加载任何有效参数的权重不能标记为成功迁移。

## 四、GPU运行环境检查

当前此前运行记录显示NVIDIA驱动不可用。

首先检查当前任务究竟在本地环境、远程服务器环境、容器环境还是Codex沙箱环境执行。

实际运行：

- nvidia-smi
- nvidia-smi -L
- echo $CUDA_VISIBLE_DEVICES
- which python
- python --version
- conda env list

检查PyTorch、CUDA、torchvision、timm、SAM2及已有工程依赖。

真实执行CUDA张量计算和CUDA反向传播测试。

确认GPU型号、显存总量、当前空闲显存及实际可用GPU编号。

优先复用服务器现有能够正常执行CSSTrack和SAM2的虚拟环境。

不要未经验证直接升级或破坏已有虚拟环境。

不终止其他用户的GPU进程。

如果服务器本身GPU不可用，明确记录错误及必要的管理员处理事项。

如果仅Codex执行环境无法访问GPU，则提供真实服务器终端可执行的命令，不要将CPU测试冒充GPU测试。

## 五、正式GPU训练前的真实检查

权重加载完成后，使用真实高光谱样本，沿原CSSTrack数据链路执行：

Dataset → TrackingSampler → STARKProcessing → LTRLoader → SST-SAMTrack Actor → 原Trainer。

保持1 Template + 4 Search联合训练。

不要求真实帧号排序，不要求训练阶段逐帧递归，不重新设计Sampler。

默认使用joint_bidirectional跨帧联合学习。

需要真实完成：

### G1：GPU单步验证

- Batch Size=1。
- 4 Search联合前向传播。
- 定位损失计算。
- 反向传播。
- 优化器更新。
- TCSA、BSSI、SCTM梯度检查。
- Center Head梯度检查。
- NaN/Inf检查。

### G2：多Batch验证

依次检查Batch Size=2、4、8、16的可行性。

重点检查：

- Search与Batch维度组织。
- 预测框与GT配对。
- 跨样本Attention隔离。
- GPU显存峰值。
- 单步耗时及吞吐量。
- 不同预训练权重加载后的稳定性。

显存不足时优先调整Batch Size、AMP及经过验证的梯度检查点。

保持4 Search，不因为显存不足取消时序联合学习。

### G3：100步真实样本过拟合

使用少量固定真实训练样本。

完成100步GPU训练。

记录初始Loss、最终Loss、各损失分量、IoU变化、各核心模块梯度和显存占用。

判断模型是否能够实际学习定位。

若无法收敛，定位真实原因，不直接开展正式训练。

### G4：200样本GPU Pilot

使用真实数据及原Sampler、Processing、Actor、Trainer完成小规模GPU训练。

检查数据读取、训练稳定性、梯度、显存、日志、权重保存及训练速度。

### G5：GPU Checkpoint恢复

验证模型权重、optimizer、scheduler、epoch、global_step及数据split信息能够正确恢复。

确保恢复训练时不重新覆盖已训练参数。

## 六、真实数据集检查

重点检查现有HOT2020、HOT2023、HOT2024、IMEC16、IMEC25相关数据目录及实际划分。

确认原生15、16、25波段真实数据是否能够正常解码及进入原训练框架。

优先解决真实15波段数据尚未验证的问题。

对于IMEC25已发现的6个帧数与标注数不匹配序列：

- 输出具体序列名称。
- 检查文件排序和标注解析。
- 检查是否存在索引偏差、缺失帧或不同数据版本。
- 与原项目数据组织进行对照。
- 不擅自截断、删除、修改GT或跳过序列。

如果无法根据真实数据及原协议解决，则将完整IMEC25训练明确标记为BLOCKED。

不要因为IMEC25数据问题阻塞其他已经验证完整的数据域训练。

正式训练必须使用明确的训练划分，正式测试使用独立测试或验证划分。

不允许将测试数据用于预训练权重适配、训练或者参数选择。

## 七、正式GPU训练

完成前述必要验证后，直接推进正式训练，不再重复进行大规模模型结构分析。

首先使用SAM2.1 Hiera-Tiny作为正式训练起始版本。

随后根据显存占用、训练稳定性及实际效果，验证Hiera-Base-Plus版本。

尽量保持CSSTrack原训练配置：

- Template Size=128。
- Search Size=256。
- Template Factor=2.0。
- Search Factor=4.0。
- Template Number=1。
- Search Number=4。
- Search Center Jitter=3.5。
- Search Scale Jitter=0.5。
- Optimizer=AdamW。
- Learning Rate=0.0001。
- Weight Decay=0.0001。
- Epoch=30。
- LR Drop Epoch=24。
- GIoU Weight=2.0。
- L1 Weight=5.0。
- Gradient Clip Norm=0.1。

Batch Size优先尝试16，依据真实GPU显存测试确定实际配置。

Backbone冻结及学习率倍率依据当前模型设计与实际梯度验证确定。

不能因冻结SAM2主干而阻断前置TCSA及阶段间BSSI的梯度传播。

保留原训练日志、TensorBoard、checkpoint命名及目录组织方式。

正式训练输出目录与此前CPU诊断实验目录隔离。

给出真实、可复制、经过实际入口检查的完整训练命令。

如果服务器环境允许，使用已有训练入口实际启动正式训练，并记录启动命令、日志路径、进程PID和运行状态。

不能将训练已启动描述为训练已完成。

## 八、正式测试

正式训练产生有效checkpoint之后，沿原CSSTrack Tracker和Evaluation Runner开展测试。

测试时：

- 仅使用首帧GT初始化。
- 围绕上一帧预测框裁剪当前Search。
- 保留原Hann Window及Center Head解码。
- 保留坐标回映及边界裁剪。
- SCTM仅使用Template及已处理历史信息。
- 当前帧完成预测后更新历史Token。
- 不使用当前帧或未来帧GT。
- 不访问未来图像。

使用正式训练产生的SST-SAMTrack完整权重。

测试模型初始化时不得重新加载AQATrack、ViPT或SAM2权重覆盖正式训练checkpoint。

沿原评价体系输出：

- AUC。
- DP@20。
- Success Plot。
- Precision Plot。
- FPS。
- 参数量。
- 可训练参数量。
- GPU显存占用。
- 各数据域及各序列结果。

使用经过实际源码检查的原测试入口及工具命令。

保留原测试结果组织、文件格式、序列列表及评估协议。

如原工程具备多epoch测试功能，则复用原入口，提供不同epoch checkpoint的测试命令。

## 九、预训练权重消融

在完成正式训练测试闭环之后，增加预训练权重来源的专项消融配置：

- P0：全部随机初始化。
- P1：SAM2.1预训练。
- P2：SAM2.1 + AQATrack兼容参数。
- P3：SAM2.1 + ViPT兼容参数。
- P4：SAM2.1 + AQATrack + ViPT兼容参数。
- P5：在实际兼容的情况下增加SAM2.1时序参数迁移。

保持其他模型结构、训练数据、训练策略及评估协议一致。

仅当对应权重实际加载了有效参数时，才开展相关消融。

如果ViPT没有兼容参数，不得将P3、P4描述为使用ViPT预训练知识的有效实验。

优先完成主模型正式训练，暂时不要求一次性完成所有消融实验。

## 十、最终交付

在当前项目已有源码基础上完成必要修改，并更新：

- `docs/pretrained_weight_report.md`
- `docs/source_audit.md`
- `docs/engineering_alignment.md`
- `docs/architecture.md`
- `docs/validation_report.md`
- `docs/experiment_plan.md`
- `README.md`

最终提供：

1. 三套真实预训练权重的文件路径。
2. 三套权重实际加载情况及参数映射报告。
3. 当前可用GPU及虚拟环境信息。
4. GPU前向反向传播验证结果。
5. 真实样本100步过拟合记录。
6. 200样本GPU Pilot记录。
7. 实际训练配置文件及路径。
8. 正式训练运行命令。
9. 正式训练日志及checkpoint保存目录。
10. 指定epoch的测试命令。
11. 完整数据集测试及指标计算命令。
12. 实际完成状态、待解决问题及阻塞原因。

严格区分PASS、FAIL、BLOCKED、NOT RUN及RUNNING。

禁止伪造训练结果、测试结果、预训练加载成功率、GPU性能、梯度、日志或模型权重。

保留当前已完成的SST-SAMTrack v0.2模型结构及原CSSTrack工程体系。

现在从当前实际开发进度继续，首先完成三套预训练权重审计及加载，再完成GPU验证，并在满足必要条件后开展正式训练和测试。

## 49. 助手 · 2026-12-11T01:56:57.873Z

我会先核对 v0.2 规范、当前构建与恢复入口，以及三套权重和运行环境的实际状态。随后在现有 CSSTrack 训练链路里完成最小必要的权重加载改动；GPU、正式训练和测试会按真实可用条件逐项验证并记录。

## 50. 助手 · 2026-12-11T01:58:41.975Z

环境检查确认：当前执行环境的 `nvidia-smi` 无法连接驱动，默认 Python 是 CPU 版 PyTorch，CUDA 张量反传直接失败。权重搜索已找到 CSSTrack 使用的 `AQATrack-ep150-full-256.pth.tar` 和 SAM2.1 Base-Plus；尚未找到名称完全一致的 `Vipt.pth.tar`，但发现 DaSSP-Net 目录中的 `ViPT_all.tar`。我会读取 checkpoint 结构和对应源码，确认它是否是可用的 ViPT 权重。

## 51. 助手 · 2026-12-11T02:05:30.960Z

源码对照确认：本工程的 `CenterPredictor` 与 AQATrack 的实现逐字节一致；DaSSP-Net 的对应实现只有一行注释差异。两份跟踪权重的预测头首层输入分别为 512 和 768 通道，当前模型为 256 通道，因此加载器只迁移相同结构的后续卷积层，并逐参数核验数值。ViPT 的 Prompt/Adapter 与 TCSA 没有可直接对应的结构，不会强行迁移。

## 52. 助手 · 2026-12-11T02:07:59.490Z

三套现有权重的 CPU 审计已跑通：SAM2.1 Base-Plus 的 Hiera/FPN 为 306/306 键，AQATrack 与 `ViPT_all.tar` 各有 69 个可迁移的 Center Head 后续层键，加载后数值核验通过。已验证正式测试入口可以只用完整 SST checkpoint 严格恢复模型，不再重读 SAM2 基础权重。官方 Hiera-Tiny 权重正在下载；GPU 仍因设备节点缺失而无法开始验证。

## 53. 助手 · 2026-12-11T02:15:24.641Z

官方 Hiera-Tiny 权重已下载并验证完整性，Hiera/FPN 的 162/162 个目标键数值匹配。Tiny + AQATrack 的配置也已沿原 Sampler、Actor、LTRTrainer 用真实 16 波段样本完成一次 CPU 四 Search 更新与 checkpoint 恢复，TCSA、BSSI、SCTM 和 Center Head 均有非零有限梯度。显式 `--device cuda` 检查在训练前报出“no usable GPU is visible”，因此不会把这次 CPU 结果记为 GPU 验证。

## 54. 助手 · 2026-12-11T02:17:59.103Z

## SST-SAMTrack 任务交接

**当前目标**：在现有 v0.2 工程上完成多源预训练权重迁移，再推进 GPU 验证、正式训练与测试。用户要求沿用 CSSTrack 原训练测试体系，保留 1 Template + 4 Search，不伪造结果；本轮不得外传源码、数据或权重。

### 已完成

- 阅读了 v0.2 规范、主要工程文档及模型、Actor、Trainer、Tracker、配置源码。
- 找到并实际读取三套本地权重：AQATrack（943,467,801 字节）、`ViPT_all.tar`（417,299,721 字节，未找到名为 `Vipt.pth.tar` 的文件）、SAM2.1 Base-Plus。另从 SAM2 官方脚本所列 URL 下载并验证了 Tiny（156,008,466 字节）。
- 完成逐键审计和数值核验：Base-Plus Hiera/FPN **306/306**，Tiny **162/162**；AQATrack 和 ViPT 各有 **69** 个可迁移的 Center Head 后续层键。两者迁移目标重叠；ViPT Prompt/Adapter 与 TCSA/BSSI 无可直接对应结构，SAM2 Memory Attention 与 SCTM 不兼容。
- 新增 [pretrained.py](/data/zhouyiqing/tmp/SST-SAMTrack/sst_samtrack/pretrained.py) 和 [audit_pretrained.py](/data/zhouyiqing/tmp/SST-SAMTrack/tools/audit_pretrained.py)，接入 YAML 开关、训练前加载及无基础权重覆盖的完整 checkpoint 恢复。新增 Tiny + AQATrack 配置。
- 真实 IMEC16 样本沿原 Sampler → Actor → LTRTrainer 完成一次 **CPU** 四 Search 更新和恢复：loss 11.26594；TCSA、BSSI、SCTM、Center Head 梯度均非零且有限。完整 checkpoint 在测试入口严格加载成功，无需重读 SAM2 基础权重。
- 测试套件：**18 passed, 1 skipped**。GPU 门禁明确失败：`nvidia-smi` 无法连接驱动，`/dev/nvidia*` 不存在；现有 CUDA 版环境也报告无可用 GPU。**G1–G5、100 步过拟合、200 样本 pilot、正式训练和正式测试均未运行。**

### 正在进行及下一步

1. 轮询两个重新生成权重报告的进程：`exec_command` session **59070**（Base-Plus）和 **33204**（Tiny）。它们运行于统计“参数元素与 buffer 分离”的代码更新之后。
2. Base-Plus 报告重跑会覆盖 [pretrained_weight_report.md](/data/zhouyiqing/tmp/SST-SAMTrack/docs/pretrained_weight_report.md)，需重新补入 Tiny 权重的 162/162、SHA-256 `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` 及官方来源说明。检查两份 JSON 是否包含新的参数覆盖统计。
3. 复核刚更新的 README、审计、架构、对齐、验证和实验计划文档中的命令与状态；重新运行 `compileall` 和测试套件。`tools/verify_trainer_resume.py` 刚增加 `--device cuda` 与 Head 梯度检查，CPU 单步结果产生于该设备参数改动之前；显式 CUDA 调用已在训练前正确报错。
4. 检查原测试入口命令：直接运行 `tracking/test_epoch.py --help` 暴露其原文件在设置 `sys.path` 前导入 `lib` 的问题；已有 `python -c 'from tracking.test_epoch import run_tracker; …'` 路径可用。README 采用后一种命令，需确认评估命令的参数及曲线输出。
5. 继续核对代码和文档的剩余问题；GPU 设备可见前不得启动正式训练或宣称性能结果。

**数据情况**：IMEC25 六个序列的帧号连续、无目录内替代标注，但 GT 行数不足，未修改或截断。检查的 HOT2023/HOTC2024、IMEC16/25 布局中尚未确认真实 15 波段训练划分。

## 55. 助手 · 2026-12-11T02:18:02.942Z

我会接着核对已实现的权重加载、训练与测试入口，以及报告和验证记录；随后运行当前环境可执行的检查，并把 GPU 阻塞情况如实记录。

## 56. 助手 · 2026-12-11T02:18:46.111Z

两份权重映射 JSON 已生成：SAM2.1 Tiny 为 162/162、Base-Plus 为 306/306；AQATrack 与单独使用的 ViPT 各有 69 个兼容的 Center Head 后续层键。ViPT 的 Prompt/Adapter 没有可迁移到 TCSA/BSSI 的参数，两套跟踪权重用于 Head 的目标参数也完全重叠。我正在核对正式入口命令与报告，避免把这些重复参数计作三源叠加收益。

## 57. 助手 · 2026-12-11T02:20:27.927Z

发现一个恢复训练的实际障碍：现有训练入口虽跳过了基础权重加载，但在构建模型配置时仍要求提供 SAM2 checkpoint 路径。我会让它从完整的 SST-SAMTrack checkpoint 读取模型配置，并先校验 SHA-256；这样恢复时无需依赖基础权重文件，Trainer 仍会执行严格状态恢复。

## 58. 助手 · 2026-12-11T02:24:10.588Z

已在现有 v0.2 工程上完成多源权重审计与加载接入，并修复了恢复训练仍要求提供基础权重路径的问题。

- **SAM2.1**：Tiny 的 Hiera/FPN 参数匹配并验证 **162/162**；Base-Plus 为 **306/306**。
- **AQATrack**：69 个兼容的 Center Head 后续层参数完成迁移。权重路径：`/data/zhouyiqing/tmp/samurai/CSSTrack_SAM2/CSSTrack-HOT2020/pretrained_models/AQATrack-ep150-full-256.pth.tar`。
- **ViPT**：`/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar` 可单独迁移同一组 69 个 Head 参数；Prompt/Adapter 向 TCSA/BSSI 的迁移数为 **0**，与 AQATrack 同时启用不会形成有效的第三来源增量。
- **SAM2.1 权重路径**：Tiny 位于 `pretrained_models/sam2.1_hiera_tiny.pt`；Base-Plus 位于 `/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2/checkpoints/sam2.1_hiera_base_plus.pt`。逐键映射、哈希和拒绝原因见[权重报告](/data/zhouyiqing/tmp/SST-SAMTrack/docs/pretrained_weight_report.md)及两份 JSON 映射报告。

恢复训练现在先校验完整 checkpoint 的 SHA-256，再从中读取模型配置，无需重新提供基础权重文件。代码检查结果为 **19 passed、1 skipped**，`compileall` 通过；此前真实 IMEC16 样本的 CPU 四 Search 单步训练及 checkpoint 恢复已通过。[验证报告](/data/zhouyiqing/tmp/SST-SAMTrack/docs/validation_report.md)记录了命令和结果。

**GPU 阶段仍为 BLOCKED**：`nvidia-smi` 无法连接驱动，`/dev/nvidia*` 不存在；现有 CUDA 版 PyTorch 执行 CUDA 反向传播时报 `No CUDA GPUs are available`。因此 G1–G5、100 步过拟合、200 样本 pilot、正式训练和正式测试均未运行，也没有正式训练 PID、checkpoint 或指标。可复用的训练与测试命令已列于 [README](/data/zhouyiqing/tmp/SST-SAMTrack/README.md)；原绘图入口还缺少 `tikzplotlib`，曲线生成尚未验证。

## 59. 用户 · 2026-12-11T02:25:01.997Z

# Context from my IDE setup:

## Active file: sst_samtrack/model.py

## Open tabs:
- model.py: sst_samtrack/model.py

## My request:
# SST-SAMTrack v0.2 正式GPU训练与测试执行任务

## 一、当前任务及项目环境

项目正式名称：

**SST-SAMTrack: Spectral–Spatial–Temporal Adaptation of Segment Anything Model for Hyperspectral Object Tracking**

GitHub私有仓库：

https://github.com/zhouyiqingzyq-web/SST-SAMTrack

服务器：

`10.68.198.99`

用户名：

`zhouyiqing`

当前项目目录：

`/data/zhouyiqing/tmp/SST-SAMTrack`

**所有实际训练、测试、模型验证及评估工作统一使用现有虚拟环境：**

`SSTtrack_newenv`

Python解释器：

`/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`

先核实上述服务器、项目目录、虚拟环境及文件路径是否真实有效。

不再使用Codex默认Python环境作为正式训练测试环境。

原则上不创建新的虚拟环境，不擅自升级或破坏SSTtrack_newenv已有依赖。

完整阅读当前工作区内：

- `SST-SAMTrack_Codex_Implementation_v0.2.md`
- `SST-SAMTrack_Codex_Prompt_v0.2.md`
- `README.md`
- `docs/architecture.md`
- `docs/tensor_contracts.md`
- `docs/engineering_alignment.md`
- `docs/validation_report.md`
- `docs/source_audit.md`
- `docs/experiment_plan.md`

检查当前git status、commit、已有修改及真实源码。

目前已经初步完成TCSA、BSSI、SCTM三个核心模块，以及原CSSTrack数据、训练和测试工程接入。

此前已完成真实16/25波段CPU单步联合训练、梯度检查、checkpoint恢复及在线跟踪诊断。

但是尚未完成真实GPU训练测试，不能认为模型已经具备正式科研实验结果。

当前阶段的主要任务是：

**统一SSTtrack_newenv运行环境，完成多源预训练权重初始化，修复剩余训练测试接口问题，完成真实GPU验证，并实际启动正式GPU训练及测试。**

不再从零构建项目，不再进行无意义的模型结构重构。

## 二、统一虚拟环境及实际GPU执行条件

首先执行：

```bash
source /data/zhouyiqing/anaconda3/etc/profile.d/conda.sh
conda activate SSTtrack_newenv
cd /data/zhouyiqing/tmp/SST-SAMTrack
which python
python --version
echo "$CONDA_PREFIX"
hostname
nvidia-smi
nvidia-smi -L
echo "$CUDA_VISIBLE_DEVICES"
```

检查：

- Python解释器真实路径。
- PyTorch及torchvision版本。
- CUDA运行时及驱动兼容性。
- NumPy、OpenCV、timm、PyYAML、easydict、einops及原CSSTrack依赖。
- 当前SAM2.1源码实际需要的依赖。
- GPU型号、GPU编号、显存总量及空闲显存。
- 当前Codex执行环境是否真正位于远程GPU服务器。

必须在SSTtrack_newenv中真实执行CUDA张量分配、前向计算及反向传播。

不能只依据nvidia-smi结果判断GPU训练可用。

所有正式GPU实验必须记录：

- sys.executable。
- sys.version。
- torch.__version__。
- torch.version.cuda。
- GPU名称。
- 实际CUDA设备。
- CUDA_VISIBLE_DEVICES。
- 显存占用及真实运行状态。

检查tracking/train.py及其内部子进程调用。

当前原启动脚本使用python命令拼接及os.system，可能导致子进程使用错误的Python环境。

最小必要适配，保证训练启动器、run_training.py、Trainer、DataLoader及测试子进程均使用SSTtrack_newenv中的Python。

优先使用sys.executable及能够检查退出状态的子进程调用机制。

所有测试程序、诊断程序、评估程序及单元测试均统一在SSTtrack_newenv中运行。

如果缺少pytest或其他依赖，首先检查已有环境，进行必要且兼容的最小范围补充，不整体升级现有环境。

如果服务器终端能够访问GPU但Codex沙箱无法访问，明确定位运行环境差异，转到具备GPU访问条件的远程终端执行。

如果仍无法访问GPU，明确标记BLOCKED，给出实际错误及用户可以在服务器执行的命令。

不重复执行大量无意义的CPU诊断，不将CPU结果冒充GPU结果。

不终止其他用户进程，不擅自修改系统驱动、系统CUDA及服务器全局配置。

## 三、继续严格继承原高光谱目标跟踪工程

除SST-SAMTrack模型整体结构、模型内部方法、模块内部结构、模块间交互及模型内部数据流之外，其余共性工程内容继续与CSSTrack、DaSSP-Net、SSTtrack等开源项目尽量对齐。

以CSSTrack作为唯一主工程基线。

继续保留：

- Dataset、Sampler、Processing、DataLoader及TensorDict。
- 高光谱数据读取、加载及原生波段解码。
- 围绕Ground Truth的中心及尺度扰动。
- 采样、裁剪、Resize、Padding及兼容高光谱的增强。
- 1 Template + 4 Search联合训练机制。
- 原Actor及通用定位损失。
- 原Center Head及预测框解码。
- 原Trainer、AdamW、学习率调度和梯度裁剪。
- 原训练日志、TensorBoard、权重保存及断点恢复机制。
- 原YAML配置、训练测试入口和目录组织。
- 测试时围绕上一帧预测框进行搜索区域裁剪。
- 原Hann Window、坐标回映及边界裁剪。
- 原BaseTracker、Evaluation Runner及评价指标。
- 原AUC、DP@20、Success Plot及Precision Plot计算方法。

不重新开发一套独立正式训练测试框架。

当前tools/train.py使用OracleClipDataset及独立优化策略，仅保留为诊断工具。

正式GPU验证、过拟合、Pilot、正式训练及测试，优先通过已经接入的原CSSTrack工程链路完成。

## 四、三套真实预训练权重专项任务

需要检查并利用以下预训练权重：

1. CSSTrack原始预训练权重AQATrack.pth.tar，或实际已有AQATrack-ep150-full-256.pth.tar。
2. DaSSP-Net原始预训练权重Vipt.pth.tar。
3. SAM2.1官方基础模型预训练权重，优先使用Hiera-Base-Plus。

优先从服务器已有科研项目中查找权重，不重复下载。

此前已使用的SAM2源码目录：

`/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2`

此前使用的SAM2.1权重：

`/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2/checkpoints/sam2.1_hiera_base_plus.pt`

核实实际文件及源码版本。

必要时建立明确的官方SAM2源码commit记录。

实际读取并审计三套checkpoint：

- 文件绝对路径。
- 文件大小及SHA-256。
- checkpoint实际顶层结构。
- net、model、state_dict等实际字段。
- 参数名称、维度及数据类型。
- 原模型结构及对应参数语义。
- SST-SAMTrack目标模块。
- 兼容参数和不兼容参数。

### 4.1 SAM2.1预训练

完整加载版本对应的Hiera Image Encoder及FPN Neck权重。

检查当前Base Plus模型与checkpoint是否真实匹配。

检查位置编码、输入归一化、预处理及特征尺寸。

验证关闭BSSI时Stage Wrapper与原SAM2图像编码器的数值一致性。

当前SCTM采用256维目标Token和自定义多头光谱条件化Attention，而SAM2原Memory Attention存在64维KV等结构差异。

仅在确有结构和语义兼容证据的情况下迁移Memory Attention参数。

不能为了加载SAM2时序权重而随意修改SCTM结构。

### 4.2 AQATrack预训练

重点检查原Center Head、模板搜索关联、跟踪查询及其他实际继承组件。

根据真实源码和实际checkpoint进行参数映射。

不能将HiViT Backbone权重强行加载至Hiera。

允许部分兼容Center Head层迁移，要求逐层记录。

### 4.3 ViPT预训练

重点检查提示学习模块、Adapter、投影及兼容的光谱适配组件。

不能将ViPT的ViT Backbone权重强行加载至Hiera。

如果当前TCSA是全新设计，与ViPT提示模块不存在真实兼容参数，应如实记录。

不因ViPT权重不兼容而重构当前模型。

### 4.4 多源预训练加载机制

继续使用原config.py、YAML及模型构建体系。

支持三套权重的独立开关、路径、加载范围及来源记录。

明确区分：

- fresh training：加载实际兼容的多源预训练权重。
- resume training：恢复SST-SAMTrack完整训练checkpoint。
- evaluation：构建模型结构并严格加载SST-SAMTrack完整训练权重。

禁止未经声明的参数覆盖。

所有基础权重加载及冻结操作必须在Optimizer构建前完成。

恢复训练和正式测试不得重新覆盖已训练参数。

新增模块合理初始化，保持实际可训练。

生成：

- `docs/pretrained_weight_report.md`
- JSON格式的权重映射及初始化报告。

报告真实参数覆盖率、加载参数量、模块覆盖率、拒绝原因、冲突情况、冻结参数量及随机初始化模块。

检查加载后的实际参数值，不能只打印Successfully loaded。

三套权重均需要审计，但不强制每套权重必须存在有效迁移参数。

## 五、修复当前源码中影响GPU训练测试的问题

### 5.1 GPU Trainer验证工具

当前tools/verify_trainer_resume.py硬编码CPU。

增加明确的device配置，支持实际cuda设备。

确保模型、输入数据、Loss、梯度及Optimizer状态均位于正确GPU设备。

GPU请求失败时直接报错，不自动回退CPU。

### 5.2 训练及验证数据划分

检查lib/train/base_functions.py。

此前源码中训练和验证Loader均调用固定train split的数据加载逻辑。

最小必要区分训练与验证数据来源。

如果原数据协议不包含独立val，明确训练集内部验证的性质。

不得使用最终测试集进行训练、模型选择或反复参数调整。

核查实际数据集版本、序列划分及跨split重复情况。

### 5.3 模型参数组及梯度

检查Optimizer参数组真实内容。

确保TCSA、BSSI、SCTM、模板搜索交互、Box Token Encoder、Center Head所有可训练参数均被正确管理。

SAM2主干冻结时不得通过错误的no_grad阻断TCSA及BSSI梯度。

验证冻结参数不更新，新模块存在真实有限梯度及参数更新。

如使用DDP，检查module前缀是否影响Backbone学习率分组。

### 5.4 原测试入口

检查tracking/test_epoch.py。

修复set_state或其他仍硬编码experiments/csstrack目录的逻辑。

保持原测试入口及Evaluation Runner。

不得为了SST-SAMTrack重新建立独立正式评估体系。

增加显式测试设备配置。

正式GPU测试必须真实使用CUDA，不得自动回退CPU。

### 5.5 正式checkpoint加载

保留模型配置、训练配置、数据split、预训练权重来源及checkpoint哈希记录。

恢复训练时完整恢复：

- Model。
- Optimizer。
- Scheduler。
- Epoch。
- Global step。
- AMP scaler（如果启用）。
- 必要随机状态。

测试时不应依赖必须重新加载原AQATrack、ViPT或SAM2基础权重才能恢复已训练模型参数。

保留来源审计，但减少对原始绝对路径的不必要依赖。

## 六、真实GPU分阶段训练验证

所有阶段统一使用SSTtrack_newenv。

优先使用目前已有真实Base Plus预训练权重及CPU验证证据的Hiera-Base-Plus模型。

只有在GPU显存确实不足时，才考虑Tiny。

严格保持SST-SAMTrack v0.2模型方法：

- TCSA。
- BSSI。
- SCTM。
- 共享原Center Head。
- 1 Template + 4 Search。
- joint_bidirectional跨帧联合训练。
- 不强制真实帧号排序。
- 不要求训练时逐帧递归。
- 测试时严格在线因果性。

### G1：真实GPU单步验证

使用真实高光谱数据，通过原Dataset、Sampler、Processing、LTRLoader、Actor和Trainer执行。

先完成Batch=1，再完成Batch=2。

检查：

- 四Search联合前向。
- Search与Batch维度组织。
- 预测框与GT配对。
- Loss有限性。
- CUDA反向传播。
- TCSA、BSSI、SCTM、Center Head梯度。
- 实际Optimizer更新。
- 冻结主干参数不更新。
- NaN/Inf检查。
- 跨样本信息隔离。

### G2：GPU显存与吞吐量检查

实际测试Batch=4、8、16的可行性。

记录：

- GPU型号。
- 实际Batch Size。
- GPU显存峰值。
- 单步耗时。
- 每秒样本数。
- 是否发生OOM。
- AMP配置。
- 是否启用梯度累积或梯度检查点。

不允许为了显存不足随意关闭TCSA、BSSI、SCTM或减少4 Search。

### G3：100步真实固定样本过拟合

使用原Sampler及Processing获得真实训练样本，并固定处理后的样本或严格控制采样和扰动随机性。

使用原Actor、定位损失及Optimizer。

完成100次真实GPU参数更新。

记录总Loss、GIoU、L1、Focal、IoU、梯度和参数变化。

验证模型实际学习目标定位的能力。

不要将随机样本之间的Loss差异解释为收敛证据。

如果无法有效学习，先定位实际错误，再进入后续正式训练。

### G4：200样本GPU Pilot

采用真实高光谱训练数据及原训练链路。

完成200个训练样本的GPU Pilot。

每个样本包含1 Template和4 Search。

记录实际样本数、优化器更新次数、训练Loss、IoU、显存、训练吞吐量及异常情况。

验证原Trainer训练日志、TensorBoard和checkpoint保存。

### G5：GPU Checkpoint恢复

验证真实GPU checkpoint的保存和恢复。

恢复后检查Optimizer状态设备、Scheduler、Epoch、Global step及模型参数。

至少继续执行真实训练更新，确认续训可以正常进行，而不是仅检查文件读取。

### G6：真实GPU在线测试

使用已生成的有效诊断checkpoint，在非训练序列上完成完整在线GPU跟踪链路检查。

仅使用首帧GT初始化。

检查搜索区域裁剪、Hann Window、Center Head解码、坐标回映、边界裁剪及SCTM历史更新。

确认不会访问未来帧及当前帧GT。

使用原Evaluation Runner和指标工具。

诊断模型的指标仅用于检查工程链路，不作为正式论文结果。

## 七、首轮真实训练数据

优先采用此前已成功解码12,839帧的真实16波段数据。

训练目录：

`/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/train`

对应测试目录：

`/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test`

实际核实目录、数据划分、数据版本、GT坐标及辐射缩放设置。

不能在尚未核实数据协议的情况下将IMEC16结果直接标记为官方HOT2020结果。

原IMEC25存在6个帧数与GT数量不一致的序列。

单独调查原因，不擅自截断或修改GT，不阻塞已经通过真实数据验证的16波段训练。

真实15波段数据后续继续检查，不能用合成数据验证替代真实数据结果。

## 八、正式GPU训练配置

保留现有base_plus.yaml和tiny.yaml。

新增实际需要的GPU验证与正式训练配置：

- base_plus_gpu_smoke.yaml
- base_plus_gpu_overfit.yaml
- base_plus_gpu_pilot.yaml
- base_plus_gpu_imec16.yaml
- tiny_gpu_imec16.yaml（必要时）

正式训练尽量保持原CSSTrack配置：

- Template Size=128。
- Search Size=256。
- Template Number=1。
- Search Number=4。
- Template Factor=2。
- Search Factor=4。
- Search Center Jitter=3.5。
- Search Scale Jitter=0.5。
- Optimizer=AdamW。
- LR=0.0001。
- Weight Decay=0.0001。
- Epoch=30。
- Sample per Epoch=60000。
- LR Drop Epoch=24。
- GIoU Weight=2。
- L1 Weight=5。
- Gradient Clip Norm=0.1。
- Context Drop=0.1。
- SCTM TRAIN_MODE=joint_bidirectional。
- FROZEN_BACKBONE=True。

Batch Size优先尝试16，以真实显存及吞吐量测试为准。

AMP先保持False；确有需要时验证BF16或FP16稳定性。

GPU验证、Pilot及正式训练使用相互独立的输出目录。

不得将以前CPU诊断checkpoint或Pilot checkpoint误作为正式训练恢复点。

不得擅自改变原训练协议。

## 九、实际启动正式GPU训练

满足前述必要条件后，直接启动正式训练。

统一使用：

`/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`

使用原CSSTrack训练入口，例如：

```bash
CUDA_VISIBLE_DEVICES=实际可用GPU编号 \
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python \
tracking/train.py \
--script sst_samtrack \
--config base_plus_gpu_imec16 \
--save_dir output/base_plus_gpu_imec16 \
--mode single \
--use_wandb 0
```

实际核实原入口参数及新增配置有效。

不要仅输出训练命令而不执行。

真实记录：

- 执行命令。
- Python解释器。
- GPU编号及型号。
- Batch Size。
- 配置文件路径。
- 进程PID。
- 训练日志路径。
- TensorBoard路径。
- Checkpoint保存路径。
- 当前Epoch和Iteration。
- 当前GPU利用率及显存占用。

至少核实正式训练已经持续产生正常迭代日志和实际GPU计算。

训练启动不等于训练完成，必须准确标注运行状态。

## 十、正式GPU测试与评价

当正式GPU训练产生有效checkpoint之后，使用SSTtrack_newenv继续执行GPU测试。

保留原CSSTrack在线测试机制。

仅使用首帧GT，后续依据上一帧预测框进行搜索区域裁剪。

测试使用正式训练得到的SST-SAMTrack完整checkpoint。

禁止使用未来帧、当前帧GT及任何离线真值辅助跟踪。

使用原Evaluation Runner及原指标计算代码。

提供：

- 指定GPU测试命令。
- 指定epoch checkpoint测试命令。
- 单序列测试命令。
- 完整测试数据集命令。
- AUC及DP@20计算命令。
- 成功率和精度曲线绘制命令。
- 跟踪结果及可视化保存位置。

实际记录：

- AUC。
- DP@20。
- FPS。
- GPU显存占用。
- 参数量。
- 可训练参数量。
- 逐序列跟踪结果。
- 数据集实际版本和划分。

FPS需明确GPU同步、预热、数据加载和模型计算的计时范围。

正式性能结果必须来自独立测试数据。

## 十一、源码对标及真实验证报告

更新：

- README.md
- docs/pretrained_weight_report.md
- docs/validation_report.md
- docs/engineering_alignment.md
- docs/source_audit.md
- docs/experiment_plan.md

建议新增：

- docs/gpu_environment_report.md
- docs/gpu_training_report.md
- docs/gpu_evaluation_report.md

报告中清楚区分：

- PASS：真实验证通过。
- FAIL：实际执行失败。
- BLOCKED：缺少必要执行条件。
- NOT RUN：尚未执行。
- RUNNING：正在实际运行。
- COMPLETED：已完成全部指定任务。

不要将CPU运行结果写成GPU结果。

不要将单步训练或诊断序列的指标写成正式模型性能。

不要虚构预训练加载率、训练日志、Loss、梯度、GPU性能或实验结果。

## 十二、最终交付及当前任务重点

当前最优先任务不是增加创新模块，不是重新设计模型方法，也不是不断撰写新的概念方案。

而是：

1. 统一SSTtrack_newenv真实执行环境。
2. 恢复或确认实际GPU可用。
3. 完成AQATrack、ViPT及SAM2.1预训练审计和兼容迁移。
4. 修复影响GPU训练及测试的实际源码问题。
5. 完成GPU四Search联合训练验证。
6. 完成100步真实样本过拟合。
7. 完成200样本GPU Pilot及checkpoint恢复。
8. 实际启动正式GPU训练。
9. 使用有效训练checkpoint开展正式GPU测试和评估。

最终给出真实运行环境、权重加载报告、正式配置、训练测试命令、训练日志、checkpoint路径、GPU验证结果及待解决事项。

如果真实GPU不可访问，停止无意义的重复CPU实验，明确具体阻塞原因，提供在SSTtrack_newenv中可直接执行的服务器命令。

严格保密，不向外部上传未公开代码、模型、数据、权重、论文、日志及实验结果。

保留原有私有仓库、已有源码、服务器数据及虚拟环境。

现在从当前真实开发进度继续，在SSTtrack_newenv虚拟环境中开展实际源码修复、预训练权重加载、GPU训练和GPU测试，不要再次停留在总体方案分析阶段。

## 60. 助手 · 2026-12-11T02:25:07.958Z

我先核对当前执行位置、`SSTtrack_newenv`、GPU 设备和项目状态，再沿现有训练与测试入口修复可确认的接口问题。若当前进程看不到 GPU，我会检查是否能通过已授权的服务器终端执行，并准确记录阻塞点。

## 61. 助手 · 2026-12-11T02:25:51.175Z

当前会话在 `4090server2`，`SSTtrack_newenv` 路径和项目文件均存在；但该进程没有 `/dev/nvidia*`，CUDA 张量反向传播报 `No CUDA GPUs are available`。到 `10.68.198.99` 的 SSH 连接也被当前沙箱拒绝。我会继续修复与 GPU 无关、已能从源码确认的启动器、数据划分和测试入口问题，再尝试受控的远端访问。

## 62. 助手 · 2026-12-11T02:27:14.172Z

源码核对确认三处会影响正式运行：`tracking/train.py` 用裸 `python` 和 `os.system` 启动子进程；训练与验证数据构建都落到固定训练根目录；测试入口会读取并重写 CSSTrack YAML，且 SST 跟踪器在 CUDA 不可用时会自动退回 CPU。我会以最小改动修复这些入口，并保持原 Sampler、Processing、Trainer 和 Evaluation Runner。

## 63. 助手 · 2026-12-11T02:35:47.501Z

入口修复已在 `SSTtrack_newenv` 下通过测试：训练启动器会使用当前解释器并传递子进程失败；显式 CUDA 测试请求会直接报错；训练与验证根目录可区分，且配置为最终测试根目录时会拒绝。当前测试为 **26 passed**。我也用真实 Base-Plus 权重检查了关闭 BSSI 后的 SAM2 阶段包装器：306/306 键匹配，FPN 输出最大绝对误差为 0。GPU 阶段仍需设备可见后执行。

## 64. 用户 · 2026-12-11T02:54:12.438Z

# Context from my IDE setup:

## Active file: sst_samtrack/model.py

## Open tabs:
- model.py: sst_samtrack/model.py

## My request:
继续

## 65. 助手 · 2026-12-11T06:06:02.180Z

## 当前进度

项目位于 `/data/zhouyiqing/tmp/SST-SAMTrack`。本轮按用户要求统一使用 `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`（Python 3.9.0、PyTorch 2.7.0+cu126）。已阅读 v0.2 规范和主要工程文档，并核实真实 IMEC16 train/test、SAM2 源码及预训练权重路径。

已完成的源码修改：

- [tracking/train.py](/data/zhouyiqing/tmp/SST-SAMTrack/tracking/train.py)：改用 `sys.executable` 和 `subprocess.run(check=True)`；分布式入口改用 `torch.distributed.run`。[run_training.py](/data/zhouyiqing/tmp/SST-SAMTrack/lib/train/run_training.py)读取 `LOCAL_RANK`。
- [base_functions.py](/data/zhouyiqing/tmp/SST-SAMTrack/lib/train/base_functions.py)：区分 train/val 根目录，拒绝与最终 test 根目录相同的训练或验证目录；修复 DDP `module.` 前缀对 Hiera 学习率分组的影响，并检查可训练参数恰好进入一个优化器参数组。[hsi3d.py](/data/zhouyiqing/tmp/SST-SAMTrack/lib/train/dataset/hsi3d.py)现可使用显式数据根目录。
- [train_script.py](/data/zhouyiqing/tmp/SST-SAMTrack/lib/train/train_script.py)：仅当设置了独立 val 根目录时，将原 val Loader 交给原 Trainer。[base_trainer.py](/data/zhouyiqing/tmp/SST-SAMTrack/lib/train/trainers/base_trainer.py)记录并检查恢复训练的验证目录。
- [tracking/test_epoch.py](/data/zhouyiqing/tmp/SST-SAMTrack/tracking/test_epoch.py)：修复直接启动时的导入路径，去掉原先会重写 CSSTrack YAML 的 `set_state`，增加 `--device`。SST 显式请求 CUDA 时不再退回 CPU；对应参数和 Tracker 已接入。
- 新增 Base-Plus GPU smoke、overfit、pilot、正式训练和 Tiny 正式训练 YAML；新增 [run_gpu_stages.py](/data/zhouyiqing/tmp/SST-SAMTrack/tools/run_gpu_stages.py)，计划通过原 Sampler、Actor、LTRTrainer执行固定处理后样本的 100 步过拟合、200 样本 pilot 和单步续训。
- [verify_trainer_resume.py](/data/zhouyiqing/tmp/SST-SAMTrack/tools/verify_trainer_resume.py)增加 CUDA 参数及 AdamW moment 设备检查。[plot_results.py](/data/zhouyiqing/tmp/SST-SAMTrack/lib/test/analysis/plot_results.py)刚加入缺少 `tikzplotlib`/LaTeX 时的 PDF 绘图回退，**尚未测试**。

## 已取得的真实证据

- `SSTtrack_newenv` 下测试曾达到 **26 passed、2 warnings**；这发生在最后新增 `run_gpu_stages.py` 和修改绘图文件之前，需重跑。
- 真实 SAM2.1 Base-Plus 权重：Hiera/FPN **306/306** 键匹配；关闭 BSSI 后，128×128 输入的 Stage Wrapper 与原图像编码器 FPN 最大绝对误差 **0.0**。
- 权重 SHA-256 本轮重新核对，与 [pretrained_weight_report.md](/data/zhouyiqing/tmp/SST-SAMTrack/docs/pretrained_weight_report.md)一致：AQATrack `29d3…dde24f`、ViPT `9bbc…14b30`、Base-Plus `a234…004c5`、Tiny `7402…4be69`。
- 原训练入口的 Base-Plus smoke 命令确实启动了 `SSTtrack_newenv` 子进程，并在 `torch.cuda.set_device(0)` 报 `No CUDA GPUs are available`；父进程正确返回非零状态。显式 CUDA 测试入口同样在运行前报错。

## GPU 阻塞与环境

当前主机名为 `4090server2`，并未证实它就是用户指定的 `10.68.198.99`。`nvidia-smi` 无法连接驱动，`/dev/nvidia*` 不存在，`torch.cuda.is_available()` 为 False，CUDA 张量反向传播报 `No CUDA GPUs are available`。到 `zhouyiqing@10.68.198.99` 的 SSH：沙箱内为 socket 不允许；升级执行后为 **port 22 Connection refused**。因此 G1–G6、100 步 GPU 过拟合、200 样本 GPU pilot、正式训练及正式测试仍为 **BLOCKED/NOT RUN**；不得声称已启动训练。

`SSTtrack_newenv` 缺少 `pytest` 和 `tikzplotlib`。未修改虚拟环境。为测试，临时在 `/tmp/sst_samtrack_test_deps` 建立到另一现有 Python 3.9 环境中 pytest、pluggy、iniconfig、py、exceptiongroup、tomli 的软链接；运行时仍使用 `SSTtrack_newenv` 解释器。测试命令：

```bash
PYTHONPATH=/tmp/sst_samtrack_test_deps \
SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2 \
OMP_NUM_THREADS=4 \
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -m pytest tests -q
```

## 下一步

1. 重跑上述测试和 `compileall`；特别检查刚修改的绘图回退及 [run_gpu_stages.py](/data/zhouyiqing/tmp/SST-SAMTrack/tools/run_gpu_stages.py) 的契约。该工具目前仅测试过 `--help` 和“无 GPU 时明确失败”，未运行过训练。
2. 用已有 CPU 诊断结果文件验证原 `print_results`、`plot_results` 可导入及 PDF 生成；不得把诊断指标当正式结果。
3. 审查 G3/G4/G5 工具的 checkpoint、固定 batch、样本数、续训逻辑；必要时补充小型测试。注意用户不希望大量重复 CPU 训练。
4. 更新 README、`docs/engineering_alignment.md`、`docs/source_audit.md`、`docs/experiment_plan.md`、`docs/validation_report.md`；新增 GPU 环境、训练、评估报告，真实记录本轮命令、失败和阻塞。注明当前目录 `.git` 为空且只读，`git status`/commit 无法取得。
5. 给出在具备 GPU 的服务器终端可直接执行的 `SSTtrack_newenv` 命令。只有设备可见且 G1–G6 依序通过，才启动正式训练；不要上传私有代码、数据或权重。

## 66. 用户 · 2026-12-11T06:06:02.435Z

# Context from my IDE setup:

## Active file: sst_samtrack/model.py

## Open tabs:
- model.py: sst_samtrack/model.py

## My request:
继续

## 67. 助手 · 2026-12-11T06:06:06.027Z

我会接着核对上轮新增的 GPU 阶段工具和测试入口，运行当前环境能够执行的验证，再把真实结果与 GPU 阻塞情况写入工程报告。

## 68. 助手 · 2026-12-11T06:06:42.888Z

当前解释器下 `compileall` 和 26 个测试全部通过。接下来我会检查 GPU 阶段脚本的样本计数、续训和绘图调用，避免服务器 GPU 恢复后才暴露流程错误。

## 69. 助手 · 2026-12-11T06:09:09.495Z

GPU 续训工具已改为先从 Pilot checkpoint 恢复，再核对实际新增的一次参数更新、优化器步数和调度器状态。原评价绘图入口也已用已有诊断缓存跑通，成功率和精度 PDF 能生成；这些仍不是正式测试结果。

## 70. 助手 · 2026-12-11T06:14:02.223Z

源码继承清单已重新计算：129 个源文件和对应工程文件的哈希均与清单一致，其中 114 个保持原样、15 个有记录的修改。GPU 仍不可见；我会补齐阶段工具对 checkpoint 文件和梯度的检查，然后结束本轮可执行验证。

## 71. 助手 · 2026-12-11T06:15:08.685Z

已继续完成工程检查与修复：

- 加强 [GPU 阶段工具](/data/zhouyiqing/tmp/SST-SAMTrack/tools/run_gpu_stages.py)：续训时核对 checkpoint、优化器步数、调度器、梯度及实际参数更新；Pilot 配置预留了续训所需的第二个 epoch。
- 修复原评价绘图入口的可选依赖问题。已有 **CPU 诊断缓存**可生成成功率和精度 PDF；这不是正式测试结果。
- 更新[源码继承清单](/data/zhouyiqing/tmp/SST-SAMTrack/docs/inheritance_manifest.tsv)及[验证报告](/data/zhouyiqing/tmp/SST-SAMTrack/docs/validation_report.md)：129 个源文件和工程文件的哈希核对通过，114 个保持原样、15 个有修改。`SSTtrack_newenv` 下编译通过，**26 个测试通过**。

**GPU 任务仍为 BLOCKED。** 当前主机 `4090server2` 没有 `/dev/nvidia*`，`nvidia-smi` 无法连接驱动，CUDA 张量分配报 `No CUDA GPUs are available`。因此没有启动 100 步过拟合、200 样本 Pilot、正式训练或正式测试，也没有可报告的 GPU 指标。

在能访问 GPU 的服务器终端，按 [GPU 环境检查](/data/zhouyiqing/tmp/SST-SAMTrack/docs/gpu_environment_report.md)先验证设备和反向传播，再依次执行[训练命令](/data/zhouyiqing/tmp/SST-SAMTrack/docs/gpu_training_report.md)；获得正式 checkpoint 后使用[测试命令](/data/zhouyiqing/tmp/SST-SAMTrack/docs/gpu_evaluation_report.md)。

## 72. 用户 · 2026-12-11T06:23:05.073Z

# Context from my IDE setup:

## Active file: sst_samtrack/model.py

## Open tabs:
- model.py: sst_samtrack/model.py
- inheritance_manifest.tsv: docs/inheritance_manifest.tsv

## My request:
# SST-SAMTrack GPU访问阻塞问题专项修复及继续训练任务

当前需要纠正此前关于服务器NVIDIA驱动不可用的判断。

我已经在真实远程服务器终端执行nvidia-smi，服务器4张RTX 4090均正常显示，且存在多个正在运行的GPU计算进程。

其中GPU 2已有通过SSTtrack_newenv虚拟环境运行的Python进程，PID为1217502，占用2354 MiB显存。

截图中的GPU 2总显存为24564 MiB，已用2379 MiB，GPU利用率10%。

因此，不能简单将Codex内部nvidia-smi失败判断为服务器驱动损坏。

当前更需要排查Codex命令执行沙箱、GPU设备访问权限、容器隔离及挂载命名空间等问题。

## 一、检查真实执行环境

项目目录：

`/data/zhouyiqing/tmp/SST-SAMTrack`

服务器：

`10.68.198.99`

虚拟环境：

`SSTtrack_newenv`

指定Python解释器：

`/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`

请实际检查：

- hostname
- whoami
- id
- pwd
- ls -l /dev/nvidia\*
- nvidia-smi -L
- CUDA_VISIBLE_DEVICES
- NVIDIA_VISIBLE_DEVICES
- readlink /proc/self/ns/mnt
- readlink /proc/self/ns/pid
- readlink /proc/self/ns/user
- cat /proc/self/cgroup
- which python
- which nvidia-smi

区分服务器真实物理环境与Codex命令执行环境。

即使hostname相同，也不能认为GPU设备访问权限完全相同。

## 二、检查Codex沙箱限制

此前Codex报告：

- 当前执行环境没有/dev/nvidia\*。
- nvidia-smi无法连接驱动。
- CUDA张量分配失败。
- SSH连接被沙箱拒绝。

这些现象可能由沙箱权限限制导致。

如果普通命令执行环境无法访问GPU，请通过Codex支持的正常审批机制，申请必要的沙箱外执行权限，由用户审批后运行nvidia-smi及CUDA验证命令。

不要绕过安全策略，不擅自修改服务器系统权限。

不要重装NVIDIA驱动、CUDA、PyTorch，不重建SSTtrack_newenv，不修改其他用户正在使用的环境，不终止其他GPU进程。

不要反复执行已经明确无法访问GPU的沙箱内CPU测试。

## 三、真实CUDA验证

优先检查物理GPU 2，其次GPU 1，具体以实时显存和进程情况为准。

使用CUDA_VISIBLE_DEVICES指定GPU，并使用SSTtrack_newenv中的绝对Python解释器路径。

真实完成：

- torch.cuda.is_available()
- GPU设备名称读取。
- CUDA张量分配。
- GPU矩阵运算。
- CUDA反向传播。
- torch.cuda.synchronize()
- 有限梯度检查。

记录真实Python路径、PyTorch版本、CUDA版本、GPU名称及显存。

如果沙箱外执行成功，应将此前GPU阻塞原因修正为Codex执行环境设备访问受限，而不是服务器驱动损坏。

## 四、继续当前SST-SAMTrack工程

此前已完成26项测试、原CSSTrack训练测试入口接入、权重恢复及GPU阶段工具开发。

不再重新构建模型，不再大规模修改TCSA、BSSI、SCTM，不再重复进行无意义的CPU诊断。

完整阅读已有：

- docs/gpu_environment_report.md
- docs/gpu_training_report.md
- docs/gpu_evaluation_report.md
- docs/validation_report.md
- tools/run_gpu_stages.py

核实其中已经存在的实际GPU运行命令、配置及权重路径。

完成实际预训练权重加载检查，包括AQATrack、ViPT及SAM2.1兼容参数。

保持当前冻结策略：

- 冻结SAM2.1 Hiera Trunk及FPN。
- 训练TCSA、BSSI、SCTM及其他新增模块。
- 训练共享Center Head。
- 保持1 Template + 4 Search并行联合训练。

## 五、恢复GPU阶段执行

GPU可用后，优先复用已完成的tools/run_gpu_stages.py及原CSSTrack训练入口，继续执行：

1. 真实GPU Batch=1/2联合前反传。
2. 各核心模块梯度及实际参数更新检查。
3. 冻结SAM2参数不变化检查。
4. Batch Size显存测试。
5. 100步真实固定样本过拟合。
6. 200样本GPU Pilot。
7. GPU checkpoint恢复与续训。
8. 独立视频序列GPU在线测试。
9. 正式GPU训练。
10. 正式测试及原指标计算。

全部统一使用SSTtrack_newenv虚拟环境。

保留已有工程、数据、权重及配置，不擅自改变模型方法和原高光谱跟踪训练协议。

## 六、如果Codex仍无法访问GPU

如果经过正常权限审批后，Codex执行环境仍然无法直接访问GPU，不要继续错误判断服务器驱动异常。

请将已经实现的GPU验证、过拟合、Pilot、正式训练和正式测试命令整理成可以在真实远程VSCode终端直接复制执行的完整命令。

命令必须包含实际存在的：

- 项目目录。
- Python解释器绝对路径。
- GPU编号设置。
- SAM2源码路径。
- 预训练权重路径。
- 数据目录。
- 实际配置名称。
- tools/run_gpu_stages.py真实参数。
- 训练日志及checkpoint保存目录。

不要提供未经检查的脚本参数或虚构路径。

用户将在真实服务器终端执行GPU命令，Codex继续负责读取实际日志、诊断错误及必要源码修复。

现在优先解决Codex的GPU设备访问问题，随后直接推进真实GPU实验。严格区分服务器GPU状态与Codex沙箱GPU可见性，不再重复CPU验证。

## 73. 助手 · 2026-12-11T06:23:12.461Z

我先核对当前执行进程的设备节点、命名空间和已有 GPU 命令，再通过正常审批机制尝试在沙箱外运行 `nvidia-smi` 与 CUDA 反向传播验证。用户终端的截图已说明服务器 GPU 正常；这里会单独判断 Codex 进程能否访问。

## 74. 助手 · 2026-12-11T06:23:39.911Z

已定位到环境差异：普通 Codex 命令看不到 `/dev/nvidia*`；经正常审批的沙箱外只读检查能看到 4 张 RTX 4090，且挂载、PID、用户命名空间编号均不同。服务器驱动正常，先前“驱动不可用”的结论只适用于受限执行环境。接下来在 GPU 2 上用指定解释器做小规模 CUDA 计算与反向传播。

## 75. 助手 · 2026-12-11T06:24:50.688Z

GPU 2 的真实 CUDA 前反传已通过。Base-Plus、原数据链路、1 Template + 4 Search 的 Batch 1 更新成功：TCSA、BSSI、SCTM、Center Head 梯度均为有限非零值，冻结主干无梯度；checkpoint 与优化器、调度器恢复也通过。峰值 PyTorch 已分配显存约 2.51 GB。现在继续测 Batch 2 和更大 Batch 的可行性。

## 76. 助手 · 2026-12-11T06:27:03.495Z

Batch 2、4、8 的真实单步训练与恢复均通过，PyTorch 峰值已分配显存分别约 4.69、9.07、17.75 GB。GPU 2 当前空闲约 21.7 GiB，Batch 16 按已测增长量会超过单卡容量，我不会让它争抢现有任务的显存。下一步用 Batch 1 固定真实样本执行 100 次更新，检查 Loss 与 IoU 的实际学习趋势。

## 77. 助手 · 2026-12-11T06:28:05.863Z

100 步固定真实样本过拟合已通过：同一处理后 Batch 的总 Loss 从 9.9604 降到 0.0604，IoU 从 0.1430 升到 0.9739；四个核心模块及 Center Head 均有有限非零梯度和参数更新，冻结主干保持不变。该结果只验证定位链路能学习，不能作为泛化性能。现在执行 200 个真实采样样本的 GPU Pilot 与续训。

## 78. 助手 · 2026-12-11T06:29:59.440Z

200 样本 GPU Pilot 已完成：Batch 2、100 次优化器更新，四个模块梯度有限且参数发生更新，checkpoint 已保存。随后从该完整 checkpoint 恢复，确认 epoch 1、global_step 100 和四组优化器步数均恢复，再执行一次真实更新到 global_step 101。接下来用这个**诊断 checkpoint**在独立 test 序列跑原在线评价入口，只检查因果跟踪链路。

## 79. 助手 · 2026-12-11T06:32:14.632Z

独立 test 序列 `bus` 的 131 帧已通过原 Evaluation Runner 在 GPU 上跟踪并保存结果；用第 3 帧替换试验验证了前两帧预测不受未来图像影响。单序列诊断指标来自 Pilot checkpoint，不能作为正式性能。考虑 GPU 2 上已有进程及实测显存，正式训练将使用独立的 Batch 4 配置，保留 4 Search、30 epoch 和原优化协议；原 Batch 16 配置不改动。

## 80. 助手 · 2026-12-11T06:33:48.410Z

后台 `nohup` 启动没有留下运行进程或日志；当前证据不能把它记为正式训练已启动。我会改用受控的前台执行会话启动同一原训练入口，确认子进程、连续迭代日志和 GPU 占用后再记录 RUNNING。

## 81. 助手 · 2026-12-11T06:35:10.873Z

正式训练已在 GPU 2 上持续运行：启动器 PID 1301974，训练子进程 PID 1301978；日志显示 Base-Plus 306 个 SAM2 参数键和 69 个 AQATrack 预测头参数键已迁移，并已到 epoch 1 的 **50/15000** 次迭代。GPU 2 显存占用约 14.9 GB（含原有进程）。我会把报告中误写成“服务器驱动损坏”的措辞更正为“普通 Codex 沙箱设备不可见”，并记录这些真实运行证据。

## 82. 助手 · 2026-12-11T06:43:57.986Z

已确认阻塞来自 **Codex 普通执行沙箱的 GPU 设备隔离**，不是服务器驱动故障。经正常审批的沙箱外执行可看到 4 张 RTX 4090；在物理 GPU 2 上，`SSTtrack_newenv` 的 CUDA 矩阵计算和有限梯度反传通过。[环境报告](/data/zhouyiqing/tmp/SST-SAMTrack/docs/gpu_environment_report.md)记录了两种执行环境的设备节点与命名空间差异。

真实 GPU 工程门禁已推进：

- 1 Template + 4 Search 的 Batch 1、2、4、8 单步训练、核心模块梯度和 checkpoint 恢复均通过；Batch 16 因实测显存与现有进程占用未运行。
- 100 步固定真实样本过拟合通过：Loss **9.9604 → 0.0604**，IoU **0.1430 → 0.9739**。
- 200 真实样本 Pilot 完成 100 次更新；恢复后继续更新至 global step 101。
- Pilot checkpoint 在独立 test 序列完成 131 帧 GPU 在线跟踪，未来帧替换不影响先前预测。单序列指标仅作链路诊断。

**正式 Base-Plus 训练正在 GPU 2 运行**：Batch 4，启动器 PID `1301974`、训练 PID `1301978`；最后核实已到 epoch 1 的 **1450/15000** 次迭代。配置见[正式 YAML](/data/zhouyiqing/tmp/SST-SAMTrack/experiments/sst_samtrack/base_plus_gpu_imec16_b4.yaml)，实时记录见[训练日志](/data/zhouyiqing/tmp/SST-SAMTrack/output/base_plus_gpu_imec16_b4/logs/sst_samtrack-base_plus_gpu_imec16_b4.log)。SAM2.1 加载 306/306 键，AQATrack 加载 69 键；ViPT 已审计，但与 AQATrack 的可迁移目标重叠，未用于本轮初始化。

完整结果和命令已写入[训练报告](/data/zhouyiqing/tmp/SST-SAMTrack/docs/gpu_training_report.md)与[评价报告](/data/zhouyiqing/tmp/SST-SAMTrack/docs/gpu_evaluation_report.md)。**正式训练尚未完成，也尚无正式 checkpoint；正式测试与性能指标为 NOT RUN。**

## 83. 用户 · 2026-12-11T07:44:40.375Z

# Context from my IDE setup:

## Active file: experiments/sst_samtrack/base_plus_gpu_imec16_b4.yaml

## Active selection of the file:
SAMPLE_PER_EPOCH
## Open tabs:
- base_plus_gpu_imec16_b4.yaml: experiments/sst_samtrack/base_plus_gpu_imec16_b4.yaml
- sst_samtrack-base_plus_gpu_imec16_b4.log: output/base_plus_gpu_imec16_b4/logs/sst_samtrack-base_plus_gpu_imec16_b4.log
- model.py: sst_samtrack/model.py
- inheritance_manifest.tsv: docs/inheritance_manifest.tsv

## My request:
当前项目参数设置中每个epoch的采样次数SAMPLE_PER_EPOCH设置为20000（60000改20000）后，再次运行至30个epoch

## 84. 助手 · 2026-12-11T07:45:03.166Z

我会先核实上一轮正式训练是否仍在运行及其 checkpoint 状态，再把 `SAMPLE_PER_EPOCH` 改为 20000。随后停止我启动的旧训练，在独立输出目录从头启动 30 epoch 新训练，避免把两种采样配置的日志和权重混在一起。

## 85. 助手 · 2026-12-11T07:45:26.819Z

## 交接摘要

**当前用户任务：**将 [base_plus_gpu_imec16_b4.yaml](/data/zhouyiqing/tmp/SST-SAMTrack/experiments/sst_samtrack/base_plus_gpu_imec16_b4.yaml) 的 `DATA.TRAIN.SAMPLE_PER_EPOCH` 从 **60000 改为 20000**，重新运行 **30 epoch**。本轮只完成了启动前核查，**尚未修改配置或启动新训练**。

### 已核实状态

- 旧配置仍是 `SAMPLE_PER_EPOCH: 60000`、`BATCH_SIZE: 4`、`TRAIN.EPOCH: 30`。
- 上轮由 Codex 启动的旧训练 PID `1301974`、`1301978` **均已退出**；GPU 2 当前只占约 2379 MiB，无需停止旧进程。
- 旧日志最后到 epoch 1 的 **4150/15000** 次迭代；未发现 `.pth.tar` checkpoint。**不能从这次运行续训为新采样配置。**
- `tmux` 可用。现有会话 `qhst_hot2023_s3_test` 属于其他工作，**不要修改它**。建议为新训练创建专用 tmux 会话。
- 普通 Codex 沙箱看不到 GPU；使用 `exec_command` 的 `sandbox_permissions:"require_escalated"` 可访问真实服务器 GPU。指定解释器：`/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`，物理 GPU 2 通过 `CUDA_VISIBLE_DEVICES=2` 选择。

### 既有验证

GPU Batch 1/2/4/8、100 步真实固定样本过拟合、200 样本 Pilot、checkpoint 恢复、独立 test 序列在线诊断均已通过。正式 60000 样本配置曾运行，但未完成 epoch 1，**无正式 checkpoint 或正式测试结果**。详见 [GPU 训练报告](/data/zhouyiqing/tmp/SST-SAMTrack/docs/gpu_training_report.md)。

### 下一步

1. 保存旧 60000 配置快照到旧输出目录，修改当前 YAML 的 `SAMPLE_PER_EPOCH` 为 **20000**；保持 Batch 4、4 Search、30 epoch 和其余配置不变。
2. 为新运行创建**独立输出目录**，例如 `output/base_plus_gpu_imec16_b4_s20k`，避免混用旧日志。
3. 在 GPU 可见的审批执行环境中，用**新的专用 tmux 会话**启动原入口 `tracking/train.py`，设置以下真实路径：
   - `SAM2_ROOT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2`
   - `SAM2_CHECKPOINT=/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2/checkpoints/sam2.1_hiera_base_plus.pt`
   - `AQATRACK_CHECKPOINT=/data/zhouyiqing/tmp/samurai/CSSTrack_SAM2/CSSTrack-HOT2020/pretrained_models/AQATrack-ep150-full-256.pth.tar`
   - `SST_HOT2020_TRAIN=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/train`
   - `SST_HOT2020_TEST=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test`
   - `CUDA_VISIBLE_DEVICES=2`
4. 核实新日志显示每 epoch **5000 次迭代**（20000 ÷ Batch 4）、预训练加载、真实 GPU 占用和持续迭代；记录 tmux 会话、PID、日志和 checkpoint 路径。
5. 更新 README、GPU 训练/验证报告，准确标记新任务 **RUNNING**；30 epoch 完成前不要声称 COMPLETED，正式测试须等待有效正式 checkpoint。

## 86. 助手 · 2026-12-11T07:45:38.864Z

我会先核对配置、旧训练进程和输出目录，再把每个 epoch 的采样数改为 20000。随后用独立输出目录启动 30 epoch 训练，并检查日志是否持续产生迭代。

## 87. 助手 · 2026-12-11T07:46:07.269Z

旧训练已停在第 1 个 epoch 的 4150/15000 次迭代，且没有 checkpoint。我会保留旧日志与配置快照，为 20000 次采样的新训练单独建立配置名和输出目录，避免 TensorBoard 记录混在一起。

## 88. 助手 · 2026-12-11T07:46:58.947Z

GPU 可见执行环境中，2 号卡目前约有 21.7 GiB 空闲显存；新配置已确认是 Batch 4、4 Search、30 epoch。我现在用原 `tracking/train.py` 入口在专用 tmux 会话中启动，并检查预训练加载和首批迭代。

## 89. 助手 · 2026-12-11T07:48:26.904Z

新训练已经在 GPU 2 上持续迭代，日志显示第 1 个 epoch 为 **5000 次迭代**，与 20000 样本、Batch 4 一致；目前到 100/5000，损失为有限值。我会把新运行状态写入报告，并保留旧 60000 配置运行的历史记录。

## 90. 助手 · 2026-12-11T07:51:19.301Z

已将 [配置文件](/data/zhouyiqing/tmp/SST-SAMTrack/experiments/sst_samtrack/base_plus_gpu_imec16_b4.yaml) 的 `SAMPLE_PER_EPOCH` 从 60000 改为 **20000**，并从头启动了独立的 **30 epoch** 训练。Batch 4 和每样本 4 个 Search 保持不变；每个 epoch 为 5000 次迭代。旧运行没有 checkpoint，日志和原配置快照已保留。

**当前状态：RUNNING，尚未完成 30 epoch。** 截至 2026-12-11 15:50:40，GPU 2 上的训练到达 epoch 1 的 **500/5000** 次迭代，损失有限；tmux 会话为 `sst_imec16_b4_s20k`。可查看[实时日志](/data/zhouyiqing/tmp/SST-SAMTrack/output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log)；checkpoint 将在第 10、20、30 个 epoch 保存。

## 91. 用户 · 2026-12-11T09:47:38.642Z

# Context from my IDE setup:

## Active file: output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log

## Open tabs:
- sst_samtrack-base_plus_gpu_imec16_b4_s20k.log: output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log
- base_plus_gpu_imec16_b4.yaml: experiments/sst_samtrack/base_plus_gpu_imec16_b4.yaml
- sst_samtrack-base_plus_gpu_imec16_b4.log: output/base_plus_gpu_imec16_b4/logs/sst_samtrack-base_plus_gpu_imec16_b4.log
- model.py: sst_samtrack/model.py
- inheritance_manifest.tsv: docs/inheritance_manifest.tsv

## My request:
当前项目，再开一个进程，监控训练但不要影响训练进程，训练完存储一个epoch权重，则立即测试评估一个epoch权重得到auc、dp@20等指标结果

## 92. 助手 · 2026-12-11T09:47:45.685Z

我会先核对训练进度、checkpoint 的保存规则和现有测试入口，再启动独立监控进程。监控进程会等待权重文件完整写入，并使用独立 GPU 运行评估，避免占用训练进程所在的 GPU 2。

## 93. 助手 · 2026-12-11T09:49:19.569Z

当前 Trainer 只在第 10、20、30 个 epoch 保存权重；训练已到第 5 个 epoch。我会让监控进程只响应这三个实际保存的 checkpoint：先核对 SHA-256，再通过原测试入口跑完整独立测试集，最后用原评估代码计算 AUC、DP@20 和逐序列指标。

## 94. 用户 · 2026-12-11T09:51:32.269Z

# Context from my IDE setup:

## Active file: output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log

## Open tabs:
- sst_samtrack-base_plus_gpu_imec16_b4_s20k.log: output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log
- base_plus_gpu_imec16_b4.yaml: experiments/sst_samtrack/base_plus_gpu_imec16_b4.yaml
- sst_samtrack-base_plus_gpu_imec16_b4.log: output/base_plus_gpu_imec16_b4/logs/sst_samtrack-base_plus_gpu_imec16_b4.log
- model.py: sst_samtrack/model.py
- inheritance_manifest.tsv: docs/inheritance_manifest.tsv

## My request:
当前项目，再开一个进程，监控训练但不要影响训练进程，训练完存储一个epoch权重，每个epoch权重文件都要保存，则立即测试评估一个epoch权重得到auc、dp@20等指标结果，即所有epoch权重文件都要测试评估

## 95. 助手 · 2026-12-11T09:51:52.208Z

你补充要求保存并评估 **每个 epoch**。我核对后发现，当前训练已到第 5 轮，运行中的 Trainer 只会在第 10、20、30 轮保存权重；第 1–4 轮的模型状态已无法补存。我会先让独立监控进程接管现有训练将产生的权重，并修改保存配置供后续运行使用；完整的 1–30 轮权重需要从头重跑，不能在不改动当前训练进程的条件下补齐。

## 96. 助手 · 2026-12-11T09:53:13.674Z

逐轮保存开关和新配置已加入，但它只会在新启动的训练中生效；当前运行仍按原来的第 10、20、30 轮保存。我现在先启动独立监控会话，在 GPU 1 评估当前运行实际产生的每个 checkpoint。收到你对是否从头重跑的选择后，再处理第 1–30 轮完整保存的训练。

## 97. 用户 · 2026-12-11T09:54:30.179Z

问题：当前训练已到第 5 轮，且只在第 10、20、30 轮保存权重。要获得第 1–30 轮的全部权重，必须从头重跑。你希望如何处理当前训练？
回答：保留当前训练，先评估其现有 checkpoint；完成后从头重跑 30 轮并逐轮保存评估

## 98. 助手 · 2026-12-11T09:54:54.997Z

收到。我会保留当前训练，先让监控进程评估它实际保存的第 10、20、30 轮权重。等当前训练和这三轮评估都完成后，再自动启动独立的新运行：从第 1 轮训练到第 30 轮，逐轮保存权重，并逐轮评估。若当前训练或评估失败，新运行不会自动接着启动。

## 99. 助手 · 2026-12-11T09:59:50.477Z

已启动独立评估监控，**当前训练未中断**：训练继续使用 GPU 2；监控会在 GPU 1 有足够空闲显存时，对每个完整保存且通过 SHA-256 校验的权重运行原测试入口，生成 AUC、DP@20、OP50、OP75 及逐序列结果。

当前训练已到第 5 个 epoch。它的保存规则已在启动时确定，因此监控将评估实际产生的**第 10、20、30 轮**权重；第 1–4 轮权重无法补存。按你的选择，我已排队一个**从第 1 轮重跑的独立 30 epoch 任务**，逐轮保存并评估全部 30 个权重。它会等当前训练及三次评估成功完成后启动；**目前尚未启动，也尚无正式 AUC 或 DP@20 结果**。

进度与结果见[当前评估监控日志](/data/zhouyiqing/tmp/SST-SAMTrack/output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/monitor.log)和[逐轮重跑队列日志](/data/zhouyiqing/tmp/SST-SAMTrack/output/base_plus_gpu_imec16_b4_s20k_each_epoch/queue.log)。

## 100. 用户 · 2026-12-12T02:10:54.310Z

# Context from my IDE setup:

## Active file: output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/monitor.log

## Active selection of the file:
[2026-12-11T17:53:20+08:00] watching /data/zhouyiqing/tmp/SST-SAMTrack/output/base_plus_gpu_imec16_b4_s20k/checkpoints/train/sst_samtrack/base_plus_gpu_imec16_b4_s20k (max epoch 30); test on physical GPU 1
[2026-12-11T20:41:45+08:00] epoch 10: checkpoint verified; evaluating full IMEC16 test split on physical GPU 1
[2026-12-11T21:05:11+08:00] epoch 10 PASS: AUC 27.25%, DP@20 45.71% over 35 sequences
[2026-12-12T01:34:43+08:00] epoch 20: checkpoint verified; evaluating full IMEC16 test split on physical GPU 1
[2026-12-12T01:57:09+08:00] epoch 20 PASS: AUC 26.03%, DP@20 39.79% over 35 sequences
[2026-12-12T06:25:26+08:00] epoch 30: checkpoint verified; evaluating full IMEC16 test split on physical GPU 1
[2026-12-12T06:44:57+08:00] epoch 30 PASS: AUC 26.73%, DP@20 41.00% over 35 sequences
[2026-12-12T06:44:57+08:00] training process ended; no ready checkpoints remain

## Open tabs:
- monitor.log: output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/monitor.log
- base_plus_gpu_imec16_b4.yaml: experiments/sst_samtrack/base_plus_gpu_imec16_b4.yaml
- sst_samtrack-base_plus_gpu_imec16_b4_s20k.log: output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log
- queue.log: output/base_plus_gpu_imec16_b4_s20k_each_epoch/queue.log
- sst_samtrack-base_plus_gpu_imec16_b4.log: output/base_plus_gpu_imec16_b4/logs/sst_samtrack-base_plus_gpu_imec16_b4.log

## My request:
# SST-SAMTrack v0.3 正式模型改造与科研工程实施任务

请完整、逐章节阅读当前工作区内的：

`SST-SAMTrack_Codex_Prompt_v0.3.md`

该文件是本次模型改造的完整技术设计规范、源码继承规范、工程实施任务书及实验验证要求。

此前v0.2任务书中与新版模型结构存在冲突的部分，以v0.3文件为准。原高光谱跟踪外围工程继承原则、训练测试协议及保密要求继续有效。

## 一、当前实际项目

项目名称：

**SST-SAMTrack: Spectral–Spatial–Temporal Adaptation of Segment Anything Model for Hyperspectral Object Tracking**

GitHub私有仓库：

[https://github.com/zhouyiqingzyq-web/SST-SAMTrack](https://github.com/zhouyiqingzyq-web/SST-SAMTrack)

当前服务器工程目录：

`/data/zhouyiqing/tmp/SST-SAMTrack`

全部训练、测试、模型验证及评估统一使用：

`SSTtrack_newenv`

Python解释器：

`/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`

## 二、当前真实实验依据

v0.2已完成真实GPU训练及IMEC16的35个测试序列评估：

| Epoch | AUC    | DP@20  |
| ----- | ------ | ------ |
| 10    | 27.25% | 45.71% |
| 20    | 26.03% | 39.79% |
| 30    | 26.73% | 41.00% |

当前模型整体跟踪精度较低，且增加训练轮数未产生持续性能提升。

完整保留v0.2的源码、配置、checkpoint、训练日志及测试结果。

不要覆盖原模型及已有实验成果。

建立独立v0.3模型分支及配置。

## 三、v0.3核心模型调整

不再以SAM2.1作为唯一核心跟踪主干。

正式调整为：

**HiViT跟踪主干主导 + DaSSP-Net/ViPT全波段空谱提示 + SAM2.1辅助空间先验 + SCTM-Query隐式跨帧关联。**

重点继承CSSTrack/AQATrack真实跟踪版HiViT及其预训练权重。

保留HiViT内部Template–Search联合Token编码和目标判别机制。

通过共享HiViT处理多个伪彩色波段组。

参考DaSSP-Net真实源码，将经过HiViT的各组深层伪彩色跟踪特征与原生全波段光谱特征进行适配、融合、互补及深层Prompt注入。

将SAM2.1调整为辅助空间先验编码器，由跟踪特征主动查询和吸收基础模型空间知识。

不引入三个完整Backbone，不简单拼接多个主干特征。

## 四、三个核心模块

严格按照v0.3完整任务书实现：

1. TCSA：Target-Conditioned Spectral Adaptation。
2. BSSI：Bidirectional Spectral–Spatial Interaction。
3. SCTM：Spectral-Conditioned Temporal Modeling。

TCSA负责目标条件化多组伪彩色表示、原生全波段3D Patch编码及SAM输入适配。

BSSI负责DaSSP风格光谱Prompt、真正的双向空谱交互、SAM空间先验深层注入及多组互补融合。

SCTM采用模板条件化目标Query，优先取消对初步预测框的依赖，进行多Search隐式帧间特征学习。

保留原Center Head，优先采用与原HiViT/AQATrack兼容的512维输入契约。

不依赖额外Mask GT，不引入人工可靠性门限和复杂记忆状态机。

## 五、源码级继承及工程对齐

实际深入阅读CSSTrack、AQATrack、DaSSP-Net、ViPT、SSTtrack、SAM2.1真实源码及checkpoint结构。

重点理解真实类、函数、参数、模块调用、张量维度、数据流、权重加载和训练测试接口。

除了模型整体结构、内部模块及模型内部数据流之外，其余共性工程继续严格对标CSSTrack、DaSSP-Net、SSTtrack。

保留原Dataset、Sampler、Processing、DataLoader、围绕GT的扰动裁剪、多Search联合训练、Actor、Trainer、日志、权重保存、测试时围绕上一帧预测框裁剪、Hann Window、坐标回映及原指标计算。

训练保持1 Template + 4 Search。

不强制连续帧采样，不强制真实帧号排序，不强制训练阶段逐帧递归。

测试严格在线因果，仅使用首帧GT及已处理历史信息。

不重新建立一套独立正式训练测试框架。

## 六、预训练权重及冻结策略

实际审计并利用：

- AQATrack.pth.tar或实际对应AQATrack权重。
- Vipt.pth.tar或实际对应ViPT权重。
- SAM2.1官方基础模型预训练权重。

优先完整加载兼容HiViT跟踪主干及Center Head参数。

SAM2.1加载对应Hiera和FPN权重。

ViPT只迁移结构及语义真实兼容的Prompt和Adapter参数。

不得强制加载不兼容权重，不为了权重迁移而引入不必要的完整网络。

默认冻结HiViT及SAM2.1原主干，训练全部新增空谱时模块及Center Head。

实际检查Optimizer参数分组、梯度传播和参数更新。

## 七、分阶段实现及GPU验证

按照完整任务书中的P0—P9开发阶段及V0—V6实验矩阵执行。

先验证原跟踪HiViT与Center Head，再依次验证多组光谱特征、DaSSP式全波段Prompt、SAM2先验和SCTM-Query。

在SSTtrack_newenv中真实完成：

- 源码与checkpoint审计。
- 原主干数值一致性检查。
- 真实数据及张量契约检查。
- 4 Search GPU联合前反传。
- 冻结与可训练参数实际更新检查。
- GPU显存及吞吐量测试。
- 100步真实样本过拟合。
- 200样本GPU Pilot。
- Checkpoint恢复及继续训练。
- 正式GPU训练。
- 正式GPU在线测试及指标计算。

不要只输出概念分析、伪代码、目录或建议。

在满足必要验证条件后，实际启动训练实验。

## 八、实验公平性

保留v0.2真实低精度结果作为基础对照。

核查原CSSTrack和DaSSP-Net在相同数据协议下的实际表现。

排查数据解码、归一化、权重加载、预测头、坐标映射、训练测试差异及历史特征污染等问题。

不能仅凭当前三次测试结果认定SAM2.1是唯一失败原因。

后续结构和超参数选择应基于训练集内部独立验证划分，不反复使用最终测试集进行调参。

所有模型消融应进行对应训练，不使用推理时简单删除模块替代正式消融。

## 九、最终交付

完成可独立配置、训练、测试和复现的SST-SAMTrack v0.3实际源码。

更新模型架构、张量契约、源码继承、预训练权重、参数冻结、工程验证和实验报告。

提供真实可执行的训练、续训、测试及评价命令。

报告真实训练状态、GPU记录、checkpoint路径和测试结果。

严格区分PASS、FAIL、BLOCKED、NOT RUN、RUNNING及COMPLETED。

禁止伪造任何实验、梯度、权重加载、训练日志或测试指标。

严格保密，不向外部上传未公开源码、模型、数据、权重、论文及实验结果。

现在开始在已有v0.2工程基础上，按照完整v0.3任务书进行真实源码修改、模型实现及GPU验证，不再重复总体方案分析。

## 101. 助手 · 2026-12-12T02:11:02.149Z

我会先逐章读取 v0.3 任务书，并核对 v0.2 训练、评估和逐轮重跑队列的实时状态。随后在独立配置和源码路径下开展 v0.3 实现与验证，保留现有权重和实验记录。

## 102. 助手 · 2026-12-12T02:11:33.826Z

v0.2 的 30 epoch 训练及第 10/20/30 轮评估已完成；此前约定的“逐轮保存并评估”重跑也已自动启动，当前已有第 1–7 轮权重。我会让它继续运行。v0.3 先推进 P0/P1：核对 HiViT 与 AQATrack 权重的真实契约，建立隔离的模型入口，并在原数据和训练接口上做单组跟踪验证。

## 103. 助手 · 2026-12-12T02:12:06.859Z

## 当前进度

- 已阅读 `SST-SAMTrack_Codex_Prompt_v0.3.md` 的主要章节；**v0.3 尚未创建或修改源码**。继续前请补读第 461–484 行，并按任务书核对现有文档与代码。
- v0.2 的 30 epoch 训练已完成。35 条 IMEC16 测试序列的结果：epoch 10 AUC 27.25%、DP@20 45.71%；epoch 20 为 26.03%、39.79%；epoch 30 为 26.73%、41.00%。原权重、日志和结果必须保留。
- 用户此前授权的 v0.2 **逐轮保存、逐轮评估重跑已自动启动**：`output/base_plus_gpu_imec16_b4_s20k_each_epoch/` 在本轮核查时已有 epoch 1–7 权重。不要中断、覆盖或混用它与 v0.3 实验。
- 本轮只做了源码与状态读取。工作区 `.git` 是空目录，当前无法在此创建真实 Git 分支；可用独立 `sst_samtrack_v03/` 包、配置和输出目录隔离，并如实记录 Git 状态。

## v0.3 核心约束

以 **AQATrack/CSSTrack 跟踪版 HiViT** 主导，保留其模板与搜索联合 token 编码；加入目标条件化多组伪彩色与原生全波段 3D 编码、DaSSP 式双向 Prompt、辅助 SAM2.1 空间先验、无需初步框的 SCTM-Query。复用原 Center Head、1 Template + 4 Search、Actor/Trainer/Tracker/评估协议。统一使用 `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`。训练选择应基于训练集内部验证划分，避免继续用 35 条最终测试序列调参。

## 已确认的源码事实

- 已继承的 `lib/models/csstrack/base_backbone.py` 中，`BaseBackbone.forward_features` 分别执行模板/搜索 patch 与 stem，添加各自位置编码，经 `combine_tokens` 后运行主 blocks，再 `recover_tokens` 和 `norm_`。这是 P1 parity 的直接参照。
- `lib/models/csstrack/hivit.py` 的 `hivit_base` 使用 `embed_dim=512`、`depths=[2,2,20]`；原 `CSSTrack` 使用 `BandSelection`、共享 HiViT、时序 decoder 和 512 维融合。
- 当前 v0.2 Head 是继承的 `CenterPredictor`；Actor、训练及测试入口已接入。v0.3 应采用独立模型注册，保持 v0.2 默认行为。
- 本地 AQATrack 权重：`/data/zhouyiqing/tmp/samurai/CSSTrack_SAM2/CSSTrack-HOT2020/pretrained_models/AQATrack-ep150-full-256.pth.tar`。ViPT 权重：`/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar`。SAM2 Base Plus 路径与审计见 `docs/pretrained_weight_report.md`。
- DaSSP 源码位于 `/data/zhouyiqing/tmp/Qwen-DasspNet/upstream/DaSSP-Net/`；CSSTrack 参考源码位于 `/data/zhouyiqing/tmp/samurai/CSSTrack_SAM2/CSSTrack-HOT2020/`。

## 接下来的实际工作

1. 完成 v0.3 任务书及 README、架构、张量契约、源码与权重、GPU 报告的阅读；核实逐轮重跑进程和 GPU 状态。
2. 审计 AQATrack checkpoint 的 **HiViT 与完整 512 维 Head** 参数名、形状、语义和来源；对照原 `hivit_base` 实际实例，记录覆盖率及拒绝项。
3. 在独立 v0.3 包中先实现 **V1 单组 HiViT 跟踪链路**，做关闭新模块时与原 HiViT 的数值一致性、真实数据四 Search 前反传、Head 和权重加载检查。通过 P1 后再逐步实现 TCSA、BSSI、SAM prior 和 SCTM-Query。
4. 保持 v0.2 训练与逐轮评估运行；v0.3 GPU 验证需依据实时空闲资源安排，不能占用正在训练的 GPU 2 或宣称未运行的结果。

## 104. 助手 · 2026-12-12T02:12:10.926Z

我会先核对 v0.3 任务书的剩余章节、现有训练进程和源码接口，然后从独立的 v0.3 实现开始。现有 v0.2 权重、日志及逐轮重跑会保持原样。

## 105. 助手 · 2026-12-12T02:12:29.608Z

已确认原 HiViT 的关键路径是模板与搜索先经各自 patch/stem，再合并 token 进入主 blocks；现有 v0.2 主模型不会改动。当前命令沙箱仍看不到 `/dev/nvidia*`，这只能说明此执行环境无法直接用 GPU，不能据此判断服务器驱动状态。

## 106. 助手 · 2026-12-12T02:13:04.738Z

接下来先完成 P1 的可运行部分：独立 HiViT 跟踪包装、AQATrack 主干与 512 维 Center Head 的逐键迁移，以及禁用新模块时的原源码数值一致性检查。这样能先验证新结构最关键的预训练跟踪路径。

## 107. 助手 · 2026-12-12T02:15:10.154Z

AQATrack 的实际 checkpoint 已核对：HiViT 303/303、Center Head 90/90 个目标 state 项均可按原结构加载；共 393 项、70,660,689 个参数值。包装后的单组 HiViT 与原 `BaseBackbone.forward` 在相同输入和权重下最大差值为 0。下一步接入原生全波段路径和深层提示，同时保持这项 P1 对照可重复。

## 108. 助手 · 2026-12-12T02:19:05.302Z

P2/P3 的独立路径已接上并做了合成输入检查：15/16/25 有效波段的 padding 扰动不改变输出，V3 的目标分组、3D 光谱编码、正反向提示和 Head 都有有限梯度，冻结 HiViT 无梯度。这仍只是 CPU 接口验证，真实数据四 Search GPU 门槛还未通过。

## 109. 助手 · 2026-12-12T02:22:15.214Z

V4/V5/V6 的单 Search 前向均已在指定环境的 CPU 中跑通；V5 还通过了在线初始化、当前帧定位后写入历史的接口检查。现在把 v0.3 注册到现有 Actor、Trainer、checkpoint 和 Evaluation Runner 的入口，避免独立复制训练测试框架。

## 110. 助手 · 2026-12-12T02:24:00.301Z

已在批准的沙箱外只读查询到服务器 4 张 RTX 4090；当前 GPU 2 正在高负载运行，GPU 1 约有 16.5 GiB 空闲。我会用 GPU 1 的独立 `output/v03_v1_gpu_smoke` 路径执行原训练入口的一轮小样本检查，不触碰 v0.2 逐轮训练目录。

## 111. 助手 · 2026-12-12T02:25:18.616Z

v0.3 V1 已通过原 `tracking/train.py → Actor → LTRTrainer` 的真实 GPU 1、1 Template + 4 Search 单步：Loss 7.75249、IoU 0.18428，并保存了独立的完整 checkpoint。第一次启动遇到 `torch` 局部导入导致的入口错误，已修复后重跑成功；这些数值只是单步诊断，不能视为模型性能。

## 112. 助手 · 2026-12-12T02:28:14.517Z

完整模块的真实 IMEC16 单步梯度检查已通过（GPU 1，4 Search，当前显式为 G=1）：TCSA、BSSI、SAM 注入、SCTM-Query、Head 均有有限梯度和参数更新；HiViT 与 SAM 冻结参数保持不变，峰值分配显存约 2.54 GB。接下来用 G=2 再核对多组联合路径。

## 113. 助手 · 2026-12-12T02:31:00.319Z

G=2 的完整 V6 真实四 Search 单步也已通过：Loss 3.17133，五个核心组件均有有限梯度和更新，冻结 HiViT/SAM 不变，峰值分配显存约 3.89 GB。接下来沿已接入的原 Actor/Trainer 运行固定真实样本 100 步过拟合，再做 200 样本 Pilot 和恢复验证。

## 114. 助手 · 2026-12-12T02:32:14.249Z

已从 IMEC16 原训练目录建立独立的内部验证划分：35 条训练序列、5 条验证序列，均以只读软链接指向原数据；原 train/test 目录未改。还发现原 train/test 有 10 个同名序列，首末帧文件哈希不同，但完整跨划分重复帧审计尚未完成，因此不会把“同名”直接判成泄漏或无泄漏。100 步过拟合正在运行。

## 115. 助手 · 2026-12-12T02:34:19.556Z

固定真实样本 100 步过拟合已通过：Loss 8.00059→0.50829、IoU 0.12507→0.84687，100 次更新且五个模块最终仍有有限梯度。200 样本 Pilot 也已完成 200 次更新并保存 checkpoint；首末随机 batch 的 Loss 分别为 5.97263、6.35144，不能据此称为收敛。现在验证完整恢复后再执行一次真实 GPU 更新。

## 116. 助手 · 2026-12-12T02:39:44.770Z

B=2、G=2、4 Search 的真实 GPU 单步也通过，峰值分配约 7.43 GB。SCTM-Query 的确定性检查确认了 T=1/2/4、Search 置换等变、跨样本隔离，以及其他 Search 对当前预测存在实际梯度影响。内部五序列在线验证仍在 GPU 0 运行；我将根据 GPU 1 的实时余量检查 B=4 可行性。

## 117. 助手 · 2026-12-12T02:42:40.490Z

Pilot checkpoint 的严格恢复已通过：epoch 1、global_step 200、优化器五组 step=200 和调度器状态恢复后，又完成一次真实 GPU 更新到 step 201。原在线 Runner 在内部 5 条验证序列上完成并经原指标工具计算，Pilot 的 AUC 17.33%、DP@20 24.76%；这是仅训练 200 样本的工程诊断，不是正式结果。真实序列的未来帧替换检查也通过。当前正在做 train/test 全部 HSI 帧的精确文件哈希重叠审计。

## 118. 助手 · 2026-12-12T02:45:10.212Z

关键验证已完成到可启动首个正式对照的程度：V6 G=2 在 B=1/2/4 均完成真实四 Search 反传，100 步过拟合、200 样本 Pilot、续训和内部验证在线链路通过。全量 SHA-256 扫描覆盖 12,839 个原 train HSI 文件和 16,574 个 test 文件，未发现字节相同的跨划分文件。现在以内部 35/5 序列划分启动 V1 的独立 30 epoch 正式训练；V6 正式训练会在 V1 对照与后续检查后推进。

## 119. 助手 · 2026-12-12T02:46:24.590Z

V1 的 30 epoch 正式对照训练已在独立 tmux 会话启动，并确认原 Trainer 持续产生正常 GPU 迭代日志：当前已到 epoch 1 的 250/5000，四 Search，Batch 4。训练输出为 `output/v03_v1_imec16`；另一独立进程已开始监控其 checkpoint，计划在 GPU 0 对内部 5 条验证序列逐轮评估。训练仍处于 **RUNNING**，尚无 V1 epoch 权重或正式指标。

## 120. 助手 · 2026-12-12T02:50:44.567Z

在准备后续多组正式训练时，我检查了 Pilot checkpoint 的实际分组权重，发现两组几乎完全重合（余弦相似度约 0.99999988，三个通道的熵也接近 16 波段均匀分布）。这会削弱 V2–V6 的多组设计。我会在不改变 V1 结构或其运行进程的前提下，给可学习分组加入按有效波段位置初始化的平滑中心，并重新跑受影响的 V6 门槛；旧 Pilot 结果保留为修复前诊断。

## 121. 助手 · 2026-12-12T02:53:25.993Z

我会先核对 v0.3 任务书、当前源码和正在运行的实验，再沿已有实现继续开发。现有 v0.2 结果与运行中的进程会保留。

## 122. 助手 · 2026-12-12T02:53:51.013Z

现有 v0.3 已有独立模型、配置和 GPU 门槛记录；V1 正式训练也已启动。我接下来会核实多组光谱分组修复后的结果，以及 V1 训练和验证的当前状态，再决定下一步实验。

## 123. 助手 · 2026-12-12T02:56:44.601Z

实测确认了分组问题：旧 Pilot 的两组权重余弦相似度为 0.99999976；平滑中心初始化后的 100 步诊断 checkpoint 为 0.15060。新配置仍使用同一套可学习投影，且真实样本过拟合检查通过。我会补上分组中心的梯度检查，并把这次修复与旧结果的关系写入报告。

## 124. 助手 · 2026-12-12T03:00:46.612Z

V2、V3、V5 已分别通过原 Trainer 的真实四 Search 单步 GPU 回归。清理后，这些模式只构建实际使用的 TCSA 子分支；V6 的完整分支保持不变。V1 已进入第 2 轮，内部验证监控正在评估第 1 轮 checkpoint。接下来运行修复后的 200 样本 Pilot 和恢复训练检查。

## 125. 助手 · 2026-12-12T03:02:15.363Z

V1 第 1 轮的五序列内部验证已完成：AUC 14.12%、DP@20 20.11%。这是训练内部划分，不能与 v0.2 的 35 序列最终测试直接比较。V1 仍在训练；修复后的 V6 Pilot 已完成约一半样本，损失和 IoU 目前有限。

## 126. 助手 · 2026-12-12T03:07:38.639Z

我还发现一个影响预训练主干对齐的输入差异：原 CSSTrack 在 HiViT 前使用三通道均值和标准差归一化，当前 v0.3 伪彩色输入直接进入 HiViT。现有 V1 训练会保留原样。我会把归一化做成写入模型配置的开关，先做独立 GPU 回归，再决定是否用于新的正式实验。

## 127. 助手 · 2026-12-12T03:12:49.219Z

归一化开关已用真实 GPU 单步验证：V1 和完整 V6 都能前反传，新增分组中心仍有有限非零梯度。旧 V1 checkpoint 在旧配置下严格加载成功，推理继续使用原输入行为。为按原 HiViT 预训练输入协议做对照，我已准备独立的 V1 归一化配置；磁盘只剩约 38 GB，新对照只保存第 10、20、30 轮，并在相同内部验证集上评估。

## 128. 助手 · 2026-12-12T03:13:59.517Z

独立的归一化 V1 对照已在 GPU 1 启动并持续产生原 Trainer 迭代日志；原 V1 仍运行。前 50 步的运行均值分别为归一化版 Loss 1.893、IoU 0.622，原版 Loss 3.434、IoU 0.382；这只是早期训练现象，是否改善跟踪仍以相同五序列内部验证为准。新对照的评估监控在 GPU 3。

## 129. 助手 · 2026-12-12T03:20:46.794Z

归一化 V6 已通过 100 步固定真实样本检查（Loss 3.268→0.315，IoU 0.310→0.922）、200 样本 Pilot，以及 checkpoint 完整恢复后再更新一步。下一步用这份诊断 checkpoint 在五序列内部验证集跑在线 GPU 跟踪，检查归一化后的推理链路；该指标只作工程诊断。

## 130. 助手 · 2026-12-12T03:23:31.915Z

归一化 V6 Pilot 的在线评估已通过原 Runner 处理完前四个内部验证序列，正在跟踪最后一个序列。当前没有评估指标；待全部结果文件生成后，我会用继承的指标代码核算 AUC 和 DP@20，并确认结果数量与序列帧数一致。

## 131. 用户 · 2026-12-12T03:27:03.139Z

# Context from my IDE setup:

## Active file: output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/monitor.log

## Open tabs:
- monitor.log: output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/monitor.log
- base_plus_gpu_imec16_b4.yaml: experiments/sst_samtrack/base_plus_gpu_imec16_b4.yaml
- sst_samtrack-base_plus_gpu_imec16_b4_s20k.log: output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log
- queue.log: output/base_plus_gpu_imec16_b4_s20k_each_epoch/queue.log
- sst_samtrack-base_plus_gpu_imec16_b4.log: output/base_plus_gpu_imec16_b4/logs/sst_samtrack-base_plus_gpu_imec16_b4.log

## My request:
继续

## 132. 助手 · 2026-12-12T03:27:36.468Z

我会先检查两组正式训练、内部验证和 v0.2 逐轮任务的状态。另有一个需要先修的兼容性问题：新增分组中心参数可能使修复前的 v0.3 Pilot checkpoint 无法严格加载；我会补上按 checkpoint 内容识别旧版结构的加载逻辑，并验证新旧权重。

## 133. 助手 · 2026-12-12T03:28:15.467Z

## SST-SAMTrack v0.3 交接摘要

**当前目标**：按 `SST-SAMTrack_Codex_Prompt_v0.3.md` 完成独立 v0.3 工程与真实 GPU 实验，保留 v0.2 源码、训练进程、checkpoint 和结果。所有实验使用 `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`；正式模型继续走原 CSSTrack Trainer、Tracker 和 Evaluation Runner。不得上传私有内容，也不得把 Pilot 或内部验证指标当作最终测试结果。

### 已完成

- 独立 `sst_samtrack_v03/` 已实现 HiViT 主干、TCSA、BSSI、SAM 辅助先验、SCTM-Query 和 V1–V6 配置。早先已通过 HiViT 原源码数值一致性、四 Search GPU 梯度、100 步过拟合、200 样本 Pilot、checkpoint 续训及在线因果检查。
- 发现旧 V6 Pilot 两组光谱投影几乎重合。在 [spectral.py](/data/zhouyiqing/tmp/SST-SAMTrack/sst_samtrack_v03/spectral.py) 加入按有效波段位置初始化的可学习平滑中心。同一真实处理样本的组间余弦相似度由旧 checkpoint 的 **0.99999976** 变为修复后诊断 checkpoint 的 **0.150598**；证据在 `output/v03_group_projection_audit.json`。中心及条件偏移在真实 GPU 四 Search 更新中有非零梯度。
- V2 不再实例化未使用的原生光谱和 SAM 输入分支；V3/V5 不再实例化未使用的 SAM 输入分支。V2、V3、V5 各通过一次原 Trainer GPU 更新。
- 发现原 CSSTrack 对三通道 HiViT 输入做均值/标准差归一化，而初版 v0.3 没有。在 [model.py](/data/zhouyiqing/tmp/SST-SAMTrack/sst_samtrack_v03/model.py) 加入 checkpoint 配置字段 `hivit_input_norm`，默认 `False`，仅在 HiViT 前按原均值/标准差处理各伪彩色组。旧 V1 checkpoint 已在原 YAML 下严格加载成功。归一化 V1 和完整 V6 分别通过真实 GPU 单步检查。
- 归一化 V6 已通过 100 步固定真实样本过拟合（Loss **3.267648→0.314753**，IoU **0.310097→0.921787**）、200 样本 Pilot（200 更新）和完整恢复后第 201 次更新。其 Pilot epoch-2 checkpoint 经原 Evaluation Runner 在**五序列训练内部验证集**得到 AUC **45.08%**、DP@20 **67.03%**；这是工程诊断，不能作为正式模型或最终测试成绩。报告：`output/v03_v6_g2_norm_internal_val/metrics.json`。
- v0.3 原 V1 正式训练仍在运行，五序列内部验证 epoch 1/2 分别为 AUC **14.12%/24.17%**、DP@20 **20.11%/39.20%**。归一化 V1 独立 30 轮对照也已启动。其内部验证监控位于 GPU 3。两组 V1 使用同一 35-train/5-val 划分；归一化对照因磁盘空间只保存 epoch 10/20/30，因此公平比较应限定共同的 10/20/30 checkpoint。
- 修正 `tools/monitor_epoch_eval.py` 的日志标签，使其打印实际内部验证路径。旧日志中的“full IMEC16 test split”只是标签错误；`status.json.test_root` 始终指向内部 `val`。
- 文档已更新：`README.md`、`docs/v03_architecture.md`、`v03_tensor_contracts.md`、`v03_validation_report.md`、`v03_experiment_plan.md`、`v03_parameter_trainability_report.md`、`gpu_training_report.md` 及 `inheritance_manifest.tsv`。

### 最近状态与约束

- 最近检查时，原 V1 训练约在 **epoch 4/30**，归一化 V1 约在 **epoch 2/30**；原 V1 epoch 3 内部验证正在执行。应重新读日志确认，不沿用此状态作当前事实。
- v0.2 逐轮保存和评估任务仍在运行，不能干扰。磁盘最近仅剩约 **36 GB**。
- 普通 Codex 沙箱看不到 GPU；此前经正常 `require_escalated` 执行可见 RTX 4090。沙箱 `nvidia-smi` 失败不代表服务器驱动故障。
- 当前工作区 `.git` 没有有效仓库对象；`git status` / `git rev-parse` 均失败。`docs/v03_source_audit.md` 已如实记录，不能声称已建 Git 分支或已提交。
- **尚无 v0.3 最终 35 序列测试结果**；不得用该测试集选架构或超参数。

### 紧急下一步：修复旧 v0.3 checkpoint 的严格加载兼容性

刚发现新增 `group_center_logits`、`sam_center_logits`、`center_shift.*` 后，修复前的 V6 Pilot checkpoint 可能无法由当前模型 `strict=True` 加载。必须保留旧 checkpoint 可用，并保持新 checkpoint 的新结构：

1. 给 `V03Config` 增加分组投影版本字段；**新建模型默认新平滑中心版本**，旧 checkpoint 若缺字段则依据 `net` 中是否有 `tcsa.group_center_logits` 判断。
2. 旧版本 TCSA 必须使用原投影公式，且不创建新增中心参数；旧 V6 原有 native/SAM 子模块应保持原 state key 结构。新版本维持目前实现。注意新近 V2/V3/V5 smoke checkpoint 也缺此版本字段，但含中心参数，可按 state key 判断。
3. 更新所有 checkpoint 构建入口：`lib/train/train_script.py`、`lib/test/tracker/sst_samtrack.py`、`tools/verify_trainer_resume.py`、`tools/check_online_causality.py`。建议集中提供一个 `model_config_from_checkpoint(saved)`，避免各处规则分叉。
4. 用旧 V6 Pilot、修复后 V6 Pilot、归一化 V6 Pilot及旧 V1 checkpoint 分别执行**严格** `load_state_dict`；检查当前正式训练和监控不受影响。不要覆盖任何旧 checkpoint。
5. 记录兼容规则和真实验证结果，再继续正式 V2–V6 训练。正式启动前检查 GPU 余量与磁盘；V6 B4 先前峰值约 14 GB，现有并发进程可能使可用显存不足。

工作目录：`/data/zhouyiqing/tmp/SST-SAMTrack`。

## 134. 助手 · 2026-12-12T03:28:28.383Z

我会先核对当前训练进程、checkpoint 与源码状态，然后修复 v0.3 新旧 checkpoint 的严格加载兼容性并实际验证。现有训练和评估进程不会被改动。

## 135. 助手 · 2026-12-12T03:28:46.688Z

当前两组 V1 训练仍在迭代，磁盘可用空间约 36 GB。我会将兼容修复限制在 v0.3 checkpoint 构建与 TCSA 版本选择，并用已有权重做严格加载验证。

## 136. 助手 · 2026-12-12T03:31:09.905Z

旧 V6、修复后 V6、归一化 V6、旧 V1 和新 V2 权重均已在各自保存的训练配置下通过 `strict=True` 加载。首次独立验证因使用了默认 320 像素搜索配置而出现位置编码尺寸不匹配；改用 checkpoint 自带的训练配置后验证通过。接下来检查正式 V6 配置及当前 GPU、磁盘余量。

## 137. 助手 · 2026-12-12T03:34:32.876Z

已增加独立的 V6 归一化正式配置，并确认它保留 1 Template + 4 Search、20,000 样本/epoch 和原训练参数，只在第 10/20/30 轮保存。当前两组 V1 对照及 v0.2 逐轮任务仍在运行；正式 V6 将等待 V1 的共同轮次内部验证结果和足够显存。

## 138. 助手 · 2026-12-12T03:34:51.682Z

已继续推进 v0.3，保留了现有训练进程和旧权重。

- 修复了新旧 v0.3 checkpoint 的严格加载兼容性。旧 V6、修复后 V6、归一化 V6、旧 V1 和新 V2 共五份权重，均使用各自保存的训练配置通过 `strict=True` 加载；规则已接入训练续训和在线测试入口。见 [兼容性实现](/data/zhouyiqing/tmp/SST-SAMTrack/sst_samtrack_v03/config.py)及[验证记录](/data/zhouyiqing/tmp/SST-SAMTrack/docs/v03_validation_report.md)。
- 新增独立的[归一化 V6 正式配置](/data/zhouyiqing/tmp/SST-SAMTrack/experiments/sst_samtrack/v03_v6_norm_imec16.yaml)。配置解析通过，保持 4 Search、每轮 20,000 样本，并在第 10、20、30 轮保存权重；**正式训练尚未启动**。
- 最新日志显示原 V1 在第 4 轮、归一化 V1 在第 2 轮。原 V1 第 3 轮的五序列**训练内部验证**结果为 AUC 17.31%、DP@20 27.78%；这不是最终测试成绩。

当前 GPU 上已有多项训练和评估任务，磁盘剩余约 36 GB。V6 正式运行将依据两组 V1 在共同的第 10/20/30 轮内部验证结果及届时的显存余量启动；本次没有干扰正在运行的任务。

## 139. 用户 · 2026-12-12T03:38:17.781Z

# Context from my IDE setup:

## Active file: docs/v03_validation_report.md

## Open tabs:
- v03_validation_report.md: docs/v03_validation_report.md
- config.py: sst_samtrack_v03/config.py
- monitor.log: output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/monitor.log
- base_plus_gpu_imec16_b4.yaml: experiments/sst_samtrack/base_plus_gpu_imec16_b4.yaml
- sst_samtrack-base_plus_gpu_imec16_b4_s20k.log: output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log

## My request:
停止之前v02版本训练后，再GPU：2上开启当前最新的训练，并记录训练日志

## 140. 助手 · 2026-12-12T03:38:23.697Z

我会先确认 v0.2 训练及其评估监控的进程归属，再停止这组任务；随后检查 GPU 2 可用显存，用最新的 v0.3 归一化 V6 配置启动独立训练并记录命令、PID 和日志。

## 141. 助手 · 2026-12-12T03:39:22.442Z

已向确认属于 v0.2 的 Trainer 主进程发送 SIGTERM，训练入口已退出，原有 epoch 1–10 权重保留。第 10 轮评估正在 GPU 1 上收尾；我会让它完成，再确认 GPU 2 余量并启动新的 V6 训练。

## 142. 助手 · 2026-12-12T03:41:37.384Z

最新 v0.3 归一化 V6 已在物理 GPU 2 启动，并产生第 1 轮的实际 Trainer 迭代日志；当前日志到 100/5000，Loss 有限，GPU 2 显存占用约 16.5 GB、利用率 100%。我正在把停止记录、运行命令、进程号和输出位置写入工程报告。

## 143. 助手 · 2026-12-12T03:43:43.413Z

**已停止 v0.2 逐轮训练，并在物理 GPU 2 启动最新 v0.3 归一化 V6 训练。**

v0.2 Trainer 已于第 10 轮权重保存后停止；已有权重保留。第 10 轮评估在 GPU 1 上继续收尾，不占用新训练的 GPU 2。

新训练状态为 **RUNNING**：Batch 4、1 Template + 4 Search、20,000 样本/epoch，计划 30 轮。已核实 CUDA 前反传成功，原 Trainer 日志到第 1 轮 **350/5000** 次迭代，Loss 有限；GPU 2 观察到约 **16.5 GB** 显存占用和 **100%** 利用率。Trainer PID 为 `3830278`，tmux 会话为 `sst_v03_v6_norm_imec16`。

[训练日志](/data/zhouyiqing/tmp/SST-SAMTrack/output/v03_v6_norm_imec16/logs/sst_samtrack-v03_v6_norm_imec16.log)、[启动日志](/data/zhouyiqing/tmp/SST-SAMTrack/output/v03_v6_norm_imec16/launcher.log)、[运行环境记录](/data/zhouyiqing/tmp/SST-SAMTrack/output/v03_v6_norm_imec16/environment.log)和[配置快照](/data/zhouyiqing/tmp/SST-SAMTrack/output/v03_v6_norm_imec16/config_snapshot.yaml)均已保存。权重计划在第 10、20、30 轮写入 `output/v03_v6_norm_imec16/checkpoints/train/sst_samtrack/v03_v6_norm_imec16/`；**训练尚未完成，也尚无该次运行的评估结果**。

## 144. 用户 · 2026-12-12T03:59:05.841Z

# Context from my IDE setup:

## Active file: output/v03_v6_norm_imec16/logs/sst_samtrack-v03_v6_norm_imec16.log

## Open tabs:
- sst_samtrack-v03_v6_norm_imec16.log: output/v03_v6_norm_imec16/logs/sst_samtrack-v03_v6_norm_imec16.log
- v03_validation_report.md: docs/v03_validation_report.md
- config.py: sst_samtrack_v03/config.py
- monitor.log: output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/monitor.log
- base_plus_gpu_imec16_b4.yaml: experiments/sst_samtrack/base_plus_gpu_imec16_b4.yaml

## My request:
当期服务器在GPU：1上进程用户是zhouyiqing的几个进程分别是什么任务？

## 145. 助手 · 2026-12-12T03:59:14.071Z

我会只读查看 GPU 1 当前归属 `zhouyiqing` 的计算进程，并结合命令行、父进程和输出目录确认各自任务。

## 146. 助手 · 2026-12-12T04:00:05.212Z

截至 **2026-12-12 11:59**，GPU 1 上属于 `zhouyiqing` 的计算进程有 3 个：

| PID | 显存 | 任务 |
|---:|---:|---|
| 3715380 | 1,386 MiB | v0.3 **V1 原始输入对照训练**，配置 `v03_v1_imec16`；日志约在第 6 轮 2100/5000 次迭代。 |
| 3774638 | 1,348 MiB | v0.3 **V1 归一化输入对照训练**，配置 `v03_v1_norm_imec16`；日志约在第 4 轮 2150/5000 次迭代。 |
| 3825910 | 968 MiB | 已停止的 v0.2 逐轮训练所保存的**第 10 轮权重测试**，正在评估 IMEC16 测试集；其监控父进程为 `3228150`。 |

v0.2 的**训练进程已停止**，表中剩余的是它已保存权重的评估进程。GPU 1 上另有其他用户 `xufulin` 的计算进程；我没有操作这些进程。

## 147. 用户 · 2026-12-12T04:14:42.870Z

# Context from my IDE setup:

## Active file: output/v03_v6_norm_imec16/logs/sst_samtrack-v03_v6_norm_imec16.log

## Open tabs:
- sst_samtrack-v03_v6_norm_imec16.log: output/v03_v6_norm_imec16/logs/sst_samtrack-v03_v6_norm_imec16.log
- v03_validation_report.md: docs/v03_validation_report.md
- config.py: sst_samtrack_v03/config.py
- monitor.log: output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/monitor.log
- base_plus_gpu_imec16_b4.yaml: experiments/sst_samtrack/base_plus_gpu_imec16_b4.yaml

## My request:
3825910、3774638、3715380这三个进程停掉

## 148. 助手 · 2026-12-12T04:14:51.870Z

我会先再次核对这三个 PID 的归属和命令，再分别发送正常终止信号，并检查它们及各自的 DataLoader 子进程是否退出。

## 149. 助手 · 2026-12-12T04:15:38.471Z

三个目标 PID 均已退出：3825910 在操作前已自行结束，另外两个 V1 Trainer 已按要求停止；它们的训练子进程也已退出。GPU 1 当前占用降至约 6.6 GB。我会同步修正工程文档中仍写着 V1“运行中”的状态。

## 150. 助手 · 2026-12-12T04:16:36.767Z

三个指定 PID 均已退出：

- `3825910`：v0.2 第 10 轮评估，在操作前已自行完成。
- `3774638`：归一化 V1 训练，已按要求停止。
- `3715380`：原始输入 V1 训练，已按要求停止。

两个 V1 训练的 DataLoader 子进程也已退出；权重和日志保留。**GPU 2 上的 V6 训练未受影响**。停止状态已记入[验证报告](/data/zhouyiqing/tmp/SST-SAMTrack/docs/v03_validation_report.md)。

## 151. 用户 · 2026-12-12T04:17:54.506Z

# Context from my IDE setup:

## Active file: output/v03_v6_norm_imec16/logs/sst_samtrack-v03_v6_norm_imec16.log

## Open tabs:
- sst_samtrack-v03_v6_norm_imec16.log: output/v03_v6_norm_imec16/logs/sst_samtrack-v03_v6_norm_imec16.log
- v03_validation_report.md: docs/v03_validation_report.md
- config.py: sst_samtrack_v03/config.py
- monitor.log: output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/monitor.log
- base_plus_gpu_imec16_b4.yaml: experiments/sst_samtrack/base_plus_gpu_imec16_b4.yaml

## My request:
当前GPU：2用户名是zhouyiqing的两个进程分别是什么任务

## 152. 助手 · 2026-12-12T04:17:59.732Z

我会只读核对 GPU 2 当前的进程 PID、用户名、命令行和父进程，确认这两个进程各自的任务。

## 153. 助手 · 2026-12-12T04:18:24.474Z

截至 **2026-12-12 12:18**，GPU 2 上 `zhouyiqing` 的两个计算进程是：

| PID | 显存 | 任务 |
|---:|---:|---|
| `3830278` | 约 14,104 MiB | 当前 **SST-SAMTrack v0.3 归一化 V6 训练**，配置 `v03_v6_norm_imec16`；日志到第 2 轮约 1250/5000 次迭代。 |
| `3735205` | 约 2,414 MiB | 独立的 **HOT2023 QwenHSTrack 第 19 轮权重评估**，由 `tools.watch_checkpoints` 启动。 |

GPU 2 当时总占用约 16.5 GB，利用率 100%。

## 154. 用户 · 2026-12-12T04:20:52.445Z

# Context from my IDE setup:

## Active file: output/v03_v6_norm_imec16/logs/sst_samtrack-v03_v6_norm_imec16.log

## Open tabs:
- sst_samtrack-v03_v6_norm_imec16.log: output/v03_v6_norm_imec16/logs/sst_samtrack-v03_v6_norm_imec16.log
- sst_samtrack-base_plus_gpu_imec16_b4_s20k.log: output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log
- v03_validation_report.md: docs/v03_validation_report.md
- config.py: sst_samtrack_v03/config.py
- monitor.log: output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/monitor.log

## My request:
将当前项目全部的修改内容还有上述的问答内容全部上传同步至[https://github.com/zhouyiqingzyq-web/SST-SAMTrack](https://github.com/zhouyiqingzyq-web/SST-SAMTrack)仓库中

## 155. 助手 · 2026-12-12T04:21:04.807Z

我会先核对当前目录的 Git 状态、目标仓库和待上传文件范围，再整理本次会话的问答记录。上传前会检查数据、权重、日志及凭据，避免把未公开科研资产或密钥误推送出去。

## 156. 助手 · 2026-12-12T04:21:34.969Z

当前工作目录不是有效 Git 仓库，且现有对话记录只收录到较早的一次上传请求。我会先确认私有远端可访问，再在独立临时检出中准备源码和完整可取得的问答记录；现有训练目录不会移动或覆盖。

## 157. 助手 · 2026-12-12T04:26:38.796Z

远端访问检查结果：服务器没有可用的 GitHub HTTPS/SSH 凭据，已连接的 GitHub 应用也看不到该私有仓库，因此目前无法推送。我已从本地会话日志重新生成问答记录，并正在制作不含数据集、模型权重及活跃训练输出的源码快照，待仓库访问开通后即可比对并提交。

## 158. 用户 · 2026-12-12T04:26:40.884Z

问题：当前服务器的 Git、SSH 均未认证，已连接的 GitHub 应用也看不到该私有仓库。请为 `zhouyiqingzyq-web/SST-SAMTrack` 开通哪种访问方式，以便我完成推送？
回答：给 GitHub 应用授权该仓库

## 159. 助手 · 2026-12-12T04:27:24.926Z

我会先核实 GitHub 应用现在是否能访问目标仓库、仓库是否为私有，以及可用的写入方式；同时检查本地待同步文件，继续排除训练权重和数据。

## 160. 助手 · 2026-12-12T04:27:40.452Z

刚才重新检查后，GitHub 应用仍看不到该仓库：仓库列表为空，直接读取返回 404。授权尚未在当前连接生效。我会先完成本地同步清单和问答记录，确保权限生效后可以安全上传。

## 161. 助手 · 2026-12-12T04:29:43.914Z

本地问答记录和同步清单已更新，源码凭据扫描未发现明显密钥；再次检查时，GitHub 应用的目标仓库列表仍为空。当前需要在 GitHub 应用的仓库授权设置中选中 `zhouyiqingzyq-web/SST-SAMTrack` 并授予写入权限，授权生效后我才能核对私有状态和远端历史并提交。

## 162. 助手 · 2026-12-12T04:29:53.522Z

**同步暂时受阻，尚未上传。** GitHub 应用目前仍看不到 `zhouyiqingzyq-web/SST-SAMTrack`：仓库列表为空，直接读取返回 404。

我已更新[问答记录](/data/zhouyiqing/tmp/SST-SAMTrack/docs/conversation_transcript.md)和[同步清单](/data/zhouyiqing/tmp/SST-SAMTrack/docs/upload_manifest.md)。待同步源码及文档约 264 个文件、3.6 MB；训练权重、原始数据和正在写入的训练输出已排除，现有训练未受影响。

请在 GitHub 应用的仓库授权设置中加入该**私有仓库**并授予内容写入权限，完成后回复“已授权”。届时我会先核对远端历史，再继续同步。

## 163. 用户 · 2026-12-12T04:30:05.617Z

问题：请在 GitHub 应用的仓库授权设置中，将私有仓库 `zhouyiqingzyq-web/SST-SAMTrack` 加入可访问仓库并授予内容写入权限；完成后请回复“已授权”。当前应用查询仍返回仓库列表为空和 404。
回答：[https://github.com/zhouyiqingzyq-web/SST-SAMTrack.git](https://github.com/zhouyiqingzyq-web/SST-SAMTrack.git)

## 164. 助手 · 2026-12-12T04:30:10.844Z

我会用你提供的仓库地址重新检查 GitHub 应用是否已获得访问权限；如果已可见，就核对私有状态和远端内容后继续同步。

## 165. 助手 · 2026-12-12T04:30:28.865Z

我已按你提供的地址重新检查，GitHub 应用仍返回 **404**，可访问仓库列表也为空；仓库地址本身不会授予访问权限，因此目前仍无法上传。

请到 [GitHub 已安装应用设置](https://github.com/settings/installations)，找到当前连接的 GitHub 应用，在 **Repository access** 中加入 `zhouyiqingzyq-web/SST-SAMTrack`，并确保它有 **Contents 写入权限**。完成后回复“已授权”，我会继续核对远端并同步。

## 166. 用户 · 2026-12-12T04:46:57.304Z

# Context from my IDE setup:

## Active file: output/v03_v6_norm_imec16/logs/sst_samtrack-v03_v6_norm_imec16.log

## Open tabs:
- sst_samtrack-v03_v6_norm_imec16.log: output/v03_v6_norm_imec16/logs/sst_samtrack-v03_v6_norm_imec16.log
- sst_samtrack-base_plus_gpu_imec16_b4_s20k.log: output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log
- v03_validation_report.md: docs/v03_validation_report.md
- config.py: sst_samtrack_v03/config.py
- monitor.log: output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/monitor.log

## My request:
已授权，继续

## 167. 助手 · 2026-12-12T04:47:04.739Z

我现在检查授权是否生效，以及仓库的私有状态、默认分支和现有内容。确认后会整理本地源码与问答记录，再安全提交同步。

## 168. 助手 · 2026-12-12T04:49:11.900Z

找到具体原因了：当前 GitHub 连接列出的已安装账号只有 `AlexLee006`，没有目标仓库所属的 `zhouyiqingzyq-web`。我再核对一次安装信息，确认需要调整的是账号安装范围还是仓库访问范围。

## 169. 助手 · 2026-12-12T04:49:41.727Z

已查明阻塞原因：当前 ChatGPT Codex GitHub 应用**只安装在 `AlexLee006`**，没有安装在目标仓库所属的 `zhouyiqingzyq-web`，所以仓库仍返回 404。**目前没有上传或提交。**

请通过[应用安装入口](https://github.com/apps/chatgpt-codex-connector/installations/select_target)选择 `zhouyiqingzyq-web`，并授权 `SST-SAMTrack` 仓库。完成后回复“已在 zhouyiqingzyq-web 安装”，我会重新验证并继续同步。

## 170. 用户 · 2026-12-12T05:28:25.260Z

# Context from my IDE setup:

## Active file: output/v03_v6_norm_imec16/logs/sst_samtrack-v03_v6_norm_imec16.log

## Open tabs:
- sst_samtrack-v03_v6_norm_imec16.log: output/v03_v6_norm_imec16/logs/sst_samtrack-v03_v6_norm_imec16.log
- sst_samtrack-base_plus_gpu_imec16_b4_s20k.log: output/base_plus_gpu_imec16_b4_s20k/logs/sst_samtrack-base_plus_gpu_imec16_b4_s20k.log
- v03_validation_report.md: docs/v03_validation_report.md
- config.py: sst_samtrack_v03/config.py
- monitor.log: output/base_plus_gpu_imec16_b4_s20k/epoch_eval_monitor/monitor.log

## My request:
已在 zhouyiqingzyq-web 安装

## 171. 助手 · 2026-12-12T05:28:30.080Z

我现在重新核对 GitHub 应用安装范围和目标仓库。若已可访问，我会先读取远端默认分支和文件，再同步本地源码与问答记录。

## 172. 助手 · 2026-12-12T05:28:49.050Z

授权已生效：目标仓库确认为私有仓库，当前连接具有推送权限。我已读取默认分支的现有文件，接下来会只上传新增或变更的源码、配置、文档和问答记录，保留远端已有历史。
