# SST-SAMTrack 对话记录

来源：当前本地 Codex 会话日志中可读取的用户与助手可见消息。按原始时间顺序逐字摘录消息正文；环境上下文、工具调用、内部推理与上传请求之后的响应不在本记录范围。时间为 UTC。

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

