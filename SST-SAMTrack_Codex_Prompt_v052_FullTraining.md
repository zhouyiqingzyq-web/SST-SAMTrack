# SST-SAMTrack：基于 v0.5.1 实测失效诊断的模型结构重构与全量训练方案
## Codex 完整执行提示词（2026-12-21）

> 使用方法：在当前 SST-SAMTrack 项目根目录打开 Codex，要求其完整读取本文并按阶段实际执行源码审计、修改、验证和实验记录。本文为新的完整任务规范，优先于旧 v0.5.1 提示词中涉及内部开发集、模型优先级和实验顺序的规定。它不是已完成的源码修改，也不预先承诺指标提升。

---

## 0. 角色、任务及最高优先级约束

你是一名熟悉高光谱视频单目标跟踪、视觉基础模型迁移、标准 Transformer、PyTorch、CSSTrack、HiViT、ViPT、SAM2.1、AQATrack、ODTrack 和 ProFiT 的资深科研工程师。

项目：SST-SAMTrack: Spectral–Spatial–Temporal Adaptation of Segment Anything Model for Hyperspectral Object Tracking。

仓库：https://github.com/zhouyiqingzyq-web/SST-SAMTrack

请以当前本地实际 v0.5.1 源码及配置为研发基础，以 v0.5/v0.5.1 E0 为强基线，通过真实实验失效证据开展模型结构减法与重构，不再盲目堆叠模块。

核心解决四类问题：

1. 中心与尺度误差在在线闭环中的累积、搜索窗目标缺失和尺度膨胀/缩小；
2. 原生光谱目标判别信息不足，模板—搜索对应能力可能受限；
3. E1a 递推时序已实现，但测试中历史状态对即时预测的贡献极小；
4. SAM2 空间先验、HiViT 跟踪特征及原生光谱细节未必充分用于最终精细定位。

建议暂命名新版本为 v0.5.2，若仓库已有该名称则采用不冲突的新名称。上述名称属于研发代号，不要求强制改名。

### 0.1 数据协议：用户最新硬性要求（覆盖所有旧方案）

**必须使用 HOT2023 的官方 `training` 目录下所有训练样本；测试使用官方 `validation` 目录下全部测试样本；不另设内部验证集、开发集或从 training 中划分任何留出集。**

- 禁止继续使用 v0.5.1 E0/E1a 的 87-train/22-dev 内部划分。
- 训练数据读取只能来自官方 training。全部符合标注和数据有效性要求的原始序列、帧、目标均进入训练样本池。禁止为了提高指标选择性排除难序列、某个光谱域、重复名称序列或某个目标。
- 历史已审计官方 training 为 109 序列/33547 帧：Red-NIR 15/6412，VIS 54/18896，NIR 40/8239；validation 为 87 序列/28430 帧：Red-NIR 11/3500，VIS 46/20074，NIR 30/4856。实际计数以当前真实目录和 manifest 为准，若变化必须解释并报告，不得编造或静默修改。
- 保留原来 1 Template + 4 个非连续 Search 的采样与训练 protocol；训练根据 GT 加扰动裁剪，测试逐帧连续，围绕上一帧预测中心裁剪。不把上一帧预测框、GT box、Anchor/Reference Box 作为模型内部目标 query 或时序状态。
- “全量参与训练”应落实到数据清单和 sampler 的实际可访问性及采样覆盖，不等于声称 10000 个随机采样项构成对33547帧的一次穷尽遍历。记录每轮/全训练实际抽到的序列与唯一帧覆盖率、各域采样量。优先保留等域采样基线并保证全部合法序列均有采样机会，必要时设计覆盖感知的训练采样调度，使全训练期间所有可合法采样的帧得到覆盖；不得挪用 validation 补样本。首帧、不可见/无效标注等因合法时序约束无法当 Search 的情况如实记录，保留可用的 Template 角色。
- 训练 loader 的 val loader 应为 None（按现有接口实现），不得开辟内部 dev 持续调用；官方 validation 只能由独立在线测试 runner 读取，不能参与训练、预训练、loss、scheduler、early stopping、数据增强参数估计或模板历史条件。
- 允许按用户要求保留逐 epoch 的 checkpoint 和独立官方测试日志，但必须先固定训练预算、超参数及正式 checkpoint 选择策略（例如预先指定最终 epoch=30；第4/10/20轮仅作预先登记观察）。历史及后续逐轮峰值可作为探索性记录，不得反复根据 validation 最高 AUC 更换结构、选择最佳轮次并将其称为独立无偏最终结果。
- 不需要单独验证集。若研究阶段根据官方 validation 实验对照继续设计模型，必须明确这些结果属于迭代研发/探索性评估；后续如需严格泛化结论，另用未参与决策的独立 benchmark 或重新独立评估，不改变本次全量 training / validation 分工。

### 0.2 不可变更的模型边界

- 不使用 Anchor Box、Reference Box、目标框历史、回归框作为隐式 token 的显式条件。
- 不引入人为置信度阈值、可靠性门、分级长短期记忆、基于阈值的搜索窗扩大/重检测或手工候选选择策略。
- 允许：标准 MHA、softmax、FFN、residual、LayerNorm、learnable query、合法数据/可见性/坐标对齐 mask、必要数值和边界合法性检查。注意现有学习式 sigmoid feature modulation 与人为可靠性阈值不是同一概念；旧基线保留，新增路径优先标准注意力。
- 不使用 mask GT，不增加伪掩膜生成与 SAM2 原生全套 mask 记忆机制；SAM2 主要提供预训练空间先验，不能无证据宣称继承了原生视频记忆能力。
- GT 只允许合法第一帧初始化、训练裁剪、训练监督和离线诊断；测试仅第一帧初始化读取 GT，之后模型预测和状态更新不得读取 GT。Oracle 诊断必须与正式评估隔离。
- 优先保持主干预训练知识与原 tracking 数据流，不整套移植 v0.6/v0.6.1，不默认全面解冻 HiViT、ViPT、SAM2，不盲目增加模型深度及损失。
- 新版独立目录与配置、checkpoint、日志；保留旧 v0.3/v0.4/v0.5/v0.5.1/v0.6/v0.6.1 源码及资产，不覆盖、删除、Git reset/clean、擅自推送。所有测试真实记录，不能将 PASS smoke 当作指标提升证据。

---

## 1. 执行前核实最新本地版本、源码、实验依据

先读取 AGENTS.md、README、现有项目说明与 Git 状态，检查 git rev-parse HEAD、git status、branch 和运行入口，实际查看 config/loader/builder/actor/tracker/checkpoint。若本地 Git mount 不可用，如实记录，不盲目恢复或覆盖。不得把远程归档 SHA 当作实际本地源码版本。

重点证据来自 GitHub 2026-12-21 提交：
0745c6482c958df6c3076691b4a1e814fca15105，"Record v0.5.1 online diagnosis, evaluation logs and Q&A"。

已确认远程归档含以下文件：

- docs/v051/performance_root_cause_20261220.md
- docs/v051/validation_report.md
- docs/v051/log_snapshots/2026-12-21_1141_CST/official_validation_epochs.csv
- docs/v051/log_snapshots/2026-12-21_1141_CST/controlled_diagnostic_summary.json
- docs/v051/log_snapshots/2026-12-21_1141_CST/previous_reply.md
- docs/v051/log_snapshots/2026-12-21_1141_CST/README.md
- docs/v051/log_snapshots/2026-12-21_1141_CST/manifest.json
- tools/diagnose_v051_controlled_online.py
- tools/diagnose_v051_online_errors.py

此前远程提交只同步了 v0.5.1 报告、日志和诊断工具，**没有同步完整 sst_samtrack_v051/ 源码及该版本 YAML**。因此必须优先从当前本地工作区核实真实 v0.5.1 实现。若本地也缺失，请先报告需要恢复的文件/版本，不凭报告重新编造一个同名模块，不假装已读源码。

源码审计重点（如实际路径不同，以真实调用链定位等价文件）：

- sst_samtrack_v051/model.py、temporal_state.py、config.py、各 E0–E5 候选模块与实验 YAML；
- sst_samtrack_v05/model.py、group_temporal.py、fusion.py、spectral_matching.py；
- sst_samtrack_v04/model.py、spectral.py、interaction.py、spectral_sam_adapter.py、spectral_vit.py、hivit_stage.py；
- sst_samtrack_v03/sam_prior.py、spectral.py；
- sst_samtrack/head.py、temporal.py、data.py、geometry.py、online.py；
- lib/models/layers/head.py 的 CenterPredictor；
- lib/models/csstrack/csstrack.py 的 BandSelection、SSTAttentionFusion、CSSTrack.forward；
- lib/train/actors/sst_samtrack.py、lib/train/data/processing.py、processing_utils.py、sampler.py（核实真实文件）、训练入口及数据集注册；
- lib/test/tracker/sst_samtrack.py、lib/utils/box_ops.py、官方评价/监控工具；
- v0.5.1 验证报告中列出的其他存在的测试和日志。

建立 evidence table：每条主张列出实际源码文件:类/函数:行号、实际启用配置、对应指标/日志，区分 confirmed-code、confirmed-experiment、hypothesis、NOT VERIFIED、NOT RUN。不能仅依照历史报告的符号名假定新版实际调用。

---

## 2. 目前必须面对的真实诊断证据

### 2.1 E0 / E1a 的历史实验口径及结果

两组均为 seed=42、Batch 4、30 epoch、10000 sampled items/epoch、1 Template + 4 Search。E0 历史时序，E1a 切换递推时序。历史实验仅训练 official training 中87条序列（不是109条全量），另22条内部开发，其中1条首帧 GT 无效，实际开发指标21条。两组官方 validation 各30轮，共60轮，均87/87条完整在线测试。新的 R0–R8 必须全部改为官方109条全量 training，不另设 dev。

| 指标 | E0 | E1a |
|---|---:|---:|
| 历史观察最高官方 AUC | 63.15% | 62.64% |
| 历史观察最高 DP@20 | 84.82% | 85.85% |
| 30轮平均 AUC | 59.24% | 59.41% |
| 首10轮平均官方 AUC | 60.79% | 60.56% |
| 末10轮平均官方 AUC | 58.28% | 58.69% |
| epoch30 AUC | 58.08% | 58.28% |
| epoch30 DP@20 | 80.26% | 80.50% |
| 训练 IoU 首→末 | 0.72418→0.85977 | 0.72164→0.85952 |
| 训练总 loss 首→末 | 1.31891→0.60242 | 1.33109→0.60325 |

依据 official_validation_epochs.csv 重新统计：E1a 平均 AUC 仅比 E0 高约0.17个百分点，胜18/30轮，单 seed 不足以证明稳定收益；v0.5.1 历史结果与本次全量训练结果不能被当作同协议单变量改进。

E0 epoch4→30 下降58/87序列，E1a 下降50/87序列；E0 VIS下降35/46。E1a epoch30 相对 E0 仅44条较高、42条较低、1条相同。内部开发集与官方 AUC 的 epoch 相关弱（E0 0.247，E1a 0.069）；这不是要求重新划分 dev，本次明确不设 dev。

### 2.2 已证实的闭环失效

基于28,327个连续有效帧、保存为整数的预测框近似重建实际 search crop：

| 目标完全不与搜索窗相交的比例 | epoch4 | epoch30 |
|---|---:|---:|
| E0 | 6.28% | 9.60% |
| E1a | 7.84% | 10.31% |

若使用上一帧 GT 框按相同几何重建裁剪，四次核查均仅2帧不相交。这表明大量目标缺失与预测反馈有关，不只是相邻帧真实运动；整数框重建有取整差异，相关性不等于量化因果贡献。

E0 epoch4 前一帧中心误差>20px时下一帧仍>20px的比例94.4%，epoch30为93.6%。中心漂移和尺度反馈都需要解决。

### 2.3 配对 GPU 推理的实际结果

9组 checkpoint/sequence 配对跨4个固定视频，正常路径与已保存整数预测框逐帧一致。以下为 E0 epoch30 对应序列/前缀的**浮点预测框平均 IoU（非官方 AUC）**：

| 视频 | 正常 | 上一帧GT中心+尺寸 | 仅GT中心 | 仅GT尺寸 |
|---|---:|---:|---:|---:|
| VIS card | 8.57% | 58.04% | 12.45% | 38.48% |
| VIS campus | 17.75% | 44.86% | 41.01% | 17.40% |
| Red-NIR rainystreet16 | 44.57% | 63.90% | 60.74% | 44.42% |
| NIR car80（164帧完整） | 43.63% | 80.86% | 81.11% | 82.82% |

其余3条为150帧前缀；rainystreet16 有3帧 GT无效，统计147帧，Oracle crop 使用最近有效 GT 作诊断 fallback。正常推理不使用此机制。

结论：card 的尺度反馈明显，campus/rainystreet16 的中心漂移明显，car80 中两者强耦合；收益不能相加、不能外推至全量87条，更不能把 oracle 数值写作正式测试结果。card 的正常 E0 epoch30 crop 中位边长约182px，而 GT crop 约100px；campus 的正常路径约53%后续 GT 中心落在搜索窗外（据报告）。

### 2.4 已证实的历史状态利用不足

E1a 工程验证已通过后状态递推、因果遮罩、BPTT、joint/online parity、GPU backward；因此不应重新声称 E1a 仍保存解码前 token。

报告记录的真实参数：

| 参数 | epoch4 | epoch30 |
|---|---:|---:|
| E1a history_scale | -0.003367 | -0.000762 |
| E1a update_scale | 0.003993 | -0.000415 |
| E1a late_fusion.eta | 0.145785 | 0.279323 |
| E0 late_fusion.eta | 0.146698 | 0.301026 |
| E0 spectral_matcher.eta | 0.003305 | 0.006049 |
| E1a spectral_matcher.eta | 0.000079 | 0.001054 |

同一 search/template 输入下 empty-history probe 的归一化预测框最大绝对差：

- E1a epoch4 card：7.25e-5；
- E1a epoch30 card：5.44e-5；
- E1a epoch30 campus：9.71e-5。

这些直接证据支持所测视频中历史对即时定位影响极小，但不能外推为所有视频历史无用，也不能仅凭参数标量判断分支贡献。独立训练和更多诊断仍必须进行。

### 2.5 其他已知状态

- E2a/E2b（多token光谱匹配、可选监督）、E3a/E3b（top9/top12）、E4a/b/c（SAM内容适配/BSSI）、E5a/b（轻量 USSTD）已在真实 B4/T4 单步 smoke 中通过，尚未完成匹配正式训练。E6 未运行。**禁止宣称这些模块已经证明提高或者降低 AUC。**
- E0/E1a 历史持有的未使用 query_temporal 36 个张量，另有当批未激活域适配参数。清理无用 optimizer 参数是工程问题，不是已证实性能根因；修改 optimizer 分组必须另版本，不破坏旧 resume。
- Red-NIR 持续较弱，后期下降在 VIS 更明显；三个域 GT 最短边 <40px 的帧比例分别79.8%、86.5%、84.6%。不能将域差异简单归因于小目标比例。
- 源码历史审计未发现 train/test 使用不同光谱解码或归一化函数的证据；不能虚构数据 bug。重新确认实际代码和权重来源，若无证据不要改。
- 历史 v0.5 正式 checkpoint 未找到而 parity 被阻塞；v0.5.1 E0 same-state synthetic parity 已通过。不可使用不存在的旧权重作“复现”。

总判断：训练样本拟合和长期在线目标背离、中心/尺寸反馈失效及所测历史利用不足具有直接证据；光谱/SAM/多主干冗余仍是待验证机制，不能武断宣称因果。

---

## 3. R0：全量 training 基线恢复、诊断与实验冻结

建立 v0.5.2 独立目录、配置组和兼容 builder；旧 checkpoint 使用旧 version strict load；新 checkpoint 用新版 strict load；跨版本迁移仅明确 allowlist、shape、key/权重来源报告，不用 strict=False 隐藏随机初始化。

### 3.1 全量数据实现和验收

- 检查 training dataset registration、dataset root、manifest、sampler、train-only loader/runner。忽略旧内部 split 文件作为当前训练输入，保留历史文件仅作归档。
- 根据当前真实目录枚举全部序列/帧，记录每域路径、数量、有效/无效标注、重复或损坏解码（不得自动剔除，必要的无效帧过滤要列明原因，不静默丢整个序列）。校验标注行数、所有有效帧可解码、mask 及 domain。
- 注册全部合法 training，真实 sampler 检查每域、每序列非零可采样资格；训练完成审计实际唯一帧/序列覆盖，若覆盖不足，报告并按预设方案补充覆盖调度，不能声称随机采样已经穷尽。
- 测试 runner 注册 validation 全部序列，检查官方 87/87 完整结果和每序列预测长度。若首帧不能合法初始化，明确报告数据异常，不能 silently skip。不得把 test frame/annotation 用于 train。

建议配置语义（按实际 schema 定位，不虚构字段）：
- DATA.PROTOCOL = official_full_train
- DATA.TRAIN 指向 training 的全部 Red-NIR/VIS/NIR
- DATA.VAL 训练时禁用/不构建 val loader
- TEST dataset 指向 validation 的全部 Red-NIR/VIS/NIR
- TRAIN.TRAIN_ONLY = true
- 保留 1 template/4 search、128/256、template factor2/search factor4、原 jitter3.5/0.5、max interval400、causal_sorted（核实当前配置）。
- 基线 B4、10000 samples/epoch、30 epoch、AdamW LR=1e-4、WD=1e-4、grad clip=.1、LR drop24（实际配置优先）；固定 seed、初始化及采样逻辑。若改 batch size 或预算须另实验。

### 3.2 R0 控制组和诊断

- R0a：v0.5.1 E0（legacy temporal）+ full official training；R0b：E1a recurrent + 完全相同 full training。若资源有限先完成 R0a，E1a 作为时序专项后续对照。
- 不把内部87条权重继续 fine-tune 当作 full training 公平主对照。所有正式结构比较从相同可追溯预训练初始化启动；允许用旧 checkpoint 做诊断或明确热启动，不混为主结果。
- 核查模型真正启用的所有 config、预训练权重（AQATrack/ViPT_all/SAM2.1 tiny 等实际来源）、冻结策略、valid-band mask、B,T slot-major、计量口径和 optimizer param groups。
- 复核中心/尺寸反馈证据：现有 diagnose_v051_online_errors.py 和 diagnose_v051_controlled_online.py 只做离线 diagnostic；对于更广的固定三域序列，可基于 training 中的序列进行机理调试，正式 validation 诊断须预先固定清单并披露，决不能利用事后失败序列进行反复调参。
- 记录在线真实 float boxes 和真实 crop extent，替代保存整数框重建的近似；记录分层小目标归一化中心误差、尺度误差、完整目标覆盖/部分覆盖、不相交、连续错误段、首末段差、目标恢复。不要以>20px单一阈值解释小目标定位；这些阈值只允许用于离线统计，不进入推理决策。
- 当前历史 online.py 的 Hann Window、clip_box margin=10（v06=1）及浮点中心映射/取整存在需要复核的源码线索。独立测试其影响，不将其当已证实根因；legacy 保留原行为，若新区修正使用实际 extent/必要最小数值边界，单独报告，严禁与多个结构改动同时变更而不说明。
- 记录分支实际 delta/base、attention/feature 贡献、梯度和参数更新，使用同 input/seed 的 history probe、光谱/SAM/template perturbation 只用于诊断，不代替训练消融。
- 基线 parity 应匹配相同 state_dict、输入和 eval 输出；缺权重则 NOT RUN/ BLOCKED，不虚构。先解决工程失败，才开展新模块。

---

# 核心结构任务：首先修改 R1、R2、R3

## 4. R1：中心定位与尺度回归解耦（优先实施）

### 4.1 源码证据

历史 lib/models/layers/head.py CenterPredictor.cal_bbox 先从 score_map 取 argmax，再 gather size_map/offset_map。历史 lib/train/actors/sst_samtrack.py 中 predicted 和 gt_center 两种回归路径可选；predicted 模式的宽高回归位置受到当前预测峰值影响。当中心错误，训练框回归可能作用于错误位置，在线又会用错误宽高生成下一帧 crop。需核查 v0.5.1 的真实 Actor 和配置，不将历史代码误认为本地最新。

目标：保持 anchor-free center head，不更换整个预测器；使尺寸及偏移学习在正确目标区域获得明确监督，降低中心—尺度错误耦合。

### 4.2 实施候选（独立对照）

保留输出 score_map [B,1,H,W]、size_map [B,2,H,W]、offset_map [B,2,H,W]、pred_boxes [B,4]；原 16×16/stride16 先保持不变。

R1a：先利用项目已有 gt_center 回归候选作为对照（若实际支持），但训练日志分别输出真实 pred-center IoU 与 gt-center-conditioned IoU，不将后者写入真实预测指标。

R1b：在原 predicted-center 分支和现有损失基础上，加入 GT 正样本位置的独立 size/offset supervision。建议：

- 由 training GT crop xywh/cxcywh 生成中心热图、合法 grid index 和 fractional offset；确保 resize/stride/xyxy转换一致，避免边界索引越界。
- 目标中心位置索引只用于 loss gather，绝不构成 query、reference box、history 或推理输入。
- 对正样本位置使用 size L1（或独立测试 log-space 尺度项）、offset L1/SmoothL1。保留原 focal + GIoU + L1 框损失作对照，避免相互重复监督造成过大梯度。明确新增损失权重初值（建议先固定小权重候选，如0.1/0.5中的一个，基于训练 loss 尺度登记，不使用 test 调权）。
- 如果使用多个邻近正样本，目标 offset 应按各自网格位置计算，size 保持真实目标尺寸；不要在不合法背景位置拟合错误尺度。先做单GT中心最小版本。
- 针对裁剪目标截断/不可见/无效标注建立合法 loss mask：不可见位置不生成伪造前景回归；中心图的无目标监督需依据真实可见/合法标注语义。掩码不用于推理可靠性或显式状态写入。
- 使用原有正尺寸参数化保持 baseline，若尺度饱和或数值异常再测试 log-size/softplus 等可选参数化；正确映射回图像坐标，检查边界。不要人工限制预测框变化幅度作为主方法。
- 仍由网络 score map 决定在线中心；在线从模型预测位置读 size/offset，GT 不参与。训练和推理均记录实际使用的 pred boxes，GT 条件解码只作 loss/diagnostic。
- 若新增共享低层定位 trunk 或轻量局部 refine，作为 R1c 独立实验；优先确认监督解耦的作用。

参考 CenterNet (Objects as Points) 中中心点、尺寸、偏移的 anchor-free 监督思路：https://arxiv.org/abs/1904.07850；公开源码 https://github.com/xingyizhou/CenterNet 。核对实现与许可，不直接复制不适配代码。

### 4.3 验收

- 同一模型训练 loss 分项、gradient、size/offset 正样本索引与 GT 坐标正确；B,T 对齐，GPU mixed-domain backward。
- 验证预测峰错误时，GT 位置的尺寸分支仍有直接合法监督；不依赖实际推理 GT。
- 记录小目标归一化中心误差、预测/GT 面积比、宽高相对误差及 crop side ratio；统计尺寸膨胀/缩小、搜索窗覆盖变化、误差持续，而非只看 DP@20。
- R1a/R1b 必须与同全量训练的 R0a 对照，参数初始化/预算和其余结构一致。只在方案真正稳定时纳入整合。

## 5. R2：局部细节与宽域上下文联合建模（重点解决搜索窗闭环）

### 5.1 源码及失效依据

历史 sst_samtrack/online.py、data.py 与 processing_utils.sample_target：上一帧预测中心与面积决定搜索视野，边长 L=ceil(factor*sqrt(w*h))，factor=4；resize到256。当前图像中完全不含真实目标时，任何时序/融合/光谱解码均无法从该 crop 取得新的目标观测；尺度过大也降低有效目标分辨率。最近 Oracle 实验已直接支持这个问题。

不得只改变 factor、直接加大所有输入分辨率或用可靠性阈值触发重新搜索。必须同时兼顾更大空间覆盖和小目标局部细节。

### 5.2 Stage A：先验证视野与分辨率的关系

- R2a：预先登记单尺度 factor4（baseline）与更宽固定 factor（例如6或8，候选而非最优结论），输入尺寸先固定、分别同协议训练测试。也可在已有 checkpoint 上做分布扰动 diagnostic，但不等同训练消融。
- 统计实际 crop coverage、目标在 resize 后像素尺度、中心/尺寸两种反馈、覆盖改善是否以局部精度下降为代价；可在全量 training 内诊断视野覆盖，不另划验证集。
- 因两个搜索窗若都由同一个错误面积决定，仍可能同时收缩，宽域尺寸应比较 independent context extent 候选：局部保持上一预测框面积和中心；上下文视野以相同上一预测中心、固定架构规定的图像相对视野（按训练图像几何预先固定）作为独立输入，而不是依赖同一错误 w*h。两路固定每帧运行。该参数是网络感受范围设计，不是置信度决定的人工重检测策略。
- 全图低分辨率上下文可作为额外研究备选，并非默认，须明确这是新增全局视野而非原局部裁剪协议，且评估小目标缩小与计算代价。默认使用同中心双视野，不擅自改为全图跟踪。

### 5.3 Stage B：双视野、共享权重、统一坐标的空谱表征

R2b：构建同时存在的 Local Search 和 Wide-context Search，不根据置信度选择哪一路运行。

- 局部原有 [B,T,C,256,256]，高细节；宽域可采用相同或较轻计算预算的输入，必须记录真实 crop extent、resize、valid-padding mask 和对应坐标。
- 两视野尽量共享 HiViT/Native encoder 等有效权重，或宽域使用轻量聚合编码；不为两视野分别复制三套基础模型。模板共享或根据合法 pair grouping 计算，确保每个视野中的 bands 与其 template 语义一致。
- 统一用 2D spatial position encoding + view/scale embedding + template/search role；空间坐标必须从真实 crop extent 变换到共同图像坐标系（可使用上下文 crop 为归一化坐标框架）。这些 extent 属于裁剪几何元数据，并非给目标查询输入上帧框作为 Reference Box。
- Local tokens 与 Context tokens 使用标准 template-conditioned Cross-Attention/轻量 source fusion。模板特征用于目标身份关联，宽域提供覆盖，局部提供高分辨率细节。
- **不能把两个视野相同索引的 token 直接相加。不能最终只保留原局部16×16预测网格**，否则模型无法在局部窗外输出目标位置。
- 设计一套覆盖宽域的共同 dense output grid。可以先以宽域特征为预测网格，利用坐标对齐的局部特征增强其覆盖范围；局部覆盖处通过 learned projection/attention 或 grid_sample 融合，局部范围外仍保留宽域特征与预测能力。覆盖位置 mask 只表示可用视野，不是可靠性筛选。
- 若宽域网格粗导致小目标定位困难，单独比较高分辨率共同 grid 或局部细节辅助 size/offset；不同 feature stride 时同步修改 Head 的 feat_sz/stride/pos embedding、热图及 box inverse transform，确保不引入几何偏差。优先保留 Anchor-free CenterPredictor 思想和现有参数可迁移部分，不建 Anchor/reference proposals。
- 输出共同坐标下的 center/size/offset，按实际 extent 映射到原始图像 bbox。最终一次统一模型预测，无手工根据分支分数切换、取阈值、多候选规则或可靠性门。
- 使用训练 GT 仅为两视野裁剪与共同坐标监督。目标不存在于局部但在宽域中时，共同中心监督有效；局部缺失不能错误标正，局部旁路仅处理可用特征。目标在全部视野外或无有效 GT 时必须处理合法空目标样本语义，不能伪造定位标签。
- 训练不改原非连续1T+4S抽帧。初期沿用 GT-jitter crop；可作为 R2c 单变量训练增强，引入**仅利用 training 数据**预先估计的中心/尺度联合扰动或跨槽相关扰动，模拟反馈误差。不能使用 validation 的预测误差分布来训练/调参。真实 model-rollout 连续片段需要改变既定协议，默认不做，须经用户明确同意另立实验。

### 5.4 计算和验收

- 单卡显存预算下先基于共享/轻量宽域实现；逐步 B1/B2/B4 测真实显存，记录实际 total/trainable params、FLOPs（若能测）、同步 end-to-end FPS；不重复 v0.6.1 多层全大 memory 方案。
- 数值坐标测试：用合成目标分别处于局部内、仅宽域内、边缘/padding/不同尺寸下，验证坐标变换、mask、共同解码与反映射正确。模型需要训练才能定位，synthetic 只检验信息路径和几何。
- 长序列诊断：统计目标不相交比例、视野内有效目标尺度、漂移后自然恢复、尺度反馈，比较 R0、R1 和 R2 单变量。固定正式 checkpoint 与预算，不从官方 validation 选最佳 factor。
- 若宽域没有提升或成本过大，回退保留已证实有效的局部方案，清楚写负结果。
- 参考 GlobalTrack https://github.com/huanglianghua/GlobalTrack ，https://arxiv.org/abs/1912.08531 的模板条件化宽域/全图实例搜索思想；本项目不照搬两阶段检测器、不引入 anchor proposals，不承诺同论文结果。该参考支持机制方向，不是 SST-SAMTrack 诊断已证明双视野有效。

## 6. R3：目标判别性全波段光谱匹配（正式训练现有 E2a/E2b）

### 6.1 为什么优先

历史 SpectralMatcher 将所有模板光谱 token 压为单个原型，与搜索 token 计算 cosine，再通过 sigmoid 和 eta 作用于已有特征；历史正式 MATCH_LOSS_WEIGHT=0。报告中 E0/E1a matcher.scale 较小，提供可能的分支利用不足线索，但没有正常/光谱干预的充分直接证据。E2a/E2b 已通过 smoke，不能重新无依据重写或宣称无效。

### 6.2 实现及核查

- 优先核查本地 v0.5.1 E2a/E2b 已有多 token logits、监督、梯度与配置，复用正确实现。仅在缺少实质能力或发现错位时修改；不要另写一个同名 matcher。
- 原生全波段聚合特征 [B,T,N,D_s]（历史 D_s=128）和模板 [B,T,N_z,D_s]（N_z=64）均保留；先使用完整模板局部 token 或 K=4/8 learned part queries 进行标准 Cross-Attention，实际维度以当前 pack 为准。
- 搜索 token Q、模板局部 K/V，学习多个目标部位和材质的对应。可保留 window/region tokens 作为后续 R3c 独立细节实验；禁止过早单原型化，禁止把同一融合 tensor 冒充多个独立分支。
- 将模板—搜索 match features/可训练 dense match logits 直接参与定位中心特征解码（可用 normalized projection/标准 attention）；优先避免只依赖小 sigmoid×eta 调制。保持强基线主干残差。
- 使用可选训练 GT center heatmap/合法目标区域构建 foreground-background BCEWithLogits/focal 匹配辅助监督，GT 只进 loss，不进 forward query/state；mask 正负样本、void/invalid/padding，正确批次归一化，避免二次 sigmoid。直接监督独立对照防止把结构与 loss 效果混淆。
- 初始实验 R3a 对应 E2a dense matcher 无新增匹配 loss；R3b 对应 E2b 增加一个匹配 loss，必要时旧 single matcher 同一监督作为对照。R3c 若需加多光谱区域 tokens 或 match-to-center联合设计，独立开启。其余 R0a 配置完全一致。
- 不用 Reference Box/Anchor，保留原生 band mask 和谱序；动态 group 未启用时不误假定波段为真物理波长。
- 用训练数据评估目标/背景匹配响应间隔、正负响应统计、遮挡/干扰情况下的表现；记录实际 delta/base、梯度和更新。正常/扰动光谱的差异只作为 diagnostic，不代替独立训练。

参考 CSSTrack SaRE 跨帧光谱关系与 ProFiT template-enhanced interaction，其设计支持目标条件模板匹配，但不能将借鉴写成已继承其代码/权重。具体 repo、论文见后文。

---

# 后续结构任务：R4–R8，逐项独立验证后整合

## 7. R4：使隐式时序状态真正参与目标定位解码

### 7.1 必须尊重已有 E1a 的实现事实

E1a 已实现 post-state recurrence、跨 Search BPTT、因果 mask、joint/online parity 和 strict checkpoint。不能再把 E1a 说成 v0.5 的 pre-temporal token 缓存，也不能只重复“写入解码后状态”便声称解决最新瓶颈。

应核查本地 sst_samtrack_v051/temporal_state.py、实际调用 group_decoder 及 late_fusion 路径，确认 history_scale、update_scale、state→prediction 的真实梯度/信息通路。

已测 empty-history 差异极小，所以重点要让历史状态学习目标身份、材质与空间变化，并与最终定位建立直接联系。禁止强制把 history_scale 改大，或单纯增加 history/Q/层数：错误历史也会被放大。

### 7.2 推荐两层紧凑标准 Transformer

边界：G=2、Q=4、history=3 先保持；template/search dense features 和 state shape 按实际 pack 审计。建议状态：

- current group observation U_t^v [B,G,Q,512]、U_t^s [B,G,Q,128]；
- H_t^v [B,G,Q,512]、H_t^s [B,G,Q,128]，也可内部统一 D=256/512 后还原；
- template 局部视觉/光谱 token，当前 dense spatial/spectral token，合法 relative slot/position、group/band-ID embedding；
- 未启用动态分组时沿用组身份，启用时历史状态必须携带实际 band IDs 或顺序敏感 embedding，不能假定组编号在不同时刻等价。
- state 是隐式特征，不含框、中心坐标、尺度几何目标、置信度评分。

**Layer 1：Target State Update**

使用模板、当前观察、上一帧已更新状态作为条件。标准 pre-norm attention/FFN/residual：

H_t = StateDecoder(U_t, Z, H_{<t})

- query 为 current target observation/learned target queries，K/V 为合法 template / previous updated states；必要的 cross-attention 顺序要清晰。
- 模板身份持续参与每帧状态更新，避免错误历史成为唯一身份来源。
- 当前原生光谱及 SAM/HiViT 空间内容可显式进入 observation/state Value，而非只改变 scalar attention bias。
- 组内与跨组 state Self-Attention 可由 E1b 已验证工程实现复用，作为独立候选，不默认一起开启。
- history 无有效条目则使用合法当前观察+模板路径，避免全 mask NaN。
- 使用相对 slot 顺序编码，真实 frame_id 仅保证因果先后，不要求非连续训练帧具有固定间隔。

**Layer 2：Target-conditioned Dense Search Decoder**

F_t = Decoder(F_x,t, Z, H_t)

- 用当前 dense search tokens 为 Q，以真实更新后 H_t（及必要的 template parts）为 K/V，通过标准多头 Cross-Attention 得到直接送入中心/尺寸定位的 dense feature。
- 保留 v0.5 strong base residual，不让历史替代全部当前帧目标证据。避免先乘很小 history_scale、再经多个弱残差后才进入 Head；但不能强制非零影响值。采用单一可训练、稳定的 residual projection，记录真实 state ablation 与梯度，不能声称 near-zero init 必然失效。
- 当前输出 H_t 同时写入下一帧固定容量序列，不使用阈值、置信度、框状态或人工写入条件。
- 如果 E1a group decoder 已增强 dense features，分别比较保留旧注入 + 直接 state decode 与只保留 direct state decode，避免重复时序融合。

可选 R4b：目标状态辅助关联监督，利用 H_t 与当前 search dense features 生成 target correspondence logits 或中心响应图，使用训练中心热图/合法目标区域监督。GT 不进 forward、不进 state、不进在线推理；不要引入显式轨迹损失。先只加入一个有目的的监督，检查是否与 R3 重复；比较无新增 loss 与新增 loss，保持定位主损失。

### 7.3 必须至少比较的结构控制

- R4-null：current-only target token decoder（模板/当前、无历史），相同参数维度、相同 decoder/Head。
- R4-ref：现有 E1a recurrent，原融合。
- R4a：E1a + 直接 H_t→dense decoder（先不改 history 长度、光谱分组与 SAM）。
- R4b：R4a + 状态关联辅助监督（可选）。
- R4c：如有证据再单独验证跨组/相对槽位编码、prevonly与history3。不要在一次实验中全开启。

R4-null 不是推理关历史，而是匹配预算独立训练的 control，用于判断 recurrent history 是否实际贡献。空历史 probe 仍作为同 checkpoint 诊断。

### 7.4 技术验收

- 同一个 step() 核心用于训练非连续有序槽位和测试连续帧；训练 T=4 不在槽间 detach、默认 BPTT，在线缓存 detach；state reset、无未来帧、无跨视频状态泄露。
- 训练每个 slot 定位监督；joint/online eval 对齐、T1 empty state、invalid/duplicate slots、history满/空、未来输入扰动隔离、后续损失到前槽 state 梯度可验证。
- 同输入正常/empty/置换历史输出差异（不改变合法因果序列），history/state delta/base 梯度统计；报告框、地图差异的分布与实际泛化，不人为要求任意顺序都必须改变输出。
- 若历史实际贡献仍极小且 R4-null 不低于 R4a，优先简化 recurrence，保留结果，不因研究命名必须有复杂记忆而保留无效模块。
- 正式性能比较基于全 training，不另设 dev；仅依据预登记方案报告官方 validation，单 seed 不能断言稳定收益。

参考本仓库 lib/models/csstrack/csstrack.py（CSSTrack.forward 里 tgt_out 写回后续槽）、公开 AQATrack/ODTrack 的 autoregressive target token 传播。借鉴机制，不复制复杂时序更新规则。

## 8. R5：针对小目标的 SAM2 多层级空间先验

### 8.1 依据与限制

历史 sst_samtrack_v03/sam_prior.py 仅取 Hiera/FPN 的 pyramid[2]，当前 SCFA Q=原生光谱、K/V=SAM，使谱信息主要控制空间检索权重，而 Value 未显式注入原生光谱内容。最新数据三域 GT 最短边<40px 均约80%–86%，但未证明 SAM2 缺少尺度就是 AUC 低的直接原因。因此 R5 作为独立验证。

优先复用 v0.5.1 E4a/b 已有 spectral-content/bidirectional adapter（核查真实 QKV、是否启用、形状和实际梯度），不重新随意实现同名模块。

### 8.2 候选 A：显式光谱内容适配

若没有实现/实际未使用，比较：

A' = A + Project(MHA(Q=A, K=S, V=S))

可选 S' = S + Project(MHA(Q=S,K=A,V=A))

A 为 SAM2 spatial prior，S 为全波段 native spectral 特征。各方向使用同一特征快照、正确 Z/X role、二维位置、真实 stride/grid；统一 inner dimension 并保持原有 A residual，防止破坏预训练表征。SAM2 保持冻结 eval，但可学习输入适配需要梯度时不能用不恰当 no_grad 截断。

先正式对比历史 SCFA、E4a S→A、E4b 双向，不与额外高分辨率/FPN 层改动同时开启。输出适配后特征应真正被 decoder/Head 读取，不只是记录到 feature pack。

### 8.3 候选 B：高分辨率空间细化旁路

- 逐层检查当前 SAM2 trunk/neck FPN 实际返回的各尺度、通道数、有效 grid、特征语义。不要根据数组下标武断声称某层一定 stride=8；读取真实 shape。
- 保留原单尺度空间先验 A_base，选择一个较高空间分辨率的 FPN 层 A_detail（确认来自真实多尺度层而非简单插值伪造）。
- 采用轻量 projection、局部 spatial refinement、geometry-aligned fusion，显式把 A_detail 用于中心/尺寸/偏移定位特征，而不是将所有高分辨率 token 拼成巨大 memory。
- 初期方案保持最终 stride16 Center Head，令高分辨率旁路经 local conv/学习式 pooling/downsample 同位置融合；若证据表明 stride16 丢失细节，再独立比较 stride8/更密 grid。必须同步改目标热图与 offset、坐标反映射及 positional embeddings，重新检查旧 pretrained head 兼容性。
- 双视野时按实际 local/context extent 分开对齐；不能对不同视野位置索引直接加法。保证宽域定位能力不会因局部高分辨率缺失而消失。
- 不采用 mask GT、伪标签、掩膜解码器或人为可靠性更新。需要检测真正 gradient flow 和空间旁路对 size/offset 的作用。
- 比较 R5a 仅显式谱内容注入、R5b R5a+高分辨率旁路，或原SCFA+高分辨率独立对照。这个顺序不必把未证实的 E4a/b 组成默认；只整合真实独立有效结构。

参考 SAM2 官方 https://github.com/facebookresearch/sam2 与 https://arxiv.org/abs/2408.00714 的 Hiera/FPN；此处仅借图像空间先验与多尺度表征，不直接使用其 mask memory，不假设其原生跟踪优势必然转移。

## 9. R6：动态原生波段选择与全波段细节保留（不要盲目重复历史改动）

历史 E3a top9/E3b top12 已通过工程 smoke，但无独立正式性能结论。先核实本地真实已有 selector，复用正确实现，不新造重复模块。

用户此前要求的目标分配：4组×3个原生波段，3组给共享 HiViT，1组给 SAM2，原生全波段支路保留15/16/25所有有效波段。

### 9.1 分组候选与参考源码

参考当前仓库 lib/models/csstrack/csstrack.py BandSelection、Band_selection_attn 定义、CG 重建监督的真实实现、SSTAttentionFusion 和 CSSTrack.forward；公开 https://github.com/hscv/CSSTrack 。核实对应 commit/license。

- R6a：legacy soft TCSA（2HiViT+1SAM）与 pair-conditioned top9（2HiViT+1SAM）对照。
- R6b：top12（3HiViT+1SAM），相对 top9 增加原生波段覆盖；其他结构保持一致。
- 保持同一 template/search pair 使用同一 ordered band IDs，mask 限制有效原生 bands。严禁 padded zeros 进入排名、谱关系、自表达或归一化。
- Rank/argsort 非可微，不能声称排序索引有梯度；保留实际可微关系/self-expression/CG reconstruct path，审计对角/正则/归一化机制。若已有连续 context 梯度路径，记录其真实 contribution；明确每个可学习参数的训练信号。
- 同一 search slot 重新选带后，必须生成相同 band IDs 的 template 特征；不能用旧模板组配新搜索组。可缓存原生模板或按 band IDs cache key 复用；动态分组下 HiViT/SAM template cache、history state 的谱身份均应一致。
- 每个 G 数量变化同步核查 group encoder、fusion、history、HIVIT batch layout、decoder、band encoding、config、checkpoint、测试，不仅修改 YAML。
- 两视野（R2）与动态选带组合时，优先同一原图/模板-搜索共同 selector 输出，再在两视野 crop 中 gather 相同 bands；若两视野独立选择，要显式处理 template 按 pair 对齐和 band-ID 关联，不假定视野间组 ID 相同。这是整合后的独立实验，不默认同时开启。

### 9.2 原生谱区细节

历史 NativeSpectralEncoderV04 由 Conv3D(3,16,16) + spectral window attention 后沿光谱窗口加权聚合；保留原聚合路径，若 R3 证据显示细粒度谱对应不足，再测试少量谱区 tokens：

- window W_z [B,L,64,128]、W_x [B,T,L,256,128] 与 valid-window mask；
- S_z/S_x 聚合保留原接口；可增加小 R=3（候选）region latent 以 masked query attention 聚合，保留不同谱区域身份，而非把所有窗口×空间 token 全部拼入每层。
- 不把未选的9/12之外波段丢弃，native 分支始终使用全部有效原生 bands。
- 支持 Red-NIR/VIS/NIR 不同谱维，mask-aware；真实 wavelength 有标定才使用，否则使用有序 band index、sensor/domain embedding，不虚构波长或假定相同归一化位置即相同物理波长。
- 共享谱关系参数+轻量 domain adapter；仅在真实三域结果支持时考虑参数共享/适配替换，不武断将 Red-NIR 低性能归咎某个谱域。
- R6r 单独比较多谱区 token，不与 hard grouping 同时改变；动态分组、全波段细节与辅助 CG 监督需清楚分离变量。

## 10. R7：整合经过验证的组件与轻量统一解码

当前 v0.5.1 的 E5a/b 已有2/3层候选并通过 smoke，v0.6.1 曾使用深层大规模 decoder 但总体指标更低（版本差异不能直接因果归因）。因此不要整体移植6层大 memory、不额外堆叠大量重复 Transformer。

### 10.1 建议的总体三模块（候选架构，不作为必须一次性重写的硬约束）

Module I：Multi-scale Target-conditioned Spectral–Spatial Representation

- 原生全波段与目标光谱匹配；
- 原有跟踪 HiViT 主路径、经过验证的动态谱组；
- SAM2 空间结构/可选高分辨率空间细节；
- 局部与宽域对齐的目标条件特征。

Module II：Spectral–Spatial Conditioned Implicit Target State Learning

- 多部位目标 state token；
- 模板+当前观察+更新后历史联合注意力；
- 真实自回归传递；直接 dense state decoding，保持因果；
- 无框输入、无可靠性机制。

Module III：Target-conditioned Spectral–Spatial–Temporal Localization Decoder

- 在共同坐标系下融合当前空间、全波段光谱、模板、SAM2 与已更新状态；
- 采用少量标准 Transformer，优先2层，3层作为独立候选；
- 统一 center/size/offset 回归，并通过 R1 独立监督方案提高精确定位；
- 保留可靠的原有跟踪主干 feature residual。

### 10.2 FeaturePack 真实数据流

在实际 v051 pack 基础上，明确字段、来源、shape、空间坐标、是否共享/依赖 pair，不把同一融合 tensor 换名字计为不同独立来源。示意（以真实代码为准）：

| 来源 | Template | Search |
|---|---|---|
| HiViT groups | [B,T,G,64,512] 或共享 [B,G,64,512] | [B,T,G,N_x,512]，按 Local/Context |
| Native aggregate | [B,(T),64,128] | [B,T,N_x,128] |
| Native region（可选） | [B,(T),R,64,128] | [B,T,R,N_x,128] |
| ViPT enhanced spectral | [B,T,64,128] | [B,T,N_x,128] |
| SAM adapted spatial | [B,(T),N_z,256] | [B,T,N_x,256]，按 FPN grid |
| Dense spectral correspondence | template part tokens [B,(T),K,D] | [B,T,N_x,D] |
| Updated temporal state | template 条件 | [B,T,G,Q,D_h] |
| Legacy base feature | — | [B,T,N_x,512] |
| Geometry/meta | template role / band IDs / mask | view extent / 2D coordinates / band IDs / slot valid |

历史 v0.4/5 spectral_final 是 low + deep_scale*vit_to_native(finish(vit))，不是独立纯 ViPT；如保留融合态请显式说明 provenance。动态分组时 template feature 可能依赖当前 pair；不能缓存失配。

### 10.3 Decoder 选择

优先保留 E0 base 或经 R1/R2 验证的统一 base feature。

- Layer 1：current spectral-spatial/source fusion，输入已对齐的 HiViT、Native、SAM2 特征及合法 view mask，优先同位置 source attention / compact context，不拼接所有多尺度空间 token。
- Layer 2：template-search target association，search Q，template dense/part tokens K/V；利用 R3 已验证的光谱匹配，不重复构建无必要的 matcher。
- 可选 Layer 3：updated state H_t 与 search 的直接交互。若 R4 已进行等价 state decode，则避免重复堆层，比较“一个直接 state decode”与“额外第三层”，维持 legacy base residual。
- 采用 pre-norm MHA/FFN、2D position、role/source/band/slot embedding。初始可选 D=256、heads=8、FFN=2D~4D（以已有 E5 实现与资源为准），不将数值视为最优。
- 最终输出 [B,T,N_common,512]，reshape 到真实共同网格，调用原 CenterPredictor 或 R1/R2 合法适配后的 Head；保证 local-only 情况与原基线接口匹配，双视野能覆盖宽域。
- 记录 active memory sources、层数、attention token count、每路实际梯度/贡献。不允许仅在 pack 返回但未送进预测图却宣称“充分利用”。
- R7 首先做有效模块 pair-wise 组合；如果 E5a/b 的完整正式训练尚未运行，先按 R0 单变量验证，不将 smoke 当成功。分阶段组合并设置可回退开关，某项指标/效率恶化就保留其负结果。

## 11. R8：基础表征与分支冗余精简（后置，按证据）

- 重新辨别 HiViT、Native/ViPT、SAM2 是同等独立大主干还是主干+适配支路。优先以已验证的 HiViT/CSSTrack 跟踪表示为主，原生光谱、SAM2 为增强，不引入第二/第三套同规模 decoder。
- 可开展 no-ViPT（从头匹配训练），有 ViPT 但轻量 Adapter/LoRA，或主干单分支+单辅助分支的对照。绝不因 ViPT/SAM 分支复杂就直接删除，必须有同协议实验支撑。
- 历史 ViPT encoder 前4层 frozen blocks + 新输入投影，原RGB patch embedding/原始 HSI prompt 未直接继承。成功 load 权重不代表充分利用预训练知识；核查真实 weight mapping、数据来源、输入分布、特征范数。优先4层冻结作为 baseline，必要后置少量 Adapter/LoRA或局部解冻，不默认4→12层。
- StageBSSI 历史正向 Q/K视觉、V光谱，反向组均值。E4c 替换标准双向 cross-attention 已通过 smoke，正式对照时保留各组身份、同 stage 快照和位置；是否需要反向取均值/跨组压缩须实测。
- 36个 inherited query_temporal 无梯度张量等死模块仅在新版本显式清理，报告实际 enable 路径、param/optimizer group、旧ckpt resume兼容边界。
- 对三个域报告独立贡献，不仅总指标。R8 不在 R1–R3 前默认启动。

---

# 共同工程与实验执行规范

## 12. 新旧版本兼容、源码映射与开关

建议新包 sst_samtrack_v052/，文件可根据项目风格合并，避免机械复制。版本命名冲突时保留用户已有文件。共享训练/测试入口只做最小兼容修改。下面路径为候选映射，必须查真实代码：

| 功能 | 主要原始位置 | 新版修改 |
|---|---|---|
| 数据协议、training全量 | DATA配置、dataset registry、loader、sampler、manifest | 官方training全覆盖，val_loader禁用、完整采样与覆盖审计 |
| 中心尺寸回归 | lib/models/layers/head.py、sst_samtrack/head.py、lib/train/actors/sst_samtrack.py | 独立size/offset监督、真实预测和GT条件指标分离 |
| 双视野裁剪 | sst_samtrack/data.py、online.py、geometry.py、lib/train/data/processing.py、processing_utils.py | local/context crop extent、两路坐标、共同预测输出 |
| 光谱匹配 | sst_samtrack_v051实际E2模块、v05/spectral_matching.py | 复用dense parts/对比监督，真实target关联 |
| 时序状态 | 实际 v051/temporal_state.py、v05/group_temporal.py | H_t直接dense decode，current-only/recurrent对照 |
| SAM空间先验 | v03/sam_prior.py、v04/spectral_sam_adapter.py、v051 E4 | 谱内容注入、FPN细节旁路 |
| 动态波段 | v051 E3、v04/spectral.py、lib/models/csstrack/csstrack.py | 配对索引、valid mask、真实谱组语义 |
| 统一解码 | v051 E5、v05/fusion.py、当前 model.py | 真实FeaturePack、精简Transformer |
| 评估/诊断 | lib/test/tracker/sst_samtrack.py、tools/monitor_epoch_eval.py 等 | 新路由、完整帧/域/协议、实际float crop误差记录 |

建议开关如下（必须与实际配置架构对应，不虚构已存在字段；旧 V05/V051/V06/V061 保持原样并与新版路由互斥）：

```yaml
# Conceptual only: implement using actual config schema
MODEL:
  V052:
    ENABLED: true
    BASELINE_MODE: e0_legacy
    CENTER_REG_MODE: predicted
    DENSE_SIZE_OFFSET_SUPERVISION: false
    SEARCH_VIEW_MODE: local_only  # local_only / wide_only / local_context
    LOCAL_FACTOR: 4.0
    CONTEXT_MODE: fixed_view_geometry  # independent of regressed w*h candidate
    SPECTRAL_MATCH_MODE: legacy_single  # dense_parts
    MATCH_LOSS_WEIGHT: 0.0
    TEMPORAL_MODE: legacy_history  # current_only / recurrent / recurrent_direct
    STATE_DIRECT_DECODER: false
    STATE_AUX_LOSS_WEIGHT: 0.0
    SAM_ADAPTER: legacy_scfa
    SAM_DETAIL_ENABLED: false
    BAND_GROUP_MODE: legacy_soft  # css_pair_dynamic
    HIVIT_GROUPS: 2
    SAM_GROUPS: 1
    KEEP_SPECTRAL_REGIONS: false
    DECODER_MODE: legacy
    USSTD_LAYERS: 2
DATA:
  PROTOCOL: official_full_train
  # Actual dataset names and roots from audited loader; all training samples.
TRAIN:
  TRAIN_ONLY: true
  # No internal development/validation loader.
TEST:
  # Official validation only, complete 87 sequences (verify actual manifest).
```

ensure 未启用配置不被模型执行，不为 dormant modules 引入无用训练参数；全量 baseline 开关必须真实有效。新 path 可独立 config 回退，不强制新旧 checkpoint 同 class 兼容。注意历史脚本对 v06 等按类名选择 Hann/clip behavior，新增型号要显式兼容并测试，不能类名误触发不同评估策略。

## 13. 正式实验矩阵和固定实施顺序

**所有正式新实验都使用官方 training 全量数据、官方 validation 在线测试，不单独划分 dev。** 历史内部87条 E0/E1a只作失效诊断参考。建立全量 R0 对照后，才有公平结构比较。

| ID | 结构变化 | 必须比较的底座 |
|---|---|---|
| R0a | v0.5.1 E0 legacy + full official training | 新的强基线 |
| R0b | E1a recurrence + full training | R0a，其他相同 |
| R1a | 既有 gt-center 回归训练候选 | R0a，真实predict IoU独立记录 |
| R1b | 原predicted + 正样本直接size/offset监督 | R0a/R1a，监督单变量 |
| R2a | 预登记更宽单视野 | R0a factor4，匹配训练 |
| R2b | 同中心local/context双视野+统一预测网格 | R0a/R2a，解释架构变量 |
| R2c | training-derived center/size联合扰动（可选） | R2b或R0，不与新结构同时改 |
| R3a | 已有E2a dense spectral matcher | R0a，附加match损失关闭 |
| R3b | 已有E2b dense matcher+直接匹配监督 | R3a，必要时旧matcher同损失对照 |
| R4-null | 当前模板/观察token direct decoder（无历史） | R4a 的结构控制 |
| R4a | E1a updated-state direct decode | R0b和R4-null |
| R4b | R4a + 状态关联监督（可选） | R4a |
| R5a | SAM显式谱内容适配 | 原SCFA |
| R5b | 高分辨率SAM FPN细节旁路 | R5a或原SCFA，单变量 |
| R6a | dynamic top9（2HiViT+1SAM） | 原2组soft投影 |
| R6b | dynamic top12（3HiViT+1SAM） | R6a |
| R6r | 原生多谱区tokens（可选） | 保留原聚合的对照 |
| R7 | 分阶段组合证实有效部件与轻量USSTD | R0a及相应最强单模块/前一组合 |
| R8 | 分支减法、ViPT Adapter/LoRA、BSSI候选 | 明确主干及同预算对照 |

实施顺序：

1. P0 全量数据、版本、基线与已有候选源码核查；
2. R0a 新全量基线技术验证及正式训练配置；
3. **先落实 R1、R2、R3 的独立可运行修改、测试及正式对照配置。** 资源允许时按预先登记顺序执行同预算训练；先短 smoke，不因一次小 pilot 或官方测试偶然峰值判定性能。
4. 再落实 R4/R5/R6；复用已存在 E1/E2/E3/E4/E5 的合格代码，解决实际新问题而非重复编辑。
5. R7 只组合经过同协议实验证实有益的组件。若没有正式数据，只交付 candidate，不能声称“最终有效模型”。
6. R8 视证据而定，不默认全做。用户没有要求本次自动启动所有长训，资源/权限不明时仅完成可运行配置、短验证及完整命令，等明确授权再启动正式训练或大规模任务。

控制实验：同一初始化预训练、seed（至少先42）、batch、epoch、samples/epoch、LR、数据增强、loader、坐标/评估策略；除明示的 R1/R2/R3 变量不同时改其它。按相同预定 checkpoint 或全轮固定观测汇报；至少多 seed 前不宣称统计稳定提升。若最终选结构受官方 validation 影响，将结果标注研发观察。

## 14. 数据、损失及训练/推理一致性专项

- 数据域 15/16/25 bands，pad到25后带 mask；所有合法 band/window/group/slot mask 实际有效，无效 padding 值变化不影响有效输入输出。真实波长有数据才用。
- v0.5 baseline 保留 1模板+4个稀疏有序搜索；T=4 中时序 state forward 可并行 encode、顺序 update，真实 frame IDs 确认先后即可，不强制连续或准确时间跨度。online 测试完整连续视频，按之前预测中心裁剪，不用 GT 辅助（除了合法首帧初始化）。
- 训练额外监督必须由真实 GT 产生；GT 无效/部分可见需标明确切 mask 行为，禁止模型用 GT 作 state/select/frame gate。
- 原 focal +2×GIoU +5×L1 为参考配置；新增 R1 size/offset、R3 match、R4 state、R6 CG 各自独立比较并跟踪损失数值与梯度。不可同时将所有新增 loss 打开。若预测 center 的 argmax 不可微，中心分支依 focal/合法可微辅助监督；不要宣称 box 损失可通过 argmax 对所有score logits反传。
- 主干初始冻结、评估状态正确；按实际参数清单记录 loaded/missing/skipped weights，参数总量/可训练量/optimizer groups。不要冻结整个输入链造成可学习 band/spectral adapter 无梯度。
- SSTtrack_newenv，核对实际 torch/cuda/gpu；不得擅自升级依赖或下载大权重。训练初期沿用 B4，用户历史有 batch=16 需求但本轮未指定修改；若用 effective batch16，必须说明 grad accumulation、micro batch、BN差异与 scheduler，不把它当公平默认。
- 30轮不足或过长不是已证实结构根因。所有主要 R 使用30轮共同预算（如真实配置不同以事先登记为准）；不要根据 test 最佳峰触发 early stop。可事先固定额外预算实验，但不比较不等训练量而不说明。
- 研究阶段如果要观察逐轮 official test，独立 monitor 保存完整结果和 checkpoint SHA；不把 validation 数据置入训练 runner。无内部 dev 不意味着可把 test 用作训练评估反馈。

## 15. 必须完成的工程验证和验收标准

### 15.1 全量数据与版本输入

1. 每域全量 training manifest 报告与该目录真实计数一致，所有合法序列有资格采样且记录覆盖。训练无 val loader、validation 不进入 training path。旧87/22内部数据割分不会被新版误选。
2. Official validation 仅一次合法初始化后逐帧在线预测、全序列/帧完整、指标同原 OPE。
3. 配置互斥、真实 checkpoint 模型类型正确；旧 checkpoint strict loader、legacy parity、新版 roundtrip/optimizer resume。
4. 记录初始/保存权重 SHA256，保护原日志与参数，resume 后 loss/step/parameter update 实际变化。

### 15.2 R1 监督与几何

- B=1/2/4、T=1/4、GT/score/size/offset 的 slot-major reshape 与 inverse crop transform。
- 小目标、边缘、亚像素 offset；预测峰不等于GT位置时，size/offset 正样本监督仍应存在有效梯度。
- predicted IoU 与 oracle regression IoU 日志分开；在线无训练 supervision branch。
- 检查历史 crop 的整数取整、映射、margin、Hann 是否与 baseline 一致；任何修订独立记录。

### 15.3 R2 多视野

- 对同图不同 crop extent、相同空间点、padding、局部外/宽域内、双方外、分辨率不同，坐标正反变换 finite/一致；共同网格覆盖与位置 mask 正确。
- 当前模板/搜索 band mask 一致，模板 cache key 合法；无需 GT/置信度选择视野，始终执行预定双视野。
- 确认 local以外但context存在的 target 有输出坐标路径；纵横比、size/offset的单位无误。
- 不把全图上下文方案误写为现有已实现功能，未执行的可选实验状态 NOT RUN。

### 15.4 光谱、时序、SAM和decoder

- R3 每个有效光谱 part/match 路径 gradient、positive/negative masks、有效波段干预；S→match→loss 真实连通。
- R4 更新后 H_t 缓存，未来隔离、同输入 joint/online parity、训练BPTT、有效/空历史、状态 reset、序列/slot 边界、history perturbation diagnostic。
- R5 实际FPN grid/stride、S-derived V、冻结权重不变、局部空间细节到 Head 的梯度。
- R6 top9/top12 唯一真实合法 indices，band mask、pair indexing、动态 history band identity、select continuous path 梯度与 CG reconstruction有效。
- R7 所有 active decoder source 进入预测并得到梯度；no dead params；保留 v0.5 strong residual。任何结论均区分单步梯度与正式跟踪性能。

### 15.5 GPU 验证（依据可用资源与当前授权）

1. CPU compile/unit test（历史 pytest 不可用，可用 unittest/direct runner），新旧配置兼容。
2. 真实三域 B1→B2→B4/T4 forward/backward，冻结权重、loss、finite、各新路径梯度和 update。
3. 100步固定真实训练样本过拟合（仅工程可训练性诊断；该样本来自 training，不是独立验证）。
4. 200训练样本 pilot（50个 B4 step）+ checkpoint save/restore + training 序列短在线 smoke（仅工程诊断，不生成或留出内部验证集）。
5. 定位/时序/光谱 diagnostic tools 核对旧测试结果 parity 与实际 Float bbox/extent；GT Oracle 单独输出，不污染正式轨迹。
6. 只有权限和可用资源明确后启动正式匹配训练。历史 v051 E1a B4 peak 15524MiB 左右，E5候选约16GiB，具体新架构不能假设同显存。报 total/trainable params、max_memory_allocated/reserved、同步 end-to-end FPS、实际是否含读图/crop；未测 NOT MEASURED。
7. 正式 test 使用完整 validation 及原 OPE 评价，AUC、DP@20 和各域/序列；可附 OP50/OP75（原代码真实支持时）、中心/尺度/目标覆盖、错误段恢复指标。AUC按实际脚本21个阈值、序列均值；不要把 frame-weighted IoU、pilot/train loss 混入官方结果。
8. 多 seed 与 paired sequence differences/不确定性（在资源允许时）检验稳定性，不能将某个偶然 epoch 或某条视频改善当普适提升。

若 GPU/数据/权重不可用，仍完成可运行 CPU 测试和配置，标明 NOT RUN/BLOCKED、缺失资源、真实可复制命令。不安装未经授权的依赖、不终止其他进程、不占用其他用户GPU、不擅自启动大批训练、不删除 checkpoint 来释放空间。

## 16. 诊断工具、评价与性能判定

保留、核查并扩展已有 tools/diagnose_v051_controlled_online.py / diagnose_v051_online_errors.py。新工具名称按真实项目风格，不机械重复。至少输出：

1. exact-crop coverage：直接记录在线 float bbox、真实取整后的 crop extent、local/context 视野、GT 可见性等仅在 offline evaluator 统计；模型仍无测试GT输入。
2. center/scale error：像素与归一化中心误差、面积比例、宽高误差、分目标大小/光谱域。
3. drift/recovery：连续错误段长度、首次/后段表现、上一帧失误后的恢复比例、完全出窗/仍在窗内的区分。诊断阈值仅统计，不参与推理规则。
4. branch contribution：真实 residual/base、update norm、角度/相关性、gradient norm、state feature scale、模板/光谱/SAM/历史扰动的输出差异；所有干预标明 diagnostic。
5. 每个正式实验清晰存储模型配置、Git SHA、seed、train coverage、checkpoint SHA、每序列轨迹和指标、实际使用的 epoch/预选策略。
6. 官方 validation 全量测试完成后，比较事先记录的方案与 baseline。不能挑有利序列或测试峰值删负结果，不能把历史87条训练→新109条训练所产生的指标差归因于结构。
7. 如 E0 新 full training 已经大幅改善，应重新判断结构必要性，不能为追求复杂创新而强加 R1–R8。
8. 如 R1/R2 对 coverage/scale 有益但 AUC 未提高，检查匹配能力及效率，不立刻强制整合；如 R3 光谱判别性增强但在线失败仍多，分开解释单帧关联与闭环；如 R4 无增益，保留 current-only/简单 state 作为强对照。

性能成功的判断：同协议完整正式结果支持 AUC/DP@20 或合理的精度/效率 tradeoff，且误差机制得到实测改善。未给出特定指标阈值，不保证达到某个 SOTA；严禁生成预测性的 AUC 数字当实测。

## 17. 相关资料及参考源码审计要求

外部检索只使用公开项目资料，不泄露用户私有源码、数据、结果、问答、路径或日志。以下是参考入口和要学习的机制，不代表已验证每个公开 repo 的当前文件结构；Codex 应根据真实访问权限读取对应 source file/class/function/commit/license 并记录。

| 项目 | 参考内容 | 公开入口 |
|---|---|---|
| CSSTrack | SaRE 跨帧光谱关系、自表达、动态 bands、S2TM 自回归及分组融合 | https://github.com/hscv/CSSTrack ; DOI 10.1016/j.patcog.2025.113005 |
| AQATrack | 紧凑 autoregressive target query、静态模板与动态状态融合、HiViT | https://github.com/GXNU-ZhongLab/AQATrack ; https://arxiv.org/abs/2403.10574 |
| ODTrack | 在线目标 token 传播，持续目标身份建模 | https://github.com/GXNU-ZhongLab/ODTrack ; https://arxiv.org/abs/2401.01686 |
| OSTrack | Template–Search 联合关系建模及强 backbone path | https://github.com/botaoye/OSTrack ; https://arxiv.org/abs/2203.11991 |
| ProFiT | 目标模板增强交互、特征细化、token fusion、时序解码 | https://github.com/YZCU/ProFiT ; DOI 10.1016/j.isprsjprs.2025.05.008 |
| SSTtrack | 基础模型提示学习、光谱空间时序条件适配 | https://github.com/YZCU/SSTtrack ; DOI 10.1016/j.inffus.2024.102658 |
| DaSSP-Net / ViPT | 主干预训练迁移、原生光谱/模态prompt、权重冻结与语义对齐 | 以本地已审计DaSSP参考仓库为准；https://github.com/jiawen-zhu/ViPT |
| CenterNet (Objects as Points) | Anchor-free center/size/offset supervision | https://github.com/xingyizhou/CenterNet ; https://arxiv.org/abs/1904.07850 |
| GlobalTrack | 宽域、模板条件实例搜索；本项目不移植proposal-based detector | https://github.com/huanglianghua/GlobalTrack ; https://arxiv.org/abs/1912.08531 |
| SAM2 | Hiera/FPN 多层级视觉特征；保留冻结空间先验 | https://github.com/facebookresearch/sam2 ; https://arxiv.org/abs/2408.00714 |

对于每项参考，输出真实 repo URL、本地实际路径、版本/commit、license、源码文件和函数、shape、可复用机制、改变之处与借鉴性质（源码/权重/概念/独立实现）。不把未访问的论文代码描述成已验证源码，不把其他数据集的论文指标当作 HOT2023 当前结果。

## 18. 交付内容及文档规范

在当前项目新版本 docs/v052/ 或实际命名目录中完成以下内容（保留全部历史文档）：

1. baseline_audit.md：实际本地版本、配置、调用链、旧模型兼容和权重映射；
2. full_training_protocol.md + manifest：training/validation真实目录、全域全样本清单、采样资格与实际覆盖率、no internal split/val loader 证明；
3. root_cause_evidence.md：最新 v051 诊断证据、直接源码事实、未证实假设、R1–R8 对应依据；
4. architecture.md：新旧数据流、多视野坐标、三模块结构、状态与预测关系；
5. source_changes.md：每个修改、函数、对应新旧版本、开关、技术原因、独立实验；
6. tensor_contracts.md：B/T/G/Q/N/region/stride、local/context extent、共同 grid、valid mask、slot-major和state；
7. source_reference_audit.md + inheritance_manifest.tsv：外部参考机制、真实源码位置、commit/license/权重；
8. trainable_parameters.md：冻结/更新参数、optimizer groups、预训练 load report、live/dead参数及新旧resume契约；
9. experiment_plan.md：R0–R8 固定实验矩阵、对照底座、单变量、固定 checkpoint 与训练预算；
10. validation_report.md：工程 PASS/FAIL/BLOCKED/NOT RUN、真实测试数值与限制；smoke 与正式指标严格分开；
11. reproduction_commands.md：核查当前 SSTtrack_newenv、真实脚本/--help，提供全量训练、官方 validation 完整在线测试、diagnostics/profile、checkpoint resume 的可执行命令；路径/GPU如不确定明确占位；
12. metrics/：机器可读 JSON/CSV、日志、checkpoint SHA、逐序列与各域指标、float crop诊断。没有真实结果不要填假数据；
13. version_migration.md：旧基线回退与新 config 路由、checkpoint 兼容、资产保护；
14. 新版源码、实验 YAML、验证/诊断工具与测试，以及 README 中独立新版本入口。不得自动覆盖旧内容或自动推送。

## 19. 最终执行指令

现在开始在**当前真实项目**中执行，不是重新输出另一个纸面建议。

- 步骤1：先核实本地完整 v0.5.1、所有已有候选以及远程诊断证据，确认新全量训练协议，不允许继续沿用内部87/22划分。
- 步骤2：建立可回退的R0a全量基线，完成数据清单、配置与旧版兼容。
- 步骤3：重点落实 R1 中心/尺度监督、R2 多视野空间表征、R3 多token光谱匹配，形成三个独立、可实际运行的候选模型及对应测试。
- 步骤4：再开展 R4 时序状态直接定位、R5 SAM细节适配、R6动态波段分组，仅在经过独立正式验证后开展R7整合；R8按必要性决定。
- 步骤5：真实运行能够执行的短工程验证；正式训练/测试如需大规模GPU资源，按当前权限和用户明确授权执行，否则给出完整真实命令、状态和阻塞点，不虚构运行。所有正式训练均从全量 training 开始，测试均使用完整 validation。
- 步骤6：提交给用户可检查的源码 diff、配置、实验表、实际日志、测试及回退方法；不擅自 git commit/push，不对外公开项目。缺失源码、数据、GPU或权重时如实报告。

本次真正追求的不是增加空谱时网络复杂度，而是：
**针对已确认的在线反馈失效，强化目标判别性、中心与尺度的精确定位、可恢复的空间观测和有效的隐式目标状态学习，逐步构建经过真实全量训练与完整在线测试验证的 SST-SAMTrack。**

