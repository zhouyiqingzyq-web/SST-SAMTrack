# SST-SAMTrack v0.6 综合优化设计与历轮决策记录

> 2026-12-14｜内部科研资料｜仅限指定私有仓库。基线 main: `d5f11e7093417354c0c5fdeda6adf397df674b9b`。本文整合从“根据仓库中当前项目结构，包含最新的测试指标结果，给出优化方案……”开始至方案 C 三分支协同的全部讨论要点；重复图表合并为 Mermaid、表格和公式，非逐字聊天导出。所有 v0.6 性能与实现均为待验证设计。与早期建议冲突时，以第 1 节最终决议为准。配套实施指令：`SST-SAMTrack_v06_Codex_Prompt.md`。

## 1. 最终决议与演进记录

| 轮次 | 当时提出的方案 | 当前处理 |
|---|---|---|
| v0.5 审计 | P0 完成指标、域级与失败分析；P1 公平对照；P2 独立 v0.6 | 保留 |
| 标准化优化 | NSRA、BSSA、CSTP、USSTD；PEFT、标准注意力、统一密集 Head | 保留；USSTD 优先验证 |
| 超参数调整 | 2→3 HiViT Group，4→3 Search；每组4 Query | 确定；12个时序 Token |
| HiViT 分组修订 | CSSTrack 跨帧动态排序取9个真实波段，而非三个软投影组 | 确定 |
| SAM2 输入讨论 | 原 v0.5 模板条件平滑投影；去高斯软投影；联合 Z/X 软投影 | 仅作为实验对照 |
| SAM2 动态分组 | A 共用 Group1；B Top12 后三给 SAM；C 共享描述符、独立相关性头 | **最终采用 C** |
| 分支协同 | ViPT 为全波段交互枢纽，两个深层同步交互阶段，多源时序和解码 | 确定；HiViT↔SAM2 直接交互单独验证 |

硬约束：1 Template、3 Search、3 个 HiViT 动态组（每组3真实波段）、1 个 SAM2 独立动态组（3真实波段）、独立原生全波段 ViPT 分支；允许 SAM 组与 HiViT 组重合。保持 SAM2 中间层全波段注入，保留三个分支到 USSTD 的直接路径。使用标准 PyTorch Attention、Linear、Norm、FFN、Conv、Residual、PEFT、FPN（可选）。禁止固定置信度/可靠性阈值、可靠性门、参考框/Anchor、人工波段互斥、卡尔曼/运动补偿、模板更新规则、重检测触发、预测框人工集成和 Hann 窗后处理（v0.6）；旧版作为对照不得破坏。合法的 padding/因果 mask、Top-K 数量、归一化 epsilon、结构超参数、损失权重、标准 argmax 和坐标边界裁剪并非可靠性规则。

## 2. 基线证据、问题与数据协议

来源：[validation_report](../v05/validation_report.md)、[snapshot](../v05/SNAPSHOT_README.md)、[architecture](../v05/architecture.md)、[baseline audit](../v05/baseline_and_failure_audit.md)、[source changes](../v05/source_changes.md)、[experiment plan](../v05/experiment_plan.md)。快照 2026-12-14 10:05（Asia/Shanghai）；09:39 报告训练 30/30、30个 checkpoint 与 SHA-256 sidecar；仅前4个 epoch 的87序列评价 PASS，epoch5 正在恢复，6–30 未验证。归档包含日志、预测及指标，不含权重/原始图像。此次未解压二进制归档、未访问实时 GPU，不能宣称之后的结果。

| Epoch | AUC (%) | DP@20 (%) | 状态 |
|---:|---:|---:|---|
| 1 | 62.64 | 83.69 | PASS |
| 2 | 62.94 | 85.38 | PASS |
| 3 | 62.86 | 85.20 | PASS |
| 4 | 62.10 | 83.27 | PASS |
| 5–30 | — | — | RUNNING/NOT RUN（快照时） |

| HOT2023 | Red-NIR | VIS | NIR | 合计 |
|---|---:|---:|---:|---:|
| Train 序列/帧 | 15/6412 | 54/18896 | 40/8239 | 109/33547 |
| 官方 validation=test | 11/3500 | 46/20074 | 30/4856 | 87/28430 |

训练每 epoch 10000 抽样 item，等域采样，不是全帧遍历；官方 test 不参与训练/超参选择。历史 v0.4 内部99/10划分指标 AUC 60.67–62.05、DP 82.42–84.03；SCFA 历史 ep1 62.34/83.51、ep6 62.73/84.47、ep12 60.46/83.52 仅旧记录，未复核权重。v0.4 ep1 分域 Red-NIR 42.694/55.244、VIS 60.906/83.630、NIR 70.767/91.793；提示分域差异，不能归因于单个模块。11对同名VIS序列零字节相同PNG，不等于语义独立，继续审计。正式评价采用继承的 OPE、逐序列宏平均、21 overlap thresholds、DP@20；OP50/75、分域、逐序列、完整曲线同时记录。不同 split 的结果不可直接比较，不以论文综述数字作为公平 SOTA。此前讨论的65/67–69/70仅研究目标，不是预测或承诺。

真实检查：RTX4090、PyTorch2.7+cu126、环境 SSTtrack_newenv；B4峰值 allocated 15438 MiB（非整卡占用）；100步真实样本过拟合首末10步均值0.9827→0.0122、200-item pilot、恢复、三域诊断 PASS；完整消融、oracle crop、BF16 parity、FLOPs/FPS 尚未验证。正式 v0.5 配置 `v05_hot2023_full_sstd_match_b4.yaml`：2组、4 search、每组4 query、history3、weighted、spectral_match true、match loss 0、direct SAM fusion false、predicted center；HiViT/ViPT/SAM冻结，SCFA/BSSI、ViPT 4层、两处交互(5,12)。匹配器单模板原型与 cosine sigmoid，残差 scale 初始0.01；组内光谱 token 广播，历史为 pre-temporal FIFO，不是递归状态。模板软投影一次生成后复用；最终512×16×16 Center Head，online.py 使用 Hann、margin=10；可选 match loss 中 heat>0.5、logit×5，正式未启用。旧方案可能出现早融合信息损失、弱残差/梯度、单原型限制、排序身份变化、红外域差异和回归训练受预测峰误差影响；均是待证实假设，不是失败归因。

```mermaid
flowchart TD
 V[HiViT 两组] --> F[Weighted / late fusion]
 S[Native + ViPT] --> F
 A[SAM2 / SCFA] --> V
 H[Group FIFO temporal] --> F
 F --> M[Spectral matcher residual]
 M --> D[512 x 16 x 16]
 D --> C[Center / Size / Offset]
 C --> B[Hann + argmax + box]
```

优先审计：完整30 epoch、checkpoint hash、每序列完整性、属性和失败案例；区分中心/尺度错误，记录残差范数、梯度、Group相似性、分支贡献；oracle GT crop 只做诊断，不计正式指标。保留原 v0.4 全训练控制和 v0.5 已有 baseline/fusion/sstd/sstd_match/sstd_scfa_adapter/sstd_gt_center 六类独立 YAML（核对实际名称）。禁止从测试集选择模型；开发划分仅从 train 构建，之后锁定配置全训练。

## 3. 参考论文与源码继承边界

| 参考 | 借鉴 | 证据及边界 |
|---|---|---|
| CSSTrack，PR 2026 | SaRE 跨帧相关性排序、自表达，S2TM 隐式时序 | [论文 DOI](https://doi.org/10.1016/j.patcog.2025.113005)，[代码](https://github.com/hscv/CSSTrack)；本仓库继承 `lib/models/csstrack/csstrack.py` 及 actor 已读 |
| DaSSP-Net，PR 2025 | 多域适配、空间光谱 prompt/权重迁移 | [论文](https://www.sciencedirect.com/science/article/pii/S0031320325000494)，[代码](https://github.com/hscv/DaSSP-Net) |
| SSTtrack，IF 2025 | 端到端空谱时条件与特征层融合 | [论文](https://doi.org/10.1016/j.inffus.2024.102658)，[代码](https://github.com/YZCU/SSTtrack) |
| ProFiT，ISPRS JPRS 2025 | 模态增强、模板交互、Token fusion、temporal decoder | [论文](https://www.sciencedirect.com/science/article/pii/S0924271625001893)；不直接移植频域规则 |
| SpectralTrack（2025） | 光谱空间融合/记忆增强思想 | [相关论文](https://ieeexplore.ieee.org/document/11007172/)；名称/源码对应仍需核验 |
| DRSST-Net（2026） | 降维与上下文联合建模 | [论文](https://www.sciencedirect.com/science/article/abs/pii/S0924271626002352)，[仓库](https://github.com/hscv/DRSST-Net)；此前主分支检查未见 Python |
| SPTC（2026） | 多级光谱提示与历史上下文 | [论文](https://www.sciencedirect.com/science/article/pii/S0923596526002699)；不必引入 Mamba |
| HucrTrack、HyperTrack、TIPSST、SProTrack 等 | 统一上下文/谱提示，作为扩展阅读 | [HucrTrack](https://pubmed.ncbi.nlm.nih.gov/42690998/)，[SProTrack预印本](https://arxiv.org/abs/2611.02512)；其余书目、实现和公平指标待核验 |
| SUTrack、TGTrack、UETrack（2025–26） | 标准 encoder/decoder、Center/Corner/MLP、actor；TGTrack 辅助生成学习 | [SUTrack](https://github.com/chenxin-dlut/SUTrack)、[TGTrack](https://github.com/wtg1/TGTrack)、[UETrack](https://github.com/kangben258/UETrack)；前轮实际 decoder.py 已读，TGTrack actor 已读 |
| LoRATv2、DVTrack | PEFT、聚合和目标解码思想 | [LoRATv2](https://github.com/LitingLin/LoRATv2)、[DVTrack](https://github.com/RVLAB-CBNU/DVTrack)；前轮主分支未见 Python，仅参考论文 |
| SAM2.1（2024）、ViPT、AQATrack、ODTrack | Hiera/FPN、视觉 prompt、隐式时序 | [SAM2](https://github.com/facebookresearch/sam2)，[ViPT](https://github.com/jiawen-zhu/ViPT)，[AQATrack](https://github.com/GXNU-ZhongLab/AQATrack)，[ODTrack](https://github.com/GXNU-ZhongLab/ODTrack)；核查 license 与真实文件再移植 |

DTPTrack 可靠性校准、LoRATv3 触发重搜索等仅为前轮提及的备选研究方向，不符合当前约束，具体版本需核验。开源不等于可复现：Codex 须记录 commit、license、真实 .py、训练入口、权重、数据、运行说明及是否实跑，未核验项不可写成已复现。不以新论文之名引入复杂 MoE/Mamba、扩散、伪 mask 或重复 Gate。公共检索仅使用公开资料，不传输本项目私有内容。

## 4. 最终总体架构（NSRA → BSSA → CSTP → USSTD）

```mermaid
flowchart TD
 X[Native HSI: 1 Z + 3 X, 15/16/25 valid bands] --> N[NSRA: shared band descriptors]
 X --> S[Independent native spectral encoder]
 N --> R1[HiViT correlation head: Top9]
 N --> R2[SAM correlation head: Top3]
 R1 --> G[3 groups x 3 real bands]
 R2 --> A[1 group x 3 real bands]
 G --> V[Shared HiViT]
 S --> P[Full-band ViPT]
 A --> H[SAM2.1 Hiera + FPN]
 V <--> P
 P <--> H
 V -. optional direct .-> H
 V --> T[CSTP: 12 causal tokens]
 P --> T
 H --> T
 V --> D[USSTD]
 P --> D
 S --> D
 H --> D
 T --> D
 Z[Stable initial template identity] --> T
 Z --> D
 D --> B[One anchor-free box]
```

HiViT 是跟踪判别主体，ViPT 是全波段交互枢纽，SAM2 是空间基础模型。输入路径独立、内部交互、时序联合、预测统一。功能分工不是人工限制特征类型。

## 5. NSRA：方案 C 双路径动态光谱分组 DDSG

### 5.1 已有代码与标准化修订

`lib/models/csstrack/csstrack.py` 的 BandSelection/Band_selection_attn：固定16 bands、3 groups，Conv2d+AvgPool 得32维描述符，search Q、template K/V，经 MHA、ReLU、Gram、全局 max 归一化、对角清零、行均值排序；同一索引 gather Z/X 各3组，Actor 的 cg_res 自表达 MSE 提供可微监督。该原实现不是端到端可微排序，不应直接复制固定 band_number、跨 batch max、逐样本循环及无 epsilon 除法。当前 v0.4/5 的 ImplicitTCSAV04 则使用 template condition 生成 group_weights 并缓存，和 CSSTrack 动态 pair 不同。

共享逐波段空间编码/池化、Embedding/LayerNorm 得 E_z,E_x:[B,C,32]；两个独立 SpectralCorrelation MHA(32,8) 头分别以 x 为 Q、z 为 K/V。ReLU(U) 后 Gram R=UU^T，mask 无效行列与对角，按样本安全归一化，按有效非自身波段数求行均值；masked argsort(descending, stable) 或等价 TopK，HiViT 取9 reshape[B,3,3]，SAM取3[B,3]；真实有效波段不足时明确报错。Z/X 同一 pair 使用同一有序索引，不跨 pair 固定。用 `torch.gather`，不循环、不就地改原始 HSI。波段顺序约定训练/推理一致。所有有效波段仍进入独立 Native+ViPT，padding置零并 mask，禁止先选择9/12再进入全波段分支。跨分支可重合，组内不重复，HiViT 九个索引不重复；不强制 SAM 选择剩余低排名波段。

```mermaid
flowchart LR
 Z[Z native] --> E[Shared descriptor encoder]
 X[X native] --> E
 E --> V[HiViT MHA / Gram / rank]
 E --> A[SAM MHA / Gram / rank]
 V --> I[Top9 indices B,3,3]
 A --> J[Top3 indices B,3]
 I --> G[Gather Z and X: same index]
 J --> H[Gather Z and X: same index]
 V --> C[Continuous correlation tokens + cg loss]
 A --> C
 G --> T[Shared HiViT]
 H --> S[SAM2]
 C --> B[BSSA]
```

示意（非真实预测）：VIS16，HiViT组(2,5,8)/(1,10,12)/(4,13,15)，SAM组(5,9,14)，ViPT 全16。下一 Search 可以产生不同组；Red-NIR15/NIR25同理。原生索引/域内 band embedding，只有已知真实波长才使用 wavelength embedding；禁止把相同索引假定为跨传感器同波长。

### 5.2 梯度与连续路径

硬排序整数索引不可微。对两个相关头分别保留可微相关矩阵 R，辅助自表达 `Lcg=mean(MSE_masked(Z,RZ)+MSE_masked(X,RX))`，使用按样本/有效波段/空间元素归一化及 epsilon；两头损失均值，初始 CG_WEIGHT=1。除辅助损失外，将 R 作用于波段级 patch 表征 P:[B,C,N,D]（v0.4 的 triplet windows 不能冒充逐波段张量，需显式 per-band encoder），经全波段聚合与投影形成各自连续特征 `[B,N,Ds]`，分别进入 HiViT/SAM 的 BSSA K/V，保留独立 native tokens。定位损失能训练连续路径但不能对硬索引求导，也不保证排序最优或两头互补；记录关闭 cg 时两头梯度、实际分组变化及重合率。不要引入 STE/Gumbel 或人为多样性阈值作为默认。

```python
# 核心 gather 示意，配置驱动
# images [B,C,H,W], indices [B,G,K]
b, c, h, w = images.shape
_, g, k = indices.shape
groups = torch.gather(images[:, None].expand(-1,g,-1,-1,-1), 2,
                      indices[...,None,None].expand(-1,-1,-1,h,w))
```

### 5.3 SAM 输入方案比较与旧机制

| 方案 | 描述 | 决议 |
|---|---|---|
| v0.5 | 三个 learnable sam_queries + template q + band_embed，Gaussian centers 1/6,1/2,5/6（可学习），固定 width=.18，masked softmax，W:[B,3,C]，I=WX | 对照，非真实三波段 |
| 去高斯软投影 | 独立 masked attention 全波段合成3通道 | 对照 |
| Pair软投影 | Z/X联合生成共享W_t，逐帧重算Z | 对照 |
| A | 共用 HiViT Group1 | 对照，输入重复 |
| B | 单排名Top12，前9给HiViT、后3给SAM | 对照，SAM排名受限 |
| C | 共享描述符，独立两个相关头，Top9/Top3 | 主方案 |

原 v0.5 代码 `sst_samtrack_v03/spectral.py`、`sst_samtrack_v04/spectral.py`：`sam_logits=einsum('bkd,cd->bkc',sam_queries+q,band_embed)/sqrt(d)`，减去固定宽度位置先验，mask+softmax；`sam_image=einsum('bkc,bchw->bkhw',weights,cleaned)`，template 权重复用；实际训练权重未读取，不能给出真实波段偏好。新版本删除主路径 sam_queries、sam_center_logits、sam_weights、高斯 width，改 sam_indices；不删除旧版本。SAM 3→3 Conv1x1 可选恒等初始化，预训练归一化保留；真实三波段输入不等于 RGB，适配必要性待测。全波段深层注入继续保留。

### 5.4 Template 缓存

初始化缓存第一帧原生 crop、mask、域、独立描述符/无 Search 依赖 native 和 identity tokens。每帧重新生成 Z/X 两套分组索引，重算依赖该分组的 Z HiViT stem 和 SAM Hiera 特征；任何 pair-conditioned ViPT/BSSA 特征不得假装可缓存。禁止将上帧预测框当作新模板或用固定更新周期。重算开销实测。

## 6. BSSA：深层双向互补与同步适配

两个主要交互阶段，HiViT 可继承 block5/12，ViPT 参考 stage2/4（核对实际层数），SAM Hiera Tiny 按真实 stage 输出定位，必须把注入后的张量送入后续 Hiera block 和 FPN，而非只修改最终输出。每个阶段保留 Z/X 的位置及来源，使用独立 LN、Linear、位置编码、MHA、输出投影、Residual、FFN；异构 token 数允许不同，逐位置融合才做真实网格对齐。

```mermaid
flowchart LR
 V[HiViT G1/G2/G3] <--> S[ViPT Full-band hub]
 S <--> A[SAM Hiera stage]
 V -. optional direct .-> A
 A -. optional direct .-> V
 V --> V2[Next HiViT blocks]
 S --> S2[Next ViPT blocks]
 A --> A2[Next Hiera blocks + FPN]
```

| 方向 | 信息 | 默认 |
|---|---|---|
| ViPT→HiViT | 未选波段、材料判别、连续 HiViT correlation tokens | 必须 |
| HiViT→ViPT | 模板搜索目标判别；保留3组 token，不先 mean | 必须 |
| ViPT→SAM | 完整光谱及连续 SAM correlation tokens，真实中间层注入 | 必须 |
| SAM→ViPT | 层次化空间信息、结构 | 必须 |
| SAM↔HiViT | 直接空间/身份互补 | 后部独立消融，初始不叠加 |

同一阶段读取同一快照，先计算增量再统一更新，避免循环覆盖：

```python
v0, s0, a0 = visual, spectral, sam
# CA 内含 LN、Q/K/V/输出投影及 FFN；各 delta 与对应输入同形
dv = spectral_to_visual(v0, s0)
da = spectral_to_sam(a0, s0)
ds = visual_sam_to_spectral(s0, v0, a0)
visual, spectral, sam = v0 + dv, s0 + ds, a0 + da
```

原则：S→V、S→A 使用原始全波段及分支相关连续表征；V/A→S 使用独立来源 embedding 和标准 attention 联合映射，不能用固定加权比例或可靠性 gate。每组共享交互主体参数并附加 band identity；SAM 也带身份编码。冻结 backbone 参数不等于 no_grad 整条路径；内部 adapter 后的冻结 block 必须保留反向链路。初始冻结 HiViT、ViPT、SAM主体，训练 descriptor、相关头、native encoder、PEFT、BSSA/CSTP/USSTD/Head；保留原始预训练 mapping、strict resume、冻结参数 hash。分阶段适配避免小数据过拟合。

## 7. CSTP：三组、多源、隐式因果时序

每组4个 Query，3×4=12个 latent token，不因 SAM 第四组增加到16。Group-specific spectral token 用各组视觉与真实 band identity 对原生波段特征做 cross-attention，而非简单广播。同帧12 Query 允许跨组 self-attention，当前 Query 可访问全部历史12 token、独立初始 identity、当前三组视觉、native/ViPT、SAM；不把 Group1 不同帧等同于同一光谱身份。采用标准递归 Transformer state，`H_t=Decoder(Q_t,[Z,V_t,S_t,A_t,H_{t-1}])`，初始从模板身份和 learnable slots 产生；固定形状、无分数决策、无框坐标输入。Band identity 由三个有序索引 embedding+MLP 生成并注入 group/SAM features。训练按 slot 顺序逐个 Search 调用同一 step，跨3帧保留梯度；推理连续逐帧、state detach，永不按3帧重置；历史严格不看未来。真实 frame IDs 可用于数据排序/断言，不依赖绝对帧号。旧 FIFO 作为独立对照：3 Search 时 history2；递归不设 FIFO 长度。递归可能漂移，长序列评估并与 FIFO 公平对照。

```mermaid
flowchart LR
 Z[Stable template] --> H1[State step 1]
 X1[Search1 all branches] --> H1
 H1 --> H2[State step 2]
 X2[Search2 all branches] --> H2
 H2 --> H3[State step 3]
 X3[Search3 all branches] --> H3
 H1 --> D1[USSTD + box1]
 H2 --> D2[USSTD + box2]
 H3 --> D3[USSTD + box3]
```

## 8. USSTD：统一且强大的预测解码器

核心不是增加预测头数量，而是让密集搜索 Query 主动获取多源特征。三个组 `[B,G,N,512]` → permute `[B,N,G,512]` → reshape `[B,N,G*512]` → LN+Linear(1536→256)，动态配置 G，保留 Group identities。分别投影 native、增强 ViPT、增强 SAM2、稳定 template、CSTP 12 token，附 source/type/2D position/band identity 编码；保留三组原始或增强特征的直接输入，避免只使用提前融合结果。以标准 `TransformerDecoderLayer(batch_first=True,norm_first=True,activation='gelu',d_model=256,nhead=8,dim_feedforward=1024,dropout=.1)` 两层+最终 LN，self-attention+multi-source cross-attention+FFN。memory mask 仅用于真实 padding。联合 memory token 数差异可能导致短时序源被忽视，监测各源梯度/消融；分源 cross-attention 后统一投影作为独立对照，不设置人工比例。必要时保留标准残差，避免多层弱 scale。原 spectral matcher/重复 late fusion 在新主路径删除，保留旧版。

```mermaid
flowchart TD
 G[3 groups + identity] --> Q[Dense query: G*512 to 256]
 N[Native and enhanced ViPT] --> M[Source-specific LN + projection + embedding]
 A[SAM enhanced] --> M
 Z[Template identity] --> M
 T[12 temporal tokens] --> M
 Q --> D[2 Transformer Decoder layers]
 M --> D
 D --> P[16x16 semantic grid]
 F[Real high-resolution SAM/HiViT lateral] -. optional .-> U[FPN refinement to 32x32]
 P -. optional .-> U
 P --> H[One dense center-size-offset head]
 U --> H
 H --> B[Argmax + box regression]
```

初版 stride16，256 search→16×16=256 locations；增强对照 stride8，真实 stride8 特征经 lateral 1×1 Conv + 上采样 + 3×3 Conv，32×32=1024 locations。单纯插值不能恢复真实细节。预测头标准 shared conv + decoupled center/size/offset；GroupNorm（例如8 groups，通道可整除）适合小 batch，和旧 BN 独立对照。训练 GT-center 回归从 GT 中心网格 gather size/offset，仅 supervision，绝不输入模型；分类 heatmap Focal，box GIoU+L1，偏移与宽高合法性统一契约。推理只用 argmax score 与对应回归，禁 Hann/固定 margin 修正/置信度筛选/框融合。标准裁剪仅保证合法边界；固定搜索范围可能无法恢复出界目标，不承诺完全遮挡/出视野恢复。训练与测试 stride、heatmap 和回映射必须一致，不能仅改 head。

## 9. 张量契约、训练与资源

| 项 | 默认张量/参数 |
|---|---|
| Template / Search | [B,25,128,128] / [B,3,25,256,256]；15/16/25 mask |
| HiViT indices / SAM indices | [B,3,3,3] / [B,3,3]（B,T,G,K / B,T,K） |
| Group Z/X | 每步 [B,3,3,H,W]；Z64/X256 tokens |
| Group features | [B,T=3,G=3,N=256,Dv=512] |
| Native / group spectral | [B,3,256,128] / [B,3,3,256,128] |
| SAM main grid | [B,N_a,256]；真实多尺度另存 |
| Group query / state | [B,3,3,4,D] / [B,12,256]（统一 latent dim 可投影） |
| Decoder | 256 dim, 2 layers, 8 heads, FFN1024, dropout .1 |
| Correlation / interaction | 32/8 heads；256/8 heads，两阶段 |
| Train | 30 epochs, AdamW LR1e-4, WD1e-4, GIoU2,L1 5,Focal1,CG1 初始；batch4 pilot，梯度裁剪 .1，LR drop24 继承并核验 |
| Data | 1/3, template128 factor2 jitter0; search256 factor4 center jitter3.5 scale jitter.5；MAX_SAMPLE_INTERVAL400 |

训练非连续、同序列、按时序排序、不重复采样优先；围绕各 Search GT 扰动裁剪，所有3帧均监督并按 B×T 正确归约。测试连续 OPE，首帧 GT 初始化，之后只用上一预测中心裁剪，禁止未来信息与 GT 泄漏。损失 `L=Focal+2 GIoU+5 L1+lambda_cg*(Lcg_v+Lcg_a)/2`，可选连续 heatmap BCE 替代旧匹配 heat>0.5，但主版本不加独立 matcher；不使用 mask pseudo-label、reliability/consistency 强制、运动轨迹先验等。后续训练辅助生成/重建任务（TGTrack思想）仅候选。Band dropout 需验证旧 Conv3D 连续 triplet 约束与至少9有效波段，不可随意破坏 mask；强度扰动/随机遮挡/context dropout 仅独立实验。

Group×Search 从2×4=8变3×3=9（+12.5%），Search数-25%；HiViT 参数共享但计算/激活增加，SAM/ViPT单帧重算模板也增加；不等价于总 FLOPs 或显存。单卡24GB先 B1/B2/B4 真实 pilot；BF16/grad accumulation 到有效16单独检查；不默认 B16 可运行。记录峰值 allocated/reserved、同步端到端 FPS、FLOPs、参数、实际吞吐，训练不可覆盖现有 run。

## 10. 工程落地与验收

建议独立 `sst_samtrack_v06/`：`config.py, model.py, structures.py`；`nsra/{band_descriptor,spectral_correlation,dynamic_grouping,band_embedding,native_spectral}.py`；`bssa/{cross_attention,synchronous_interaction,hivit_adapter,vipt_adapter,sam_adapter}.py`；`cstp/{group_query_encoder,causal_transformer}.py`；`usstd/{feature_alignment,unified_decoder,spatial_refinement,dense_head}.py`。可按仓库实际结构合并简单文件，避免空壳。最小接入 `lib/train/actors/sst_samtrack.py`、配置、builder、测试 parameter/tracker、online、sampler、trainer、checkpoint、metrics；旧 v0.4/v0.5 入口、logs、weights、data、环境、输出不变。搜索硬编码 G=2/T=4、Linear(2*512+128)、固定 group unpack，不能机械全局替换数字。严格区分训练与在线接口，同一 step，输出 `pred_boxes, score_map, size_map, offset_map` 及可微 cg；保留统一坐标契约。配置全部注册并可验证，不能仅创建不生效 YAML。

| 验收 | 必须证据 |
|---|---|
| 原生 mask/三域 | 15/16/25 真样本；padding 改值不影响合法输出；空 mask 明确报错 |
| 动态分组 | 3×3和1×3、无非法索引/组内重复、Z/X一致、允许跨分支重合、逐 Search 动态 |
| 输入独立 | 固定原生输入，改变 group index 不改变独立 native 输入/上游特征；BSSA后变化正常 |
| 训练梯度 | 两个相关头在 cg 及连续路径分别有梯度；3 Search、所有 adapter、USSTD 各源有效；冻结 hash不变 |
| 因果/online | 扰动未来 Search 不改过去；相同 crops eval 联合/逐步 parity；首帧与长序列状态固定 |
| 预测 | grid/stride/offset/坐标回映射、边界/小目标、无 NaN/Inf、正宽高、不读 GT |
| 复现 | checkpoint strict save/resume/optimizer/seed、CPU smoke、GPU B1/B2/B4、100-step overfit、200 pilot、三域在线 |
| 规范 | 禁可靠性阈值、Hann、Reference Box、伪造数据；记录来源、版本、命令、真实日志、阻塞 |

## 11. 实验矩阵与实施顺序

| 系列 | 独立训练配置（除被测因素外保持一致） |
|---|---|
| H 超参数 | 2G4T、2G3T、3G4T、3G3T（最终默认）；说明固定样本/步数时 Search监督量不同 |
| G 动态分组 | 旧模板投影、CSSTrack动态、+band identity、+跨组时序 |
| S SAM 输入 | S0旧高斯软投影、S1无高斯软投影、S2共用Group1、S3统一Top12、S4独立Top3+cg、S5+连续路径、S6+3→3 adapter；其他分支固定 |
| B 交互 | B0仅末端USSTD、B1 S→V、B2 S↔V、B3 +S→A、B4 +S↔A（默认）、B5 +V↔A、B6 多源CSTP；明确所用基线 |
| D 解码来源 | Group+template基线；分别加 full-band、SAM、temporal；完整与逐源去除（重新训练），native/ViPT跳连亦可测 |
| E 解码增强 | 旧 Head vs USSTD；predicted vs GT-center；BN vs GN；Hann仅旧版对照；stride16 vs真实stride8 |
| T 时序 | 无时序、FIFO、递归；group-only vs多源；长序列/非连续采样 |

所有结果列 AUC/DP20/OP50/OP75/域级/参数/FLOPs/FPS/显存，未运行标 NOT RUN，不能填预期分数。分阶段：P0 归档基线和公平控制；P1 先用旧前端验证 USSTD，保持新版本独立；P2 三组/三Search与方案C；P3 两阶段BSSA真实中间注入；P4 CSTP多源递归；P5 完整训练及消融、可选stride8；前轮 V6.0–V6.4 的拆分是实验里程碑而非必须独立发布。完成100-step/pilot等门槛后才允许正式训练，不中断现有测试进程。最终结构是否优于 v0.5 由实验决定。

## 12. 配置草案（必须按实际 schema 注册）

```yaml
DATA:
  MAX_SAMPLE_INTERVAL: 400
  TEMPLATE: {NUMBER: 1, SIZE: 128, FACTOR: 2.0, CENTER_JITTER: 0, SCALE_JITTER: 0}
  SEARCH: {NUMBER: 3, SIZE: 256, FACTOR: 4.0, CENTER_JITTER: 3.5, SCALE_JITTER: 0.5}
MODEL:
  V06:
    ENABLED: true
    C_MAX: 25
    NSRA: {HIVIT_GROUP_COUNT: 3, SAM_GROUP_COUNT: 1, BANDS_PER_GROUP: 3, GROUPING: independent_dynamic, CORRELATION_DIM: 32, CORRELATION_HEADS: 8, FULL_BAND_BRANCH: true, BAND_IDENTITY: true, CONTINUOUS_PATH: true}
    BSSA: {STAGES: 2, DIM: 256, HEADS: 8, PEFT: adapter, SPECTRAL_SAM_INJECTION: true, SYNCHRONOUS: true, DIRECT_HIVIT_SAM: false}
    CSTP: {QUERY_COUNT_PER_GROUP: 4, DIM: 256, HEADS: 8, CROSS_GROUP: true, CAUSAL: true}
    USSTD: {DIM: 256, DEPTH: 2, HEADS: 8, FFN_DIM: 1024, DROPOUT: 0.1, SPATIAL_REFINEMENT: false}
    HEAD: {TYPE: anchor_free_center, NORM: group_norm, STRIDE: 16, REG_SUPERVISION: gt_center}
TRAIN: {BATCH_SIZE: 4, EPOCH: 30, LR: 0.0001, OPTIMIZER: ADAMW, WEIGHT_DECAY: 0.0001, GIOU_WEIGHT: 2.0, L1_WEIGHT: 5.0, CG_WEIGHT: 1.0}
TEST: {USE_HANN: false}
```

以上为设计与决策记录；没有修改模型代码、启动训练、生成虚假结果或公开私有仓库。此前各轮示意图中的数值、索引和结构图不是实验输出；本文件将重复交互式图示转为静态可复现 Mermaid 和表格，保留实质信息而非原UI样式。
