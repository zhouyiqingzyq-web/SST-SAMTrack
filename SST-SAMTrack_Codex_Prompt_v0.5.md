# SST-SAMTrack v0.5 全面源码改造与 HOT2023 实验实施任务书

> 使用方式：将本文完整交给能够访问现有工程及训练服务器的 Codex。本文是实施提示词，不是已完成的源码、训练或性能报告。
> 基线仓库：https://github.com/zhouyiqingzyq-web/SST-SAMTrack.git
> 分析时基线：main / b67f2017a7ed5632ef7599596a804607183a2619。以执行时实际 git 状态及源码为准，先审计差异，不擅自回退。
> 当前基线：v0.4 implicit_slot + SCFA。新候选命名 v0.5 SSTD（Spectral–Spatial–Temporal Decoder）。
> **最高优先级数据协议：HOT2023 官方 training 全部训练；官方 validation 完整在线测试；不划分内部验证集。**

---

## 0. 你的角色与最终目标

你是一名熟悉 PyTorch、ViT/HiViT、SAM2.1、单目标跟踪、原生高光谱数据、多域联合训练和 GPU 工程部署的高级科研工程师。请在现有 SST-SAMTrack 工程基础上进行真实源码修改、调试和严谨验证，而不是仅输出研究建议、伪代码或空壳模块。

当前 HOT2023 测试性能偏低。已有模型具备 Implicit TCSA、双组共享 HiViT、ViPT Spectral ViT、BSSI、SAM2 Spatial Prior、SCFA、Group Fusion、Spectral-enhanced Query 和 Slot-prefix SCTM，但预测头前的表达整合相对简单，可能存在光谱组过早压缩、目标身份约束不足、深层光谱及空间先验贡献弱、训练时序与在线时序不一致、预训练特征分布失配等问题。它们是**待验证的假设**，不应直接判定为已证实的低性能原因。

研发主线：
1. 先审计现有实现与真实实验结果，恢复可信的 full-training 基线；
2. 优先完善预测头前的模板条件、空间—光谱—时序解码融合；
3. 保留原生光谱和多组跟踪特征，强化目标身份、光谱匹配及历史信息利用；
4. 完善 SAM/HiViT/ViPT 的高光谱适配、三域归一化及训练监督；
5. 以逐级可控实验而非堆叠模块，找到真正有效的改造；
6. 形成可训练、可在线推理、可复现、可消融、可用于论文撰写的 v0.5 工程。

不得引入借用未来测试帧、测试 GT、针对测试集硬编码调参、伪造结果、凭空声称性能提升等行为。

## 1. 工程保护与版本管理（必须）

- 首先执行 git status、git log -1、git branch，检查 AGENTS.md、README、环境、现有未提交修改；保留用户修改。不覆盖 v0.2/v0.3/v0.4 legacy、implicit_slot、SCFA 的代码、配置、checkpoint、日志、数据划分记录、正在运行的训练/评估。
- 建议新建独立 v0.5 模型目录 sst_samtrack_v05/；可调用稳定的 v0.4 公用组件，但新增可选逻辑不改变旧默认行为。若采用 v0.4 可选 revision，必须提供独立 checkpoint metadata 和严格旧模型回归；优先独立 v0.5。
- 新 YAML、模型类型、输出目录、checkpoint 文件名、评估 save_name 全部独立。禁止覆盖旧 checkpoint 或将不同模型结构的权重混作 resume。
- 旧完整 checkpoint 按其原保存配置 strict=True 重建；新模块启用时独立初始化或明确 warm-start。迁移部分权重与断点恢复是两回事，禁止用 strict=False 掩盖缺失项。
- 修改代码前先输出实际工作树、模型入口、数据入口、预训练映射、优化器、评估器、已有任务状态及变更计划。非阻塞问题可继续；数据泄漏、checkpoint 不匹配、GPU 资源冲突必须先处理。
- 不擅自停止别的训练或评估任务，不占用他人 GPU，不删除实验输出，不上传数据、权重、私有研究内容至外部仓库。除非用户授权，不推送远程 main 或启动可能与现有任务冲突的长训练。

## 2. 参考项目、源码与借鉴边界（必须）

优先阅读已存在本地源码，再访问官方仓库。记录实际 commit/hash、文件路径、类、函数、许可证与复用方式。不能只读论文摘要就声称移植了官方模块；若公开仓库仅有结果文件，明确标记“论文思想参考，独立实现”，不虚构文件与权重。保留源许可，不将不兼容代码直接复制到私有项目。

| 参考来源 | 具体阅读位置/内容 | v0.5 借鉴重点 |
|---|---|---|
| 本工程保留的 CSSTrack；官方 https://github.com/hscv/CSSTrack | lib/models/csstrack/csstrack.py 中 BandSelection、SSTAttentionFusion、CSSTrack.forward/forward_head，lib/models/layers/transformer_dec.py，原 Actor | 组级自回归目标 Query、延迟融合、静态—动态交互、组特征 concat + Conv 投影；保留定位接口 |
| AQATrack CVPR 2024 https://github.com/GXNU-ZhongLab/AQATrack ，https://arxiv.org/abs/2403.10574 | 实际仓库中的 autoregressive query、temporal attention、STM、Center Head、预训练加载 | 模板条件与动态 Query、空间时序融合，不直接移植不匹配的 decoder weights |
| DaSSP-Net PR 2025 https://github.com/hscv/DaSSP-Net ，DOI 10.1016/j.patcog.2025.111389 | lib/models/vipt/domain_adapter.py、vit_ce_prompt_all.py、ostrack_prompt.py；检查 Prompt_block_New、FusionModule、Jing_conv_task 及其调用位置 | 多阶段光谱 Prompt 与域特定适配、共享参数、预训练主干冻结策略 |
| ViPT CVPR 2023 https://github.com/jiawen-zhu/ViPT | 官方 prompt、backbone、训练参数筛选 | 低参数 Prompt/Adapter/LoRA、对齐预训练特征分布 |
| SpectralTrack TIP 2025 https://github.com/YZCU/SpectralTrack ，DOI 10.1109/TIP.2025.3569479 | 论文的 template-bridging search adapter、extraction-matching-interaction、memory perception；先核验是否有代码 | 模板显式参与搜索特征适配及历史目标身份维护 |
| ProFiT ISPRS JPRS 2025 https://github.com/YZCU/ProFiT ，论文 https://www.sciencedirect.com/science/article/pii/S0924271625001893 | FAFM、TEIM、TFM、TD；仓库若只有结果则不宣称源码已移植 | 多层特征细化、模板增强交互、Token Fusion、时序 Decoder |
| SSF-Net TIP 2025 https://github.com/hzwyhc/hsvt ，DOI 10.1109/TIP.2025.3572812 | SAFM、SAAM、SAAL，核实实际开放内容 | 模板—搜索光谱匹配、预测前光谱响应及辅助监督 |
| SSTtrack Information Fusion 2025 https://github.com/YZCU/SSTtrack ，DOI 10.1016/j.inffus.2024.102658 | MGA、SSA、TCA、SSTFM | 静态与动态光谱空间条件的互补融合 |
| MMF-Net https://github.com/hscv/MMF-Net | 材料引导多视图特征融合 | 光谱组间互补性与材料判别 |
| DRSST-Net ISPRS JPRS 2026 https://github.com/hscv/DRSST-Net ，DOI 10.1016/j.isprsjprs.2026.04.052 | 光谱冗余抑制、上下文 SST modeling | 仅作为后续高阶时序和冗余处理参考；本轮不默认加入 Mamba/MoE |
| SAM2.1 https://github.com/facebookresearch/sam2 | Hiera、FPN、图像归一化、源码及权重版本 | 验证现有 image encoder/FPN；不默认加入 mask decoder 或原生视频 memory |

本工程重点审查：
- sst_samtrack_v04/{model,spectral,spectral_vit,hivit_stage,interaction,implicit_temporal,spectral_sam_adapter,config}.py
- sst_samtrack_v03/{sam_prior,pretrained,query_temporal,spectral}.py
- sst_samtrack/{head,temporal,online,data,geometry,pretrained}.py
- lib/config/sst_samtrack/config.py、lib/train/{base_functions,train_script}.py、lib/train/actors/sst_samtrack.py、lib/train/data/{sampler,processing,loader,transforms}.py、lib/train/dataset/{hot2023_native,hsi_sequence_native}.py
- lib/test/tracker/sst_samtrack.py、lib/test/parameter/sst_samtrack.py、lib/test/evaluation/{datasets,sst_hot2023dataset,tracker}.py
- tracking/{train,test_epoch}.py、tools/{summarize_epoch_metrics,monitor_epoch_eval,verify_v04_real,verify_v04_scfa_identity}.py
- experiments/sst_samtrack/v04_hot2023_implicit_slot_scfa_b4.yaml
- docs/v04_scfa_revision/*、docs/v04_tcsa_sctm_revision/*、docs/v04_multidomain_data_report.md、docs/v04_pretrained_weight_report.md、docs/v04_hot2023_train_manifest.json

交付 docs/v05/reference_source_audit.md：每个引入模块给出来源、版本、实际函数、借鉴方法、改造差异、张量契约、许可证与未验证内容。

## 3. P0：真实结果及完整链路审计

先不要盲目增加网络。查看本机所有 HOT2023 既有训练结果、测试结果、每轮日志、checkpoint 元数据及 output/v04_hot2023_implicit_slot_scfa_b4_gpu2/ 下的 SNAPSHOT_README.md 与 scfa_non_checkpoint_2026-12-13_2036.tar.xz（若存在）。先校验 SHA-256、列出成员、拒绝绝对路径/上级路径/危险链接，再解压到新诊断目录；不覆盖原输出或解压未知可执行文件。

1. 按版本、YAML、checkpoint hash、epoch、训练样本数、数据协议区分 legacy、implicit_slot、SCFA，不混合指标；区分 Pilot、正式测试、训练 IoU、Oracle 诊断。
2. 提取正式 HOT2023 ALL/VIS/Red-NIR/NIR 的 AUC、DP@20、OP50、OP75、每序列曲线、预测框、失败帧、训练 loss/IoU、学习率。若无文件则标 NOT AVAILABLE，不捏造指标。
3. 检查原有 ALL 聚合是按序列均值还是按帧/域均值；使用官方兼容的原评价代码和一致的阈值/GT 可见性/坐标处理，报告聚合规则。
4. 验证模板/搜索裁剪、GT 坐标系、mosaic 解码、4×4/5×5、16-bit PNG 的值域、padding mask、domain ID、数据归一化、Hann window、bbox 映射、边界裁剪、第一帧初始化；核验无逐帧测试 GT 泄漏。
5. 逐模块记录 feature shape、均值/std、L2 norm、残差比 norm(delta)/norm(base)、梯度范数、Group Fusion 组权重及熵/组间 cosine、Attention 熵、Query 多样性、各分支参数更新、SCFA alpha/SAM 注入 alpha/SCTM alpha/gamma/beta。
6. 只在 training 序列上做 Oracle Search 对照（以当前 GT 邻域裁剪诊断定位能力）和正常 previous-prediction crop 对照；Oracle 不作正式测试、不用于宣布精度。定位弱与在线漂移分开诊断。
7. 给出原 v0.4 的 full-training 数据对照重训配置；旧内部拆分结果只能作为历史参考，不能与 full-training v0.5 直接宣称公平性能增益。

输出 docs/v05/baseline_and_failure_audit.md 与机器可读诊断 JSON。不把 SCFA 输出微小或梯度小直接等价为性能退化；先验证干预效果。

## 4. P0：HOT2023 数据协议（硬性要求，覆盖历史文档）

**官方整个 training 全部用于训练，validation 只用于测试，不再生成或使用训练内部 val。**

历史 v0.4 manifest 将 training 的 109 条分成 99 条内部 train 和 10 条内部 val。本轮必须取消新 v0.5 和 full-training 对照中的这一拆分；保留旧 manifest 以兼容旧实验，不覆盖、删除旧文件，不影响旧训练任务。

| 域 | 原生波段 | 官方 training 序列 | 官方 training 帧数（历史审计） | 官方 validation 序列 | 官方 validation 帧数（历史审计） |
|---|---:|---:|---:|---:|---:|
| Red-NIR | 15 | 15 | 6412 | 11 | 3500 |
| VIS | 16 | 54 | 18896 | 46 | 20074 |
| NIR | 25 | 40 | 8239 | 30 | 4856 |
| ALL | — | 109 | 33547 | 87 | 28430 |

以上为已知快照，执行时重新扫描真实数据目录；数量不一致应定位原因并报告（不默默过滤序列）。若根目录存在备份、文件格式变化或损坏，先验证，禁止编造序列/GT、截断帧或用 validation 补齐训练。

### 4.1 数据加载改造

- 真实路径优先核验当前环境变量及 local.py。历史路径为 /data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/{training,validation}，不要依赖不可移植绝对路径；支持环境变量和配置显式给出 train_root/test_root。
- 新 manifest 建议 docs/v05/hot2023_full_train_manifest.json，明确协议 official_full_train、所有训练域、序列名、帧数、GT、根目录、mosaic 格式、radiometry 和 SHA-256。根目录和 domain/sequence 联合作为唯一 ID；不同域同名序列不可误去重。
- v0.5 train loader 只读取官方 training 下三域全部 109 条；训练时抽样可按域平衡（默认 1:1:1），但所有序列均有非零采样概率；记录每轮/累计各域和序列曝光，不要误称每个 epoch 读取所有 33547 张图像。可实现 deterministic shuffled sequence coverage/均衡采样选项，使所有合法序列在每轮得到覆盖，同时保留随机采样和原 crop 逻辑。若仅随机覆盖，则报告实际覆盖。
- 不构建内部 val loader；检查 Trainer 对 train-only loaders 的处理，明确关闭 VAL_EPOCH_INTERVAL 对应的训练期验证逻辑，而不是以 official validation 替代内部 val。给出 YAML 中实际生效的配置，必要时新增 TRAIN_ONLY/FULL_TRAIN 协议开关并测试。在新路径中不得实例化会读取 validation 图像的训练 loader。
- 官方 validation 只通过独立 online evaluation runner 加载全部 87 条。允许在事先定义的 epoch 集合（默认 1–30 每轮保存、固定 10/20/30 正式测试，若用户另要求每轮测试则提供独立 monitor）离线评估。将所有指定 checkpoint 的结果如实记录，不以官方 validation 调参或挑选最佳轮次后再称为无偏最终结果；主结果预先确定为 ep0030 或预先定义轮次。测试阶段只有第一帧 GT 用于初始化，其余 GT 仅由评价器读取。
- 验证训练/test 根目录 disjoint、域内序列范围、名称冲突及重复文件，检查帧数和 GT 行数。相同名称不一定是同一视频，应报告重复名称及实际检测结果，禁止未经证据删去全部同名序列。
- 15/16/25 波段保持原生有效数据并 padding 到 Cmax=25，band_valid mask、domain_id、frame_ids 均准确贯通。混合 batch 必须可用。不要做伪造波长对齐；传感器波长元数据缺失时明确记录。
- 零面积/不可见帧适配继承 sampler/评价器的合法机制；不可误把所有含不可见帧的视频丢弃。禁止修改官方 GT。

### 4.2 稀疏时序样本

保留 1 Template + 4 稀疏 Search 训练；不强制改为连续视频训练。current sampler 的 random.choices 可能导致乱序、重复，且 HOT2023 dataset.get_name() 不是旧 hsi3d_native/hsi_native 分支，需要修复真实帧 ID 的传递。

- 在抽样阶段保留真实 template/search frame ids；默认在可见候选足够时无放回采样，再按真实 frame id 升序组织 Search。候选不足时允许重复/明确 valid mask，去除重复历史关联，不把不同 slot 等价成不同真实时间。不得将 id 与图像、bbox、mask、增强结果错位。
- 所有当前帧只访问真实时间更早的有效历史、限定 history=3；同帧重复不能作历史。真实相对帧差作为可选 time bias，但初期保持为关闭对照、再独立验证。支持短间隔/长间隔混合稀疏采样，保持 MAX_SAMPLE_INTERVAL=400 基线；以配置控制分布，不按测试结果手工挑帧。
- 训练可并行提取所有 T 个空间光谱特征；历史 attention 必须 prefix + frame-id causal mask；不将未来帧的 pooled query、归一化统计、共享跨帧状态意外写入当前推理状态。dropout 仅训练有效。
- 实现 T=1、T=2、T=4、empty/partial memory、重复帧、不同 batch 样本隔离的单测。训练时 GT 仅用于合法 crop 和监督，不作为 v0.5 decoder 直接输入。

## 5. v0.5 模型设计总览

保持 AQATrack HiViT 主导目标判别、ViPT 深层原生光谱、SAM2.1 Hiera/FPN 提供空间先验、Implicit TCSA、BSSI、可选 SCFA。中心思路是“保留组级表征—模板引导交互—组感知历史建模—静态/动态后融合”，不是在已压缩的 fused token 后盲目增加大型 Transformer。

```mermaid
flowchart TD
 Z[Native HSI Template] --> A[Implicit TCSA and domain adaptation]
 X[Native HSI Search] --> A
 A --> H[Shared HiViT G groups]
 A --> V[Native spectral ViT]
 A --> M[SAM2.1 prior]
 H <--> B[BSSI stage 1 and 2]
 V <--> B
 M --> C[SCFA optional]
 C --> B
 B --> F[Retain group tracking tokens and native spectrum]
 F --> D[Template-conditioned group interaction and spectral matching]
 D --> Q[Group-aware spectral-enhanced target queries]
 Q --> T[Causal slot/frame-id temporal decoder]
 D --> L[Static-dynamic late fusion and local refinement]
 T --> L
 L --> P[Original 512-channel Center Head]
 P --> O[Current bbox]
 O --> K[Append valid pre-temporal target tokens]
```

### 5.1 张量契约（固定默认尺寸）

B=外层样本数，T=4 搜索槽位，G=2 光谱组，P=每组 4 个 target query。
- Z [B,25,128,128]；X [B,T,25,256,256]；band_valid [B,25]；domain [B]；frame_ids [B,T]、search_valid [B,T]。
- Z token 数 Nz=64，X token 数 Nx=256，stride=16。
- 保留 joint tracking features [B,T,G,320,512] 或明确等价 flatten；X dense groups Fg [B,T,G,256,512]。
- S_z [B,T,64,128]（若 pair-conditioned），S_x [B,T,256,128]；模板缓存 q_z [B,128] 与固定层级光谱特征。ViPT joint [B*T,320,768]，SAM prior [B*T,320,256]，不重复按 G 执行 SAM/ViPT。
- group-aware visual tokens Mv [B,T,G,P,512]；spectral tokens Ms [B,T,G,P,128]；history=3，每组最多 12 个历史 token；若跨组混合查询，则最多 24 个视觉 token 及其成对光谱 token，明确组身份和 mask。
- final feature [B,T,512,16,16]，flatten 为 [B*T,512,16,16] 送原 Center Head；保持 pred_boxes、score_map、size_map、offset_map 的旧契约及 Actor 的槽位排列。
- 对 1 Template + 单 Search 在线推理与 B>1/T>1 训练，公共 pair feature、Query、decoder、fusion、head 使用同一参数集合；避免按 T/G 索引交错。

## 6. P1：预测前基础融合改造（先实现、先测）

### 6.1 保留可回退基线

当前 NonlinearGroupFusion 对每个空间位置生成 G 个标量权重，进行 weighted sum，再加入 spectral residual。其语义明确但可能丢失组间通道差异。

新增独立 FusionMode：weighted（原路径）、concat_residual、spatial_channel_gate、cross_group_attn（后续选项）。默认先实现和验证 weighted 与 concat_residual，不同时堆叠所有融合策略。

F_base = sum_g a_g F_g + lambda R(S_x)
F_concat = concat(LN(F_1), LN(F_2), Project(LN(S_x)))
F_new = F_base + eta * Project2(GELU(Project1(F_concat)))

- 维度输出 512；可通过 bottleneck 或 1×1 Conv 控制复杂度。
- 使用原加权融合作为 residual 主路径，eta 初始化应可配置；新增分支可精确关闭、关闭时与原实现一致。启用时验证非零输出变化及可学习梯度。
- 选用 LayerNorm/GroupNorm 或合适的局部归一化，不能依赖测试 batch 统计；避免 B1 不稳定。
- 记录通道/组权重熵、梯度、组相似度，基于 training 诊断光谱组是否塌缩；不要强行施加与任务无关的组分离损失。
- 在 final 512×16×16 后加入可选轻量 DWConv 3×3 + pointwise 1×1 + residual local refinement，用于空间细节，不改变分辨率与 Head stride。

## 7. P2：模板条件驱动的 Group-aware SSTD（主要创新）

### 7.1 修改模型输出而非提前合并

在 BSSI、SAM Injection、HiViT 完成后，保留所有 G 组 Fg 以及 S_z/S_x，同时保留原 F_base 作为稳定分支与消融基线。不要把 group feature 先平均后再伪装成独立 G 组。

可新增特征包（dataclass/dict）：track_groups、template_spectral、search_spectral、template_condition、domain、sam_prior（可选）、group_weights。确保模板缓存不包含未来搜索帧，而 pair-conditioned template state 只与当前搜索相关。

### 7.2 Template-conditioned Cross-group Interaction

借鉴 ProFiT 的模板增强交互与 SpectralTrack 的 template-bridging 思路。使用固定 q_z 或共享投影后的模板光谱原型对组级搜索特征进行条件门控。可实现：
- 残差式 cross-attention：Q 来自 F_g；K/V 来自对齐的 S_x 或模板条件 token；
- 或更轻量的 condition gate（先实现），由 F_g、S_x、q_z、group embedding、domain embedding 产生空间/通道门控。
- 先用低维 bottleneck（参考 64/128/256）及轻量 projection，记录可训练参数和计算成本；避免每组都运行新的大型主干。
- 保持原 BSSI 的双向中间适配与预测前特征适配职责区分，避免重复操作；模块禁用时能复现原输出。

### 7.3 Group-aware Spectral-enhanced Query Encoder

从每个组单独提取对象 token，视觉/光谱联合 Attention；同一组的视觉与光谱 token 使用一致空间权重，保持空间对应。

Qv_g = Qv_learnable + Wv(q_z) + Ev_g
Qs_g = Qs_learnable + Ws(q_z) + Es_g
A_g = softmax(Qv_g K_v(F_g)^T / sqrt(dv) + beta * cos(Qs_g, K_s(S_x)))
Mv_g = A_g V_v(F_g)
Ms_g = A_g V_s(S_x)

- 默认每组 P=4，所有组共享主要 Query Encoder，仅组 embedding/条件不同；以 P 总预算为消融变量。注意 beta 非负可学习（沿用 softplus 思路），余弦归一化 eps 安全；注意力 FP32 softmax，AMP 下维度/finite 正常。
- q_z 来自隐式模板编码，不直接输入模板 ROI bbox；首帧 GT 仍用于 crop，这是跟踪标准协议。可选使用固定模板原型 token，但不能依赖每帧 GT。
- 审计 Query 是否关注目标、组间互补、同帧 4 queries 是否塌缩；若引入额外分散性/目标响应监督，必须单独开关、小权重、训练 GT 仅用于 loss，不强行添加未证实目标。
- 可比较固定 learnable Query vs template-conditioned Query、P=2/4、同组 Query vs 全组 Query；避免把 Query 数量翻倍带来的增益直接归结为分组机制。

### 7.4 真正的时序解码

保留原 SCTM 作为对照，新增 Group-aware Temporal Decoder；参考 CSSTrack 和 AQATrack 的组级 autoregressive query，但使用本工程稀疏训练契约，不能直接沿用假设连续帧/原权重的接口。

第一候选：当前组 dense F_g 与 S_x 查询历史同组 Mv/Ms，利用视觉相似性及光谱余弦偏置得到 D_g；同组历史更易解释，允许后续共享跨组 memory 作为独立对照。允许独立可选 recursive target-query interaction，使当前 query 读历史再生成 decoder query，但先完成非递归 prefix 版本，若引入递归需训练/在线一致、明确序列顺序及更新梯度。

- memory value 为历史预时序目标 token（默认，避免循环增强），与现有 online 相同；可选改成递归 token，必须是独立拓扑并验证。
- 真实 frame_id 约束 t_j < t_i，history bound=3；temporal age bias 可选，年龄归一化/分桶要覆盖稀疏训练及连续在线。
- 空 memory 精确 identity；全部无效行不调用全 -inf softmax；partial memory 只读有效 token，支持分组 mask 和 batch isolation。
- Online: 对当前帧 feature 先预测、后 append 当前 pre-temporal token，再更新 previous bbox；FIFO 只含过去帧，detach 防显存增长。无测试 GT 更新 memory。需要可靠性时优先可学习 soft gate，默认不引入人工阈值、额外检测器、重检状态机。
- 对比 parallel vs sequential online 时使用 eval、无 dropout、同样的裁剪输入/runtime history，检查中间特征及 head 输出 tolerance；不得把正常训练 BatchNorm/DropPath 差异误判为泄漏，且要确保 online 本身无未来依赖。

### 7.5 Static-Dynamic Complementary Late Fusion

借鉴原 CSSTrack SSTAttentionFusion 的静态空间特征 query 动态 tokens，再 concat 多组投影的思路。将最终合并推迟至 memory 建模后。

F*_g = F_g + Gate_g(F_g,D_g,S_x,q_z) ⊙ D_g_delta
F_dec = Proj(concat(LN(F*_1),LN(F*_2),Proj_s(LN(S_x))))
F_final = F_base + eta_dec * Refine(F_dec)

其中 D_g_delta 表示时序增量而非已经含 F_g 的 feature，避免 F_g 重复相加。若 D_g 为完整增强特征，则用 D_g-F_g 或等价融合。
- 输出保持 512×16×16。
- 推荐门控起始为保守可学而非永远固定 0.01；所有 mask/空 history 必须明确。没有时序历史时仍保留空间光谱融合能力，不能人为退化第一搜索帧的定位。
- 可选单层轻量跨组 attention 放在组间后融合处，不需要增加完整大型 ViT/Mamba。
- 与 E3 的早期 concat 融合严格区分，实现 two-group late fusion、early fusion、weighted 原版三种可选模式。
- 记录参数量、MACs/FLOPs（统计边界）、同步 FPS 与 peak CUDA memory。目标是提高实际定位表达而不是仅增加参数。

## 8. P3：显式模板—搜索光谱匹配

参考 SSF-Net 的区域级光谱相似性，但不能声称未经校准的神经特征余弦就是物理光谱角。

- 从缓存的模板 native tokens 或当前 pair 的 S_z 通过模板条件注意力池化得到 p_z [B,(T),128]。注意 S_z 与 S_x 必须在同一表示空间，使用共享投影/归一化，对齐 low-low 或 deep-deep；不要将浅层谱向量与未对齐的深层特征直接比较。pair-conditioned S_z 可用当前 Search，但不读未来/GT。
- R_s(i)=cos(Project(p_z),Project(S_x(i)))，得到 [B,T,Nx] 或 [B*T,1,16,16] 响应。可选多原型，通过可学习 query 聚合，不依赖显式人工 ROI。
- 首选 feature-level 引导：F_match = F_final + eta_match * sigmoid/calibrated_gate(R_s) * Proj_s(S_x)；或将 R_s 作为 Query logits additive bias，分别消融。
- 仅在特征路径有效后测试 response-level score fusion，先校准 logits/概率尺度，不直接乘两个未校准 score map；若启用，训练时损失与在线 decode must match，Hann window及 size/offset 索引保持一致。
- 额外可选 spectral matching loss：依据训练 GT 中心热图/正负区域监督 R_s 的目标判别，使用平衡 BCE/Focal/contrastive 等可解释损失，处理 padding/不可见帧与空正样本；默认权重为 0 作为首个对照，单独配置和记录每个 loss。不可使用 validation GT 作为输入或梯度。
- 若将来使用真实原生光谱计算 spectral angle，必须保留光谱 band mask、跨域同波段有效范围、原始辐射处理；当前无真实 wavelength 元数据时不声称物理跨传感器对齐。

## 9. P4：基础模型与高光谱适配完善

### 9.1 Implicit TCSA / 辐射归一化

保留三路输入：双组三通道投影、原生 HSI tokens、单 SAM 三通道投影。原生 Conv3D 3×16×16、stride 1×16×16、真实有效 triplet mask 与共享模板 q_z 保持；保留 15/16/25 波段 NaN padding isolation。
- 分域统计 training 全部有效波段的数据范围、均值/std/分位数、零值/饱和比例、伪彩色投影和输入 Token norm。旧的 1023 divisor 为基线；不能根据历史仅一张 VIS 最大值 387 就硬设 scale。
- 允许从官方 training 统计得到的 domain-aware normalization，保存 JSON/hash，训练与推理使用同一参数，禁止使用 validation 拟合归一化参数。对有效波段处理，padding 仍严格为 0/mask；保留 native radiometry、HiViT ImageNet norm、SAM 官方 normalization 的分离，避免重复归一化或色域强制错误。
- 检查 smooth-center group logits、每组/通道权重、组间 cosine、谱窗口有效 mask。允许轻量通道适配和域条件 LN，不制造没有波长的物理配对。
- 模板 q_z 在序列内部分缓存；根据我的需求不回退到直接从模板框提取目标/背景统计量。若实验引入 template prototype，应基于模板 crop 内 learnable attention。

### 9.2 BSSI/Domain Adapter

保持两阶段 HiViT/ViPT 同步和 group-shared spectral update。原 BSSI bottleneck=16，Q/K=visual、V=spectral；反向 Q=ViT、K/V=group pooled tracking。先检查梯度、特征变化和投影对齐。可选提高 bottleneck 32/64、替换 group mean 为 template-conditioned pooling，或在两处加 domain-conditioned residual norm/FiLM（gamma_d、beta_d）。每个变化单独控制，优先只改预测前融合验证。
- domain-specific 模块通过 per-sample domain id router，不用 batch 全部同域假设。混合 batch 的三个域都能获更新；只有出现的域更新是预期现象。
- 可参考 DaSSP-Net 多层 Prompt/域适配，但不直接复制 tensor layout 不一致的类，也不使用测试数据做跨域统计。

### 9.3 SCFA 与 SAM2
- 保持现有 SAM2.1 Hiera-Tiny + FPN 的图像空间先验，FPN 指定层 256 维，模板 8×8 与搜索 16×16，顺序与 native/HiViT 同为行优先。模板一次编码、Search B*T 一次批量编码，不按 G 重复。
- SCFA 以深层原生谱 S 为 Q、SAM prior P 为 K/V，template/search 分开。维度 64 bottleneck，保留 bias-free K 与 FP32 logits。严查非有限值、布局。
- 现有验证记录 SCFA Pilot 最末梯度 norm 1.24e-6、alpha=0 与 active 输出差异上限约 0.00044012；只能说明某次影响较弱，不能作为正式性能结论。检查不同 train batch 的 alpha、残差比、梯度和 SAM injection 前后响应。
- 分别比较残差初始化 0.01/0.05/0.1（独立实验），不无意义同时抬高所有系数；支持每层可学、有界 soft scaling 或归一化，避免破坏冻结主干输入。
- 增加可选 direct late SAM residual，将 SCFA-adapted P_x 用 LN 和 256→512 投影送入 SSTD final fusion（与原 SAM injection 分支单独消融）。以关闭状态精确等同旧路径，开启状态证明非零梯度及空间索引对齐。
- SAM encoder 冻结且 eval，但训练前向不可全部用 no_grad/detach，必须允许梯度回到 TCSA pseudo-color projection 与输入适配层。不得启用 SAM2 mask decoder、mask supervision、memory encoder/attention 后却称其已复用；若未来另做需新任务。

### 9.4 HiViT 和 Spectral ViT 深层适配

基线保持冻结 HiViT 20 main blocks 与 ViPT 4 Blocks、SAM 全冻结；原 Head 可训练。先完成纯 SSTD 对照，不将解冻与主结构混合。
- HiViT 可选后 2–4 blocks 低学习率微调，或对真实 Attention q/qkv 的 Q/V 切片使用低秩 LoRA（r=4/8 候选），检查实际层名与 qkv layout；不能假装存在 q_proj/v_proj。冻结原权重，关闭 LoRA 可恢复原输出来验收。先对照两种，不同时启用。
- ViPT 使用 native token 128→768 的归一化两层 MLP 适配对照（保留旧 Linear 路径），深层 768→128 对齐；VIT_DEPTH=4 首选，完整 12 层单独比较，8 层需新增并测试阶段切分及 checkpoint mapping，不能仅改数字。0 层可作 native-only 明确结构消融，检查无 ViT 时 BSSI 反向路径行为；不得以未加载预训练的 0 层冒充相同模型。
- ViPT RGB Patch Embedding、原 prompt/head 非当前 native branch，不能声称 50 keys 代表全部 ViPT 预训练特征；真实 checkpoint path/commit/hash、dtype/shape、期望与实际 keys、覆盖率和逐值核验须记录。AQATrack HiViT+Head 393 entries、ViPT 4-block 50 entries、SAM Tiny 162/162 为历史映射报告，不硬编码成所有新配置的唯一正确数字。
- optimizer 按预训练可更新层和新模块分组（推荐新模块 LR 1e-4、非冻结原 pretrained 小 LR 1e-5 为候选、Head 默认原 LR，LoRA 单独配置）。所有 requires_grad=True 参数恰好被纳入一次，冻结参数没有更新，训练() 不意外改变冻结模块 eval；保存参数组清单及真实 LR。
- 只比较受控单变量，禁止在没有证据时同时全面解冻三个基础模型。

## 10. P5：Center Head 与训练损失完善

优先保留继承 CSSTrack/AQATrack 的 CenterPredictor 512 输入、256 hidden、stride16 的 score/size/offset 返回，保留 AQATrack Head 预训练载入和原 bbox decode。不要为新 Decoder 突然更换 Head。
- 基线损失 2*GIoU + 5*L1 + Focal，4 Search 全部监督、保持原顺序及归一化。检查 Actor flatten 的 B/T 顺序、target_xywh/cxcywh/xyxy、heatmap stride 和 gt 坐标是否一致。
- 当前 Head.forward 默认从 score_map argmax 索引 size/offset，早期定位可能不准且 argmax 不可导。新增可选 GT-center regression supervision：只在训练 loss 计算中以真实热图中心位置 gather size/offset 或在合法近邻正样本位置提供 dense regression，用现有 gt_score_map 支持或独立训练路径；预测 score_map 与推理仍使用预测中心。明确区分训练监督与在线预测，不能把 GT score 传入测试。
- 至少保留原始 loss 模式、GT-center 模式；混合/课程方式为后续选项。比较早期 loss、中心/尺度/offset 误差、OP50/OP75；训练 loss 权重不要因测试结果手工调。
- 若 DP@20 正常而 AUC/OP75 低，才优先增加轻量局部细化、尺度/边界辅助监督；若两者均低，应优先验证特征判别、漂移、输入适配。
- 任何新增辅助 loss 必须可禁用、默认 0，记录量级梯度及显存影响；无 GT 进入测试模型 forward。

## 11. 建议源码组织（根据实际工程调整，不机械创建无用文件）

```text
sst_samtrack_v05/
  __init__.py
  config.py
  model.py
  feature_contracts.py
  fusion.py
  group_temporal.py
  spectral_matching.py
  adapters.py
  pretrained.py
tests/
  test_v05_data_protocol.py
  test_v05_fusion_contracts.py
  test_v05_temporal_causality.py
  test_v05_spectral_matching.py
  test_v05_resume_and_legacy.py
tools/
  audit_v05_hot2023.py
  diagnose_v05_features.py
  verify_v05_real.py
  summarize_v05_results.py   # 优先复用已有官方兼容 metric
experiments/sst_samtrack/
  v05_hot2023_full_baseline_b4.yaml
  v05_hot2023_full_fusion_b4.yaml
  v05_hot2023_full_sstd_b4.yaml
  v05_hot2023_full_sstd_match_b4.yaml
  v05_hot2023_full_sstd_scfa_adapter_b4.yaml
docs/v05/
  reference_source_audit.md
  baseline_and_failure_audit.md
  hot2023_full_train_manifest.json
  architecture.md
  tensor_contracts.md
  source_changes.md
  pretrained_and_trainability.md
  validation_report.md
  experiment_plan.md
  reproduction_commands.md
```

复用原 Trainer、Loader、Actor、数据几何、CenterHead、OnlineTracker、Evaluation Runner、metric 实现；改动共用入口处要回归旧版本。不要创建一个与现有主工程脱离的玩具 demo 代替正式入口。若修改 file layout，请输出实际变更列表和原因。

配置键建议（名字可调整、实际须与 config loader 一致）：
MODEL.V05.ENABLED、MODEL.V05.REVISION、FUSION_MODE、GROUP_TEMPORAL、QUERY_CONDITION、QUERY_COUNT、HISTORY、FRAME_ID_CAUSAL、TIME_BIAS、SPECTRAL_MATCH、MATCH_LOSS_WEIGHT、LOCAL_REFINE、SCFA_ENABLED、DIRECT_SAM_FUSION、DOMAIN_NORM、DOMAIN_ADAPTER_STAGE、HIVIT_ADAPT_MODE、LORA_RANK、SPECTRAL_VIT_DEPTH、CENTER_REG_MODE；DATA.PROTOCOL=official_full_train；TRAIN.TRAIN_ONLY=true。
同时在 checkpoint 保存所有结构/协议参数、代码 SHA、manifest digest、normalization digest、源权重映射、随机种子、model type、optimizer/scheduler/scaler/RNG/epoch/global step。新旧 config 冲突必须显式 fail；不读取与当前版本无效的旧 MODEL.SST.HISTORY 等配置后误以为生效。

## 12. 完整实验矩阵（统一 HOT2023 完整 training/validation）

所有新正式对照使用同一 full-training 数据协议、固定 seed（建议至少主实验多 seed，资源不足须披露）、输入尺寸、采样策略、样本数、Epoch、预训练来源及 evaluator。诊断可以在固定 training 样本短跑，但正式性能不可由训练样本指标替代。允许对照因单一结构所需的参数变化；记录新增参数、计算量与预算。

| ID | 变更项 | 目的 |
|---|---|---|
| E0 | v0.4 implicit_slot+SCFA 结构再训练，official full training | 公平基线 |
| E1 | E0 + 真实 frame ids、稀疏排序、重复 mask | 修复时序契约 |
| E2 | E1 + 关闭 SCTM（独立训练） | 判断是否依赖错误时序信息 |
| E3a | E1 + concat_residual，其他保持 | 验证预测前简单融合 |
| E3b | E3a + local refine（独立） | 局部空间细化 |
| E4a | E1 + group-aware Query/temporal、late fusion，保持固定 learnable query | 验证组级后融合 |
| E4b | E4a 使用相同总 query budget 对照 | 区分 query 规模增益 |
| E5 | E4a + 模板条件 Query/组交互 | 目标身份约束 |
| E6 | E5 + 显式 spectral matching feature gate | 光谱定位表达 |
| E6-L | E6 + 可选 spectral match loss | 光谱辅助监督 |
| E7a | E6 + SCFA direct late fusion / 注入尺度独立对照 | SAM 信息贡献 |
| E7b | E6 + HiViT 后层部分微调 | 预训练适配 |
| E7c | E6 + HiViT LoRA（独立） | 参数高效适配 |
| E7d | E6 + ViPT 输入适配或不同深度（单项） | 深层谱令牌适配 |
| E8a | E6 + training-only 域归一化/多阶段 domain adapter（单项） | 传感器分布适配 |
| E8b | E6 + GT-center regression loss（独立） | 定位监督 |
| E9 | 根据源码诊断和事先定义的实验组合构建、预注册最终方案 | 完整 v0.5；不能靠 official validation 反馈反复挑超参 |

若资源有限，首批必须优先 E0、E1、E3a、E4a、E5、E6；E2 能辨别时序瓶颈，建议并行资源允许时纳入。其余分支实现接口、必要单测及运行命令后按用户资源安排。不要宣称所有实验已运行。
正式 architecture 比较不得以 alpha=0 的现有 checkpoint 直接替代各自重新训练的消融。可做 same-weights alpha=0 作为因果影响/identity 诊断，不作公平终期结论。

## 13. 训练配置、运行与资源约束

默认对照沿用：
- 全量三域 training，DATASETS_RATIO=[1,1,1]（记录实际域采样概率）；TEMPLATE NUMBER=1, SIZE=128, FACTOR=2, CENTER_JITTER=0；SEARCH NUMBER=4, SIZE=256, FACTOR=4, CENTER_JITTER=3.5, SCALE_JITTER=0.5；MAX_SAMPLE_INTERVAL=400。
- C_MAX=25, G=2, native spectral dim=128, tracking dim=512, vipt dim=768, SAM FPN=256, history=3, P=4 per group, VIT_DEPTH=4。
- TRAIN BATCH_SIZE=4, SAMPLE_PER_EPOCH=10000, EPOCH=30, AdamW LR=1e-4, WEIGHT_DECAY=1e-4, GRAD_CLIP_NORM=0.1, LR_DROP_EPOCH=24; 4 个 workers，根据实际资源配置；AMP=false 作为公平基线，若用 bf16/AMP 必须有数值/gradient parity 验证。
- B 表示完整样本数，B=4/T=4 即每步 4 templates + 16 searches；G=2 共享 HiViT。10000/4=2500 优化步/epoch（无梯度累积、drop_last 情况）。每轮保存；新输出目录例如 output/v05_hot2023_full_sstd_b4。
- 检查 nvidia-smi、当前 jobs、可用显存、磁盘空间、解释器及 SAM2_ROOT/checkpoint 实际路径，沿用现有 SSTtrack_newenv（历史 PyTorch 2.7.0+cu126、RTX4090；以现场为准）。
- 历史 SCFA B4 真实 peak allocated 约 15082 MiB，新增 decoder 可能涨显存。先 B1→B2→B4。若 B4 不可行，不改输入/删域冒充通过；使用 AMP/梯度累积/梯度 checkpointing 作为有记录变体，报告 micro-batch、effective batch、scheduler 和 BN 变化。
- 训练/测试命令由实际注册脚本生成并执行 syntax/preflight；典型形式：
  python tracking/train.py --script sst_samtrack --config v05_hot2023_full_sstd_b4 --save_dir output/v05_hot2023_full_sstd_b4 --mode single --use_wandb 0
  python tracking/test_epoch.py --tracker_name sst_samtrack --tracker_param v05_hot2023_full_sstd_b4 --save_name v05_full_sstd_ep0030 --dataset_name sst_hot2023_all --checkpoint_path <真实checkpoint> --device cuda --threads 0
- 不得将未生成 checkpoint 路径作为已完成结果。每个真实 checkpoint 写完整 SHA-256；测试器严格按保存模型重建，不隐式重读外部 pretrained weights。
- 自测试可在空闲授权 GPU 上运行；若无资源或权限，报告 CPU/结构检查状态，保留真实 GPU 命令。正式 30-epoch 长任务在用户授权且资源/磁盘检查通过后启动，在独立 run dir 下防重入，不停止任何既有任务。

## 14. 验收流程：从源码到 GPU 到在线评估

依次完成，每个门控记录 PASS/FAIL/NOT RUN、命令、环境、日志路径、异常和解决方案；失败时回源定位，不能因 shape 正确就宣布精度提升。

### Gate 0 数据及版本
- 完整 training 109 / validation 87（或实际复核有证据的数量），每域数量、帧/GT、split overlap、根目录、实际采样覆盖；manifest digest；训练无内部/官方 val loader；测试数据不参与训练统计。
- 旧 v0.4 各种配置及真实 checkpoint（如果存在）strict load、关闭新功能时前向结构兼容；v0.5 新模型和配置 checkpoint strict restore。
- 新旧 dataset/Actor/Trainer 路径无回归；无任何用户历史文件被覆盖。
### Gate 1 数值、张量、因果
- 15/16/25 合法 mask、无效 padding（包括 NaN）隔离；B=1/2/4，T=1/2/4，G=2，正确 token grid。
- 组序与搜索槽位、template-search 320 token、spectral/SAM grid 尺寸和顺序、group broadcast、各模块 finite、CenterHead 输出和 loss 形状。
- SSTD baseline/开关/identity，空 memory、duplicate IDs、mask 全空、无未来依赖、跨样本隔离、parallel vs sequential eval 同输入一致；未来帧 perturbation 不影响较早帧输出/缓存。训练反向及 AMP/BF16 数值检查。
### Gate 2 真正训练
- 用 >=三个域合法 training 样本，B1、B2、B4 分别跑原正式 Sampler→Processing→Loader→Actor→Trainer 路径的 4 Search forward/backward/optimizer step，不得仅用随机 tensor 冒充。
- 验证 frozen backbone unchanged；TCSA、BSSI、Fusion、group Query、SCTM、spectral match、SCFA（若启用）、Center Head 等实际可学模块得到有限有效梯度、至少代表参数被更新；若分支梯度过弱则记录并定位，不假装必然通过。
- 记录 100 步同一真实 training 样本 fixed overfit，Loss/IoU 曲线，仅证明可优化；200 样本 Pilot（默认真实 training，兼容多域）检查速率、梯度、显存、数值；不以随机两个样本的首尾 loss 声称收敛。
### Gate 3 Checkpoint / resume / 在线
- checkpoint digest 及保存 config、optimizer、scheduler、RNG、global step；恢复后继续至少真实一步；warm-start 与 resume 明确区分。
- 用 training 序列做三域完整逐帧在线诊断（不叫验证集），检查只在初始化读第一帧 bbox、固定模板缓存、history FIFO=3、current predict then append、断帧/重复、clip、上一预测生成 crop。Oracle 试验仅标 diagnostic。
- 对官方 validation 用完整真实 checkpoint 的独立 evaluator；87 条每一帧输出均存在，失败必须保留状态和错误日志，不能 skip_missing_seq/删失败序列。GT 除首帧初始化外只由 metric 读取。
### Gate 4 正式比较
- ALL/VIS/Red-NIR/NIR AUC、DP@20、OP50、OP75、Precision/Success curves、每序列结果、checkpoint hash / epoch、train protocol、每轮 loss、同步 GPU timing/FPS、峰值显存；FPS 报告模型-only 和 end-to-end 的计时边界，显式 torch.cuda.synchronize。
- 以相同数据协议、同一 evaluator、相同训练预算对照；记录不一致条件。历史第三方参考结果（例如 DaSSP-Net 67.8/87.8、SpectralTrack+ 70.1/89.4、ProFiT 71.8/90.5）只能作公开汇总参考，确认协议一致才能正式横向比较。未实测时不许宣称达到这些指标。

## 15. 最终交付要求

1. 完整可运行代码、新配置、测试、数据 manifest、无破坏性的注册入口；git diff --stat、关键修改说明、旧版本回归证据。
2. 实际架构图和训练/推理 dataflow 图；各模块输入/输出、数学公式与代码一一对应；明确将 Group Fusion 提升为后融合 Decoder 的具体位置，SAM2 的真实作用、冻结参数、history 读写顺序。
3. 源码参考映射表及 license、预训练映射/hash、全模型/可训练参数量、显存、计算成本、完整 trainer/test 命令。
4. baseline_and_failure_audit、full dataset audit、tensor_contracts、validation_report、实验矩阵与实际运行情况。正式结果必须有 checkpoint/metric/日志证据。未运行以 NOT RUN 明确标记。
5. 输出仅训练官方 training、仅测试官方 validation 的真实代码证据及数量核验，尤其明确取消了新模型内部验证集。旧实验保留。
6. 从第一阶段开始实际修改及验证，不止给建议；如果遇到阻塞记录具体原因、完成可独立事项并向用户请求必要信息（例如真实 dataset root/预训练 checkpoint/空闲 GPU），不要凭空补全。
7. 最后用中文回答：当前实际完成哪些改动、哪些是可选或未运行、在哪些文件、如何训练和测试、可复现证据、关键风险和下一步。没有真实完成的实验不可编造。

最终技术凝练（供论文后续参考，不是已有创新实证）：
A. Target-conditioned Universal Spectral Representation（Implicit TCSA + 多域表征）；
B. Spectral-conditioned Foundation Model Adaptation（BSSI + SCFA + 预训练适配）；
C. Target-aware Spectral-Spatial-Temporal Decoding（Group-aware target Query、真实稀疏时序、显式光谱匹配、静态—动态后融合）。

**执行优先级：P0 全量数据及现有结果审计 → P1 小改融合 → P2 组级 SSTD → P3 光谱匹配 → P4 基础模型适配 → P5 定位监督。先构建可验证、可退回的完整主链路，再做独立对照。不得为追求指标把 HOT2023 validation 混入训练，也不得重新划分 training 为内部验证集。**
