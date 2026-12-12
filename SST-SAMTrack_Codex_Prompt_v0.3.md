# SST-SAMTrack v0.3：HiViT 主导、原生全波段提示与 SAM2.1 先验协同的完整科研工程改造任务

> 本文件既是 Codex 可直接执行的完整提示词，也是 v0.3 模型方法、源码继承、张量契约、训练测试和验收规范。不是仅供讨论的概念方案。请在现有 v0.2 工程基础上实际开发，不从零重建项目。对于与旧版 v0.2 任务书冲突的模型内部设计，以本文件为准；旧版外围工程继承、科研诚信、保密及运行环境约束继续有效。

## 0. 项目身份、执行环境和当前真实实验依据

- 正式项目名称：**SST-SAMTrack: Spectral–Spatial–Temporal Adaptation of Segment Anything Model for Hyperspectral Object Tracking**。
- 当前私有仓库：https://github.com/zhouyiqingzyq-web/SST-SAMTrack 。
- 现有服务器项目目录：`/data/zhouyiqing/tmp/SST-SAMTrack`；服务器曾使用 `10.68.198.99`，主机名 `4090server2`，实际以当前远程工作区核实结果为准。
- 统一使用已有虚拟环境 `SSTtrack_newenv`，Python 优先使用 `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`。训练、测试、诊断、评估及其子进程均使用同一解释器，禁止默默切换到其他环境。
- 不擅自重装驱动、升级 PyTorch/CUDA、创建新环境、终止他人进程、修改系统配置或将任何私有内容上传外部服务。公开源码和公开权重可按许可证获取。
- 首先阅读当前源码、README、旧版 Implementation/Prompt v0.2、`docs/architecture.md`、`docs/tensor_contracts.md`、`docs/engineering_alignment.md`、`docs/validation_report.md`、`docs/pretrained_weight_report.md`、GPU 环境/训练/评估报告及 `tools/run_gpu_stages.py`（以实际存在的文件为准）。检查 git status、HEAD、分支、未提交修改、现有输出目录及正在运行的任务。不覆盖已有开发成果。

### 0.1 已完成的 v0.2 实验（用户提供的真实日志）

现有单 Hiera 模型训练目录：`output/base_plus_gpu_imec16_b4_s20k/checkpoints/train/sst_samtrack/base_plus_gpu_imec16_b4_s20k`。

| Checkpoint | IMEC16 测试序列 | AUC | DP@20 | 测试结束时间（+08:00） |
|---|---:|---:|---:|---|
| Epoch 10 | 35 | 27.25% | 45.71% | 2026-12-11 21:05:11 |
| Epoch 20 | 35 | 26.03% | 39.79% | 2026-12-12 01:57:09 |
| Epoch 30 | 35 | 26.73% | 41.00% | 2026-12-12 06:44:57 |

日志显示使用物理 GPU 1 完成评估，训练进程已结束。目录名暗示 batch=4、20,000 samples/epoch，须从实际配置和日志确认，不能仅凭目录名认定。三组结果没有显示持续提升，Epoch 20/30 的 DP@20 低于 Epoch 10，但不能据此证明 SAM2 是唯一原因、模型必然过拟合或历史模块必然失效。

必须完整保留 v0.2 代码、配置、权重、哈希、日志、评估结果和可视化；建立独立 v0.3 分支/模型注册及输出目录。禁止覆盖旧实验或把 v0.2 权重直接当作 v0.3 可续训权重。若工作树有未提交修改，先安全记录差异，禁止 reset --hard、clean -fd、强制覆盖或擅自提交/推送。

### 0.2 改造目标

v0.2 主要以冻结 SAM2.1 Hiera/FPN 提取三通道空间特征，利用 TCSA 原生光谱分支、BSSI、后置 Template–Search Matching、SCTM-Box 和 Center Head 完成跟踪。其潜在不足包括跟踪预训练主干缺失、模板搜索关联偏后、伪彩色域差异、随机/部分初始化预测头、历史框错误传播以及训练测试上下文分布差异。须验证而不是预设原因。

v0.3 的核心目标：**以 CSSTrack/AQATrack 的跟踪版 HiViT 主导目标判别及模板搜索联合建模，以 DaSSP-Net/ViPT 的空谱提示机制融合多组伪彩色深层特征与原生全波段特征，以 SAM2.1 提供辅助空间先验，并通过 SCTM-Query 学习隐式跨帧特征关联。**

不是叠加三个完整 Backbone，不是三个 Tracker 的框级集成，不是简单把两个 Backbone 输出 concat 后接一个新 head。保留 TCSA、BSSI、SCTM 三个方法模块；不额外引入 Diffusion、Mamba、MoE、Kalman、经验可靠性阈值、复杂记忆状态机或 Mask GT。默认在线历史为固定容量缓存，不宣称使用 SAM2 原生视频记忆模块。

## 1. 源码审计与真实继承范围（先做，不能只看论文和 README）

以下公开源码路径为此前已核查的参考入口，需在实际本地仓库中再次确认 commit SHA、许可证、调用关系、真实类名、配置、依赖、张量布局及 checkpoint 来源。不得在私有源码上进行外部检索；仅公开项目名称可用于公开检索。

| 项目 | URL | 用途 |
|---|---|---|
| CSSTrack | https://github.com/hscv/CSSTrack | 唯一外围工程主基线、分组和 HiViT 跟踪主干 |
| AQATrack | https://github.com/GXNU-ZhongLab/AQATrack | 跟踪预训练来源；实际仓库/权重版本需确认 |
| DaSSP-Net | https://github.com/hscv/DaSSP-Net | 全波段编码、空谱 Prompt、域适配 |
| ViPT | https://github.com/jiawen-zhu/ViPT | 模态提示学习及跟踪预训练参考 |
| SSTtrack | https://github.com/YZCU/SSTtrack | 空谱时学习及高光谱工程协议参考 |
| SAM2/SAM2.1 | https://github.com/facebookresearch/sam2 | Hiera、FPN 和空间预训练参数 |
| SAMURAI | https://github.com/yangchris11/samurai | 在线跟踪参考，不直接搬入运动门限 |
| SAM2Long | https://github.com/Mark12Ding/SAM2Long | 历史误差传播参考，不直接搬入多路径状态机 |

### 1.1 CSSTrack 需要重点阅读的实际源码

以 `CSSTrack-HOT2020/` 为主，按需参照 `CSSTrack-IMEC25/`。

- `lib/models/csstrack/csstrack.py`：`BandSelection`、`Band_selection_attn`、`SSTAttentionFusion`、`CSSTrack.forward`、`forward_head`、`build_csstrack`。原 `BandSelection` 对模板/搜索使用共同的波段排序，分出多个三通道组；每组共享同一跟踪 backbone；每组得到联合 Z-X token，原时序 decoder 和 group fusion 后输出预测。原实现存在固定 group/通道/320 token 等假设，不能盲目照抄用于任意配置。
- `lib/models/csstrack/hivit.py`：`HiViT`、`PatchEmbed`、`PatchMerge`、`BlockWithRPE`、`Attention`，实际跟踪权重兼容性。
- `lib/models/csstrack/base_backbone.py`：`BaseBackbone.finetune_track`、`forward_features`、`forward`；独立 patch/stem 编码 → 位置编码 → `combine_tokens(z,x)` → 联合 main blocks → `recover_tokens` → `norm_`。这是要保留的跟踪实例判别路径，不能换成普通独立图像 HiViT 或最后才做匹配。
- `lib/models/csstrack/utils.py`：真实 token 拼接/恢复方式；不能假定所有 CAT_MODE 均为简单拼接。
- 实际 `lib/models/layers/head.py`（或当前分支对应文件）、CenterPredictor、预测框解码及 box ops。
- 原 Dataset、Sampler、Processing、Loader、Actor、Trainer、`lib/train/base_functions.py`、`lib/train/train_script.py`、`tracking/train.py`、原 BaseTracker/Tracker、参数和 evaluation runner、`tracking/test_epoch.py`、分析工具。

### 1.2 DaSSP-Net / ViPT 需要重点阅读的实际源码

- DaSSP-Net `lib/models/layers/patch_embed.py`：`PatchEmbed_HSI`，原实现使用 `Conv3d(1, embed_dim, kernel_size=(3,patch_h,patch_w), stride=(1,patch_h,patch_w))`，无光谱 padding 时 C 个波段产生 C−2 个局部光谱窗口；输出多个 `[B,N,D]` token 组。
- `lib/models/vipt/vit_ce_prompt_all.py`：`FusionModule`、`Prompt_block_New`、`VisionTransformerCE.forward_features_hsi`、input prompt、deep prompt、candidate elimination 后的 token 恢复。原 FusionModule 的实际方向为伪彩色特征生成 Q/K，高光谱特征生成 V；不是标准 Q=RGB、K/V=HSI 的跨注意力。部分分支存在未使用参数和固定维度，需实际审计。
- `lib/models/vipt/domain_adapter.py`：`Jing_conv_task`、并行 1×1 adapter 与域归一化；核查 `norm_mode` 的真实语义及是否支持混合域 batch。
- `lib/models/vipt/QRN3D.py`：QRNNConv3D 光谱窗口聚合，原 `Prompt_block_New` 使用固定 768 维及 QRNN；仅作为参考。v0.3 默认采用更简洁、支持掩码的学习式光谱聚合，不强制引入 QRNN，若引入须独立消融。
- `lib/models/vipt/ostrack_prompt.py`：跟踪模型调用、预测头、构建及预训练初始化。
- ViPT `lib/models/vipt/vit_ce_prompt.py`、`vit_prompt.py`、`ostrack_prompt.py` 及相应 patch/token 工具，核查实际版本和 checkpoint 语义。

原 DaSSP-Net 是 ViT-Base 768 维提示体系；CSSTrack 跟踪版 HiViT 常用 512 维联合 token。不能直接复制写死 768 的 Prompt Block，也不能把 ViPT 的 candidate elimination 或 QRNN 强行加进 HiViT。使用其机制不等同于继承其权重。

### 1.3 SAM2.1

核对官方 `sam2/modeling/backbones/hieradet.py`、`image_encoder.py`、位置编码模块、实际官方 Hiera 配置与权重加载实现。现有 v0.2 `sst_samtrack/backbone.py` 内的 Hiera/FPN wrapper 可复用，但 v0.3 的 SAM 分支以独立空间先验编码为主；旧 Hiera 内 BSSI 不默认同时叠加到新 HiViT 内 BSSI。保留旧版本实现供回归。

不引入原 Prompt Encoder、Mask Decoder、Mask Memory Encoder、Object Pointer 或完整 Video Predictor；不需要掩膜真值。若仅迁移 Image Encoder/FPN，论文不得宣称迁移了 SAM2 视频记忆预训练知识。

输出实际 `docs/v03_source_audit.md`，记录上游 commit、许可证、源码路径/类/函数、原始输入输出、复用方式、修改理由、参数来源和测试证据。禁止混合多个仓库的顶层 `lib` 导致模块导入冲突；优先复用已继承源码或有命名隔离的最小模块。

## 2. 最高优先级：外围工程与现有高光谱跟踪项目对标

模型整体结构、模型内部方法、模块内/模块间数据流是本次创新和修改范围。其余内容继续按 v0.2 的 L0（原样继承）、L1（最小接口适配）、L2（新模型）划分执行。

| 内容 | 约束 |
|---|---|
| 数据集及加载 | 保留 Dataset 接口、真实传感器解码、图像排序、GT 解析、有效标注及数据域划分；不擅自截断异常序列 |
| 采样 | 保留 TrackingSampler、1 Template + 4 Search、原采样分布；不强制连续帧、不强制真实帧号排序 |
| Processing | 保留原围绕对应 GT 的中心/尺度扰动、裁剪、Resize、Padding、数据增强和坐标转换 |
| Loader | 保留 LTRLoader、TensorDict、原 batch/slot 组织方式；仅在必要时传递 valid band / domain / optional frame id |
| Actor | 复用原 forward_pass/compute_losses 的契约，适配 v0.3 模型；全部 Search 联合监督；不构造虚假 cg_res |
| Trainer | 保留原训练循环、AdamW、LR schedule、梯度裁剪、日志、TensorBoard、权重保存及断点恢复 |
| Head | 优先复用原 CenterPredictor 和原解码；不新建独立定位头；核查实际 512 输入契约与权重兼容性 |
| Tracker | 首帧 GT 初始化，逐帧围绕上一帧预测框裁剪，保留 Hann、cal_bbox、map_box_back、clip_box、结果格式 |
| 评估 | 原 OPE、AUC、DP@20、Success/Precision Plot、序列/帧聚合、无效帧处理；不得调整指标定义迎合结果 |
| 配置及工具 | 保留原 YAML/config.py/模型注册/训练测试入口；优先扩展已有工具，不建立重复正式训练框架 |

所有训练和测试使用 `SSTtrack_newenv`。保留 `tracking/train.py` 和原 evaluation runner 作为正式入口；已有 `tools/run_gpu_stages.py` 优先扩展以适配 v0.3。OracleClipDataset 等独立诊断工具不得冒充正式训练路径。

## 3. v0.3 总体架构与模块边界

三类互补先验：

1. Tracking Prior：共享跟踪版 HiViT + AQATrack，主导模板搜索关联、目标定位和相似干扰判别。
2. Spectral Prior：原生全波段 TCSA/3D patch encoder，保留各有效波段及局部光谱关系，借鉴 DaSSP-Net 提示机制注入跟踪主干。
3. Foundation Prior：SAM2.1 Hiera + FPN，在每张图像上只执行一次（不按波段组重复），作为补充空间特征；由跟踪特征主动查询。

```mermaid
flowchart TD
    Z[Native HSI template + initial box] --> TCSA
    X[Native HSI searches] --> TCSA
    TCSA[Target-conditioned spectral adaptation] --> G[Shared template-conditioned G pseudo-color groups]
    TCSA --> N[Native full-band patch tokens + valid mask]
    TCSA --> S[SAM-specific 3-channel projection]
    G --> H0[Shared tracking HiViT patch and local stem]
    H0 --> H1[Joint Z-X tokens and pretrained main blocks]
    N --> B1[Group-wise spatial-guided spectral prompt]
    H1 --> B1
    B1 --> H2[Next HiViT main blocks]
    S --> SAM[Frozen SAM2.1 Hiera/FPN once per image]
    H2 --> B2[Tracking-query SAM prior injection and reverse spectral update]
    SAM --> B2
    N --> B2
    B2 --> H3[Remaining HiViT blocks]
    H3 --> GF[Masked group-aware complementary fusion]
    B2 --> GF
    GF --> TM[SCTM-Query: joint inter-frame modeling]
    TM --> HEAD[Shared original Center Head]
    HEAD --> BOX[Target boxes]
    TM -. online pre-temporal query tokens .-> HIST[Finite history for later frames]
    HIST -. online only .-> TM
```

图仅表示待实现逻辑，具体注入点和源码维度须以真实实现为准。所有新增提示应参与后续 main blocks，而不是仅添加在 backbone 输出端却宣称深层适配。

### 3.1 张量契约（建议默认，实际审计后锁定）

符号 B=batch，T=Search 数（默认4），G=伪彩色组数（初始2或3，默认候选3），C=真实波段数，Cmax=批内或统一 padding 宽度，D=HiViT 输出维度（候选512），Ds=光谱编码维度（候选128），Dt=SCTM 瓶颈（候选256），P=每帧目标 query token 数（候选4）。

| 张量 | 形状/语义 |
|---|---|
| Z / X | `[B,Cmax,128,128]` / `[B,T,Cmax,256,256]` |
| b0 | `[B,4]` 初始模板裁剪坐标内归一化框，明确 xywh/xyxy 转换 |
| band_valid | `[B,Cmax]` 或每帧对应掩码；真实有效波段为 True |
| domain_id / wavelengths | `[B]` / 可选 `[B,Cmax]`，真实波长缺失时不伪造 |
| qz | `[B,Dq]` 初始模板目标/背景条件 |
| W | `[B,G,3,Cmax]`，在有效波段维归一化 |
| Zpc / Xpc | `[B,G,3,128,128]` / `[B,T,G,3,256,256]` |
| Zsam / Xsam | `[B,3,128,128]` / `[B,T,3,256,256]` |
| native windows | Z `[B,Ls,64,Ds]`，X `[B,T,Ls,256,Ds]`（stride16）；Ls 为光谱窗口数，带 window mask |
| spectral context S | Z `[B,64,Ds]`，X `[B,T,256,Ds]` |
| HiViT joint tokens U | `[B,T,G,Nz+Nx,D]`，Nz=64、Nx=256，需确认真实 CAT_MODE、stride |
| SAM spatial priors | 各层 `[B,D_l,H_l,W_l]` 或 `[B,T,D_l,H_l,W_l]`，分别对齐模板/搜索网格 |
| group outputs | `[B,T,G,Nz+Nx,D]` 或明确拆为 Z/X 两张量 |
| fused search F | `[B,T,256,D]`，进入 Head 前变为 `[B*T,D,16,16]` |
| query tokens M | `[B,T,P,Dt]`，并保留同位置/同注意力权重生成的光谱 token |
| final outputs | 原 Actor 所需 `pred_boxes`、`score_map`、`size_map`、`offset_map`；每个 Search 都有输出 |

严禁把 Batch、Search、Group、光谱窗口 Ls 当作同一维度。内部可采用 `[B,T,G,...]`，折叠为 `[B*T*G,...]` 时记录 index mapping；若原 Actor 使用 Search-major `[T,B,...]`，输出前显式 permute 并恢复顺序。重点回归曾经发生的 batch>1 预测框与 GT 配对错误。所有 attention 必须在样本内部，不允许跨样本混合。

## 4. TCSA：目标条件化多组伪彩色与原生全波段编码

### 4.1 目标条件与分组语义

从初始模板及首帧框提取目标区与周围有效背景的光谱统计/轻量描述 `qz=Phi(Z,b0,band_valid)`。背景区域由模板框外有效像素定义，排除 padding；空背景/极小目标时提供稳定 fallback，不依赖搜索 GT。目标条件可采用 masked pooling、目标背景差异及学习式投影。初始化后在线固定 qz，不通过人工阈值更新。

推荐默认组投影由模板条件生成并在同一个样本的所有 Search 中共享：

```
logits = GroupProjection(qz, band_embeddings, domain_embedding)  # [B,G,3,Cmax]
W = masked_softmax(logits, band_valid, dim=-1)
Zpc = einsum('bgkc,bchw->bgkhw', W, Z)
Xpc = einsum('bgkc,btchw->btgkhw', W, X)
```

同一组的模板与搜索应有一致波段语义，不允许每帧独立随机分组或排序导致通道语义错位。组投影为学习式伪彩色表示，不能声称等价真实 RGB 或无损保存光谱。

可配置对照：固定三波段组合；原 CSSTrack BandSelection（真实支持对应数据域时）；目标条件化软投影。若借鉴原排序实现，需明确排序索引不一定可微，不要虚报梯度，保证采样对齐和组数可变。学习式分组默认不采用手工置信度筛选。监测组权重重合度和利用情况，必要时再研究组多样性正则；不默认增加大量额外损失。只要有原生全波段路径，组数无需覆盖全部波段，但必须验证保留的全波段信息确实进入最终预测。

### 4.2 原生光谱 Patch Encoder

借鉴 DaSSP-Net `PatchEmbed_HSI`，使用低维 3D patch embedding，而不是在每个高分辨率波段上扩展 128/512 通道后才下采样。

候选 `Conv3d(1, Ds, kernel_size=(3,16,16), stride=(1,16,16))`，输入 `[B,1,Cmax,H,W]`，输出 `[B,Ds,Ls,H/16,W/16]`。使用光谱窗口掩码：无 padding 时窗口 j 只有其三个有效波段均有效才可参与；若传感器内部存在缺失波段，选择经过验证的 mask-aware fallback，不能跨无效间隙假装连续波长。输入 invalid band 在任何投影前清零；不能依赖零值本身推断有效性。验证边界波段参与有效窗口，改变 padding 数值不影响结果。

将窗口特征转为 `[B,Ls,N,Ds]`，通过共享带掩码的光谱注意力/聚合得到 `[B,N,Ds]`。模板及 Search 均保留独立光谱表示，可利用 qz 和真实 domain/wavelength metadata 生成聚合权重；若全部窗口无效，明确拒绝异常样本或使用已定义的无光谱 fallback，不允许 all-masked softmax 产生 NaN。不同传感器的同一通道号不等价同一波长，不能伪造 wavelength。默认采用统一参数和有效掩码适配 15/16/25 波段，域适配可选、按真实数据域 ID 路由。

注意 3D encoder 使用相邻波段顺序，不能把经过任意排序的伪彩色组当作原生连续光谱输入。空间位置与 HiViT token 网格必须严格对应；训练及测试使用相同裁剪/resize 几何。

### 4.3 SAM 专用投影

共享原生光谱描述但设置独立轻量 `Wsam` 或直接复用其中一个经过验证的模板条件化投影，生成每帧唯一三通道输入。SAM 与 HiViT 各自使用其实际预训练所需的归一化，不在数据层与模型层重复归一化。核查数据辐射值范围、通道次序、padding、混合精度及归一化统计。可先保留 v0.2 SAM 投影作为可选初始化（兼容时），不可把旧模型 checkpoint 作为完整新模型续训。

## 5. 主干：共享跟踪版 HiViT（AQATrack 预训练）

### 5.1 保留真实跟踪编码结构

封装 CSSTrack/AQATrack 跟踪版 HiViT，而非重写一个普通 ViT。优先复用实际 `patch_embed`、局部 stem、PatchMerge、position embedding、`combine_tokens`、主干 blocks、`recover_tokens`、最终 norm。具体 variant、block 数、通道、RPE 和位置编码均以真实 checkpoint 与源码为准。

默认 G 个波段组共享一套 HiViT 参数；不实例化 G 套主干。每组 Z/X 在 stem 阶段独立提取，再组成联合 token，使用原主干的 Z-X attention。各组保持独立语义，跨组融合发生在明确定义的 BSSI/GroupFusion。训练时可并行折叠 B/T/G 或按组分块，分块不得丢掉任何 Search 的联合监督。

建议初期验证 `group_count=1` 的固定伪彩色输入，关闭新增 prompt/SAM/SCTM，确保原跟踪 backbone/head 形成有效定位链路后再逐个启用。原 HiViT 模板在与当前搜索联合 attention 前的独立 stem 可缓存；联合后的模板 token 与当前 Search 相关，不得跨帧作为固定模板缓存，不可直接作为与未来帧无关的 anchor。

### 5.2 阶段级接口

提供类似 `encode_stem(z,x)`、`make_joint_tokens(...)`、`run_main_blocks_with_prompts(...)`、`split_restore_tokens(...)` 的最小 wrapper，或者直接在上游源码中有审计的 hook。禁用所有 prompt 时，输出应与原 HiViT 在相同输入/权重/eval 状态下数值一致（容差按 dtype 定义）；必须做实际 parity test。

在真实 main blocks 数量确定后，记录 early/middle/late 注入点（例如 12 个 main blocks 时可选择 0、4、8 作为待验证候选，不当作已确认结构）。初始浅层 stem 不注入高成本 attention。新增提示注入后必须继续执行原 main blocks；禁用模块时相同输入下不改变其余路径语义。

## 6. BSSI：双向空谱提示与 SAM 先验协同（重点创新）

BSSI 内部由 group-wise spectral prompt、反向光谱更新、SAM prior adaptation、group-aware fusion 组成，仍属于同一个核心模块，不扩展为多套独立网络。

### 6.1 DaSSP-style 空间引导光谱提示

原 DaSSP-Net FusionModule 使用 RGB/伪彩色空间特征 Q/K 与原生 HSI V，因此可将每组 HiViT 深层 token 当作该组的伪彩色衍生跟踪特征；它不是三通道图像，不需要解码回伪彩色图像。

对每个样本、每个 Search、每组 g、每个注入层 l，使用已对齐的 U 和 S：

```
# U_g: [B,T,N,D], S: [B,T,N,Ds]；N 为模板或搜索 token 数
Q = Wq(LN(U_g)); K = Wk(LN(U_g))      # [B,T,N,r]
V = Wv(LN(S))                        # [B,T,N,r]
A = masked_softmax(Q @ K.transpose(-1,-2) / sqrt(r), spatial_valid)
P = Wo(A @ V)                        # [B,T,N,D]
U_hat_g = U_g + alpha_l * P
```

建议初始瓶颈 r=16 或32（8 作为轻量对照）；残差缩放可学习，小非零初始化候选如 1e-2，避免从头覆盖预训练主干。若采用零初始化，需要检查其他参数是否首步梯度为零，并明确何时开始更新；不允许用一个全零 gate 假装模块实际学习。

可对模板和搜索分别执行上述空间提示，再依照原 CAT_MODE 恢复联合 token；或将两者对应的 S 按完全相同布局拼接后执行 joint prompt。推荐初期分别对齐 Z/X，联合 HiViT 仍负责模板搜索关系，避免无意义跨坐标混合。禁止用 X 的 grid 重排 Z。若 S 保留光谱窗口维度 Ls，则先掩码聚合为每空间位置一个 token，或采用明确的 Q=U、K/V=S 的标准跨注意力消融；原 DaSSP 风格 A@V 要求 K 和 V token 数一致。

### 6.2 真正的双向空谱交互

若保留名称 Bidirectional Spectral–Spatial Interaction，则必须包含跟踪/空间特征对光谱表示的反向更新。推荐在选定 middle/late 注入点，先对各组已增强跟踪 token 进行共享的组均值/学习式 masked 聚合 `Ubar`，再更新 S：

```
S_next = S + rho_l * CrossAttn(Qs(LN(S)), Ku(LN(Ubar)), Vu(LN(Ubar)))
```

输出恢复 Ds 维；S_next 必须实际参与下一层 prompt 或最终 group fusion / SCTM 光谱 bias，不允许反向支路算完即丢弃。每个 Search 的 S 独立更新；不同 Search 间的直接关联留给 SCTM。模板在联合后若含当前 Search 信息，亦按 pair 处理，不污染固定初始 anchor。初始 qz 不随反向更新而修改。

若实际选择单向实现，则将相应消融命名为单向 spectral prompt，并在文档中区分；不能把 SAM 单向引导误称为双向空谱交互。

### 6.3 SAM2.1 辅助空间先验

Hiera+FPN 对每张模板或 Search 图像执行一次，不按 G 组重复。默认候选 Hiera-Tiny/Small；保留 Base Plus 用于对照（v0.2 已有权重，不保证 Tiny 权重本地存在）。先确认真实 FPN 输出分辨率、channel list、Stage 3/4 语义与 neck 输出级别，再选择对应的 stride16/32 特征，经投影、必要 resize 及位置对齐映射至 HiViT token 网格。

中/后 main blocks 中，以已获得光谱提示的跟踪 token 作为 Query，SAM 空间先验作为 Key/Value：

```
P_sam = CrossAttn(Q(U_hat_g), K(F_sam), V(F_sam))
U_next_g = U_hat_g + beta_l * P_sam
```

确保 batch、frame、Z/X、空间掩码对齐；可以用较小瓶颈或局部注意力，避免高分辨率全局 attention 造成 OOM。建议 middle 注入 Stage3/FPN stride16 先验，late 注入 Stage4 或其对应 neck 信息，具体以实际 feature list 为准。SAM 分支不负责主定位，也不单独输出框。采用残差以保留 HiViT identity 路径；不使用人工可靠性门限。

SAM 权重默认冻结并保持 eval；如果其输入投影参与训练，需要梯度穿过冻结 SAM。只有在明确冻结该输入投影且无任何上游梯度需求的独立辅助分支时，才可使用 no_grad/detach 作为明确配置，并说明梯度路径差异。不得全局 no_grad 切断 TCSA/BSSI。

### 6.4 Group-aware Complementary Fusion

最终组特征 `[B,T,G,N,D]` 不简单扩大为 G*D 后无约束堆叠。推荐以 qz、各组特征以及 S_next 生成学习式组权重，按组维 softmax（若有 group mask 则屏蔽）：

```
logits_g = GroupScore(U_g, S_next, qz)
a_g = softmax(logits_g, dim=group)
F = sum_g(a_g * U_g) + lambda_s * Pspec(S_next)
```

默认输出 D=512，保持原跟踪预测头兼容。允许简单 mean/concat+projection 作为消融。组权重可随当前帧变化，但组投影语义仍由固定模板决定。监测组坍缩、SAM 残差相对幅度、光谱扰动对输出的真实影响，不将注意力图直接等同于因果解释。保留学习式 soft attention，不引入人工阈值和复杂 MoE。

### 6.5 Domain Adapter

参考 DaSSP-Net `Jing_conv_task` 的域适配思想，在 native spectral context 或 prompt 投影前后选择一个明确位置实现轻量 1×1/Linear residual adapter。默认单域 IMEC16 时共享适配或关闭多域分支，后续有真实 VIS/NIR/RedNIR 域标签再启用。混合域 batch 必须按样本路由并保持原顺序，不能根据整个 batch 的首样本选择域。归一化参数及 buffer 的冻结/更新需审计；不要依赖测试集统计量调参，不把域标签当成目标 ID。域适配为可选消融，不把旧 768 维模块强行迁入 512 维。

## 7. SCTM-Query：隐式目标查询驱动的跨帧空谱时学习

### 7.1 改造原因和基本原则

v0.2 使用共享 Center Head 初步框及 Box Token Encoder 提取历史/其他 Search 上下文。当初步定位不准确时，ROI 可能包含背景或相似干扰，导致误差传播。本次默认候选 SCTM-Query 不再要求初步预测框或 ROI 作为时序 token 的唯一来源；保留 SCTM-Box 作为可选对照，不删除旧代码。

训练目标是学习不同帧间的目标关联、外观变化和光谱一致性，不要求连续帧、不要求真实帧号排序、不要求逐帧递归，也不强制训练 FIFO。在线测试严格因果，只读取初始模板及已处理历史。时序模块的训练和测试共享参数及相同 token 提取机制。目标 Query 仍可能关注干扰，不能预先宣称消除历史污染。

### 7.2 初始目标 Query 与每帧隐式目标 Token

从首帧模板的独立特征（不含任何 Search 信息）和初始目标框提取模板 anchor，结合 qz 与 P 个可学习 query 得到 `Qz:[B,P,Dt]`。模板独立特征可来自原始 stem 加轻量投影和原生光谱上下文，或其他经过验证的独立模板编码；不得使用已与某个 Search 联合注意力后的模板 token 建立全局固定 anchor。明确模板框坐标与 token pooling 的映射，仅首帧 GT 允许用于初始化。

对每个 Search 的前时序融合特征 F_i 和 S_i：

```
A_i = softmax(mask(Qz_proj @ K(F_i).transpose(-1,-2) / sqrt(Dt)))
M_i = A_i @ V(F_i)                    # [B,P,Dt]
Mspec_i = A_i @ Vspec(S_i)            # [B,P,Ds_t]，与 M_i 的空间支持一致
```

Qz 可含多个可学习目标子查询；P 初始为4，按消融确定。生成 M_i 不需要当前 Search GT，也不需要前置 Center Head。token 提取本身必须受最终定位损失的梯度约束。不要在训练时用 GT ROI、测试时用 query，造成标签捷径。模板 anchor 应包含有效光谱上下文并在在线初始化后保持固定。

### 7.3 训练：4 Search 并行联合关联

保持原 Sampler 和 Processing。一批数据的所有 Search 完成 TCSA、HiViT 联合 Z-X 主干、BSSI、GroupFusion 后，得到 `F:[B,T,Nx,D]`、`S:[B,T,Nx,Ds]`、`M:[B,T,P,Dt]`、`Mspec:[B,T,P,Ds_t]`。

对 Search i，其他 Search 的 token 及固定模板 anchor 构成上下文，屏蔽自身 slot，不跨 batch：

```
context_i = concat(anchor, M_j for j != i)
context_spec_i = concat(anchor_spec, Mspec_j for j != i)
A_i = masked_softmax(Q(F_i) @ K(context_i).T / sqrt(d)
                    + gamma * spectral_similarity(S_i, context_spec_i))
F_sst_i = F_i + alpha * Wo(A_i @ V(context_i))
```

spectral_similarity 可用投影后 L2 归一化点积，注意广播到各 head、query 与 context token；避免无效波段或零范数导致 NaN。可选 residual FFN / LayerNorm，内部瓶颈 Dt=256、8 heads 候选，D 输出仍保持512。gamma、alpha 为可学习参数，不是手工可靠性阈值。所有 Search 共享 SCTM、Query Encoder 和 Center Head。

- 默认 `joint_bidirectional`：其他 Search 可来自任意采样位置，不声称训练严格因果。
- 默认 `TIME_BIAS=False`，frame id 可选；无 frame id 时模型仍正常训练。同帧重复若 frame id 可用可屏蔽，不要求修改原采样分布；无 frame id 时只保证自身 slot 屏蔽，不能声称一定识别所有重复图像。
- 随机 context dropout 初始候选 0.1，保留 anchor 不被丢弃，并提供仅 anchor/随机少量上下文的对照，减少训练测试上下文差异。所有 mask 处理需保证至少一个有效 K/V，T=1 时仍可运行。
- 可选并行因果 mask 消融，需要真实帧号或明确时间语义；不依赖按帧号逐步循环。默认不增加时间位置编码。
- 无时间编码、随机性关闭、eval 时对 Search 维置换应具有等变性（输出相应置换）；实际有 dropout 时按确定性设置验证。增加跨样本隔离、单 slot 修改、重复帧及可变 T 测试。

### 7.4 在线测试：严格因果，固定容量缓存

初始化：仅用首帧图像与首帧 GT；按原 Template Crop 及 Preprocessor 生成 Z，缓存独立模板 stem、qz、W/Wsam、原生光谱特征、SAM template feature 及固定 anchor。缓存只针对真正不依赖当前 Search 的计算，模型 eval/no_grad 推理可缓存和 detach；每个新序列清空历史，不共享跨序列状态。

每帧 t：

1. 使用 `prev_state`（上一帧最终预测框）通过原 `sample_target` 裁剪当前 Search，记录 resize_factor 和坐标变换。
2. TCSA 生成多组伪彩色及原生光谱 token；共享 HiViT 对每组执行当前 Z-X 联合编码；SAM 只执行当前 Search 一次；BSSI 和 GroupFusion 输出前时序 F_t/S_t。
3. SCTM 以当前 Search dense token 为 Query，固定 anchor + 既有历史 M_1...M_{t-1} 为 K/V。当前帧 token 不进入自己的历史 K/V；不存在未来图像/GT 的访问。
4. 原共享 Center Head → 原 score map × Hann → cal_bbox → 原 map_box_back → clip_box；输出并更新 prev_state。
5. 使用与训练共享的 Query Encoder 从本帧前时序 F_t/S_t 提取 M_t/Mspec_t，预测完成后才追加到固定容量 FIFO（初始 K=4，按消融验证）。不需要依据预测框提取 ROI，不需要可靠性阈值、长短期动态写入或复杂状态机。前时序来源避免反复聚合历史本身。

若保留 SCTM-Box 对照，明确两种模式各自的 token 提取方式及坐标契约；不在默认 Query 路径额外执行初步 Head。验证 t+1 的图像修改不会改变 1...t 的输出；验证同一序列重复初始化产生一致结果。对历史干扰进行单独消融（无历史、仅 anchor、K=1/2/4/8）。

## 8. Center Head、定位监督与前向接口

优先直接继承原 CSSTrack CenterPredictor，主干/fusion 输出尽量保持原 AQATrack/HiViT 的512维跟踪特征契约，避免 v0.2 256维引起的预测头加载不匹配。实际 Head 输入维度、内部卷积、归一化、stride、输出语义须逐层检查，不能仅按名字判断。若真实 checkpoint 不匹配，明确记录差异及最小投影/新初始化原因；不得为了凑 shape 截断、重复或任意 reshape 权重。

默认只使用一套共享 Head 对所有 Search 最终定位，SCTM-Query 无初步框依赖。保留原输出字典 `pred_boxes`、`score_map`、`size_map`、`offset_map`，遵循原 Actor 的框格式与批/帧布局。不要另写不兼容 Head 或另建训练体系。

默认损失为原通用定位损失 `L = 2*L_giou + 5*L_l1 + lambda_focal*L_focal`（Focal 权重及聚合方式核查实际基线）；全部 Search 共同监督，同一个 batch 一次联合反传和更新。原 CSSTrack 的特有 `cg_res` 损失不强行继承到不生成该量的新模型。若研究光谱分组多样性、时序一致性等额外损失，必须独立配置、明确数学含义及消融，默认先关闭。

### 8.1 建议模型伪代码（契约示意，不是最终源码）

```python
class SSTSAMTrackV03(nn.Module):
    def forward(self, template, searches, template_box, band_valid,
                domain_id=None, wavelengths=None, frame_ids=None):
        # Normalize upstream list / [T,B,...] to explicit [B,T,...].
        z, x, layout = normalize_actor_layout(template, searches)
        qz, groups_z, groups_x, native_z, native_x, sam_z, sam_x = self.tcsa(
            z, x, template_box, band_valid, domain_id, wavelengths)
        # One SAM forward per image, never per spectral group.
        sam_prior = self.sam_prior(sam_z, sam_x) if self.use_sam else None
        # Keep pretrained joint Z-X encoding; apply prompts inside main blocks.
        group_tokens, spectral_tokens, independent_template = self.hivit(
            groups_z, groups_x, native_z, native_x, sam_prior,
            prompt=self.bssi)
        dense, dense_spec = self.group_fusion(group_tokens, spectral_tokens, qz)
        # dense/dense_spec: [B,T,Nx,D or Ds]
        if self.use_sctm:
            anchor, anchor_spec = self.query_encoder.init_anchor(
                independent_template, native_z, template_box, qz)
            tokens, tokens_spec = self.query_encoder(dense, dense_spec, anchor)
            dense = self.sctm.joint(dense, dense_spec, anchor, anchor_spec,
                                    tokens, tokens_spec, frame_ids=frame_ids)
        pred = self.head(as_feature_maps(dense))
        return restore_actor_layout(pred, layout)
```

实际现有模型类和 config 接口优先保留；可通过 variant 工厂或显式版本注册实现。online 路径复用 TCSA/HiViT/BSSI/GroupFusion/QueryEncoder/SCTM/Head，不能另建两套互不共享的网络。SAM/SCTM 关闭时不实例化或不加入 optimizer 的闲置参数须明确记录。上述伪代码中的 `normalize_actor_layout` 等是待实现/复用接口，不是仓库已存在函数。

## 9. 三套权重迁移、冻结策略与优化器审计

### 9.1 权重文件和可信来源

查找服务器已有 `AQATrack.pth.tar` / `AQATrack-ep150-full-256.pth.tar`、`Vipt.pth.tar` / `ViPT_all.tar` 等实际文件，以及官方 `sam2.1_hiera_tiny.pt`、`sam2.1_hiera_small.pt`、`sam2.1_hiera_base_plus.pt`。文件名仅候选，记录真实路径、大小、SHA-256、来源、上游训练数据和配置，检查是否存在目标测试集污染。仅加载可信来源的 checkpoint，优先安全读取 tensor state dict；不从未知来源执行 pickle 反序列化。优先复用已有文件/软链接，缺失官方公开权重按真实 URL 获取。禁止移动/删除现有权重。

此前 SAM2 路径候选 `/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2`；Base Plus checkpoint 曾位于该目录 `checkpoints/sam2.1_hiera_base_plus.pt`，以服务器实际存在的路径为准。固定实际 SAM2 源码 commit，核查是否为修改版及与官方 checkpoint 兼容性。不要把本地路径或私有模型上传到外部服务。

### 9.2 参数所有权与加载顺序

| 来源 | 优先加载范围 | 不应强行加载 |
|---|---|---|
| AQATrack | 跟踪 HiViT patch/stem/main blocks/norm、兼容 Z/X 位置编码、原 Center Head；兼容 query 单独审计 | 与本模型不同语义的时序 decoder/任意形状匹配参数 |
| SAM2.1 | 对应 variant 的 Hiera + FPN + 位置编码 | Mask Decoder、原 Mask Memory、非兼容 Memory Attention |
| ViPT / DaSSP | 实际兼容的 prompt/adapter/projection；如果无兼容参数，使用其计算机制但新初始化 | ViT-B 768维主干直接塞入512维 HiViT；任意裁剪/复制权重 |
| v0.2 | 仅经明确审计的可选初始化（例如兼容 SAM 投影） | 当作 v0.3 完整 resume checkpoint |

顺序：构建结构 → 加载 AQATrack 兼容 HiViT/Head → 加载 SAM2.1 对应分支 → 加载 ViPT 真实兼容模块 → 核查冲突、数值及覆盖率 → 冻结策略 → optimizer 构建。不同来源默认具有互不冲突的参数所有权，任何覆盖必须显式记录和批准。

不能将三套 checkpoint 连续全模型 `load_state_dict(strict=False)` 就认为成功。需要明确 key mapping、shape、dtype、模块语义、来源文件哈希、加载后 tensor 数值检查；只允许明确解释的位置编码插值等必要变换。对主干核心参数缺失设置 fail-fast；例如必须完整匹配所选 HiViT 核心 blocks（允许已记录的合法位置编码适配），不能冻结大量随机主干参数进入正式实验。统计按 key 和 numel 两种覆盖率，区分实际初始化和随机参数。若 ViPT 零有效迁移，标记 NOT TRANSFERRED，不阻塞已确认的 HiViT+SAM 方案；论文不能声称 ViPT 参数已加载。

### 9.3 初始默认冻结状态（候选）

| 模块 | 状态 | LR 建议 |
|---|---|---|
| HiViT patch/stem/main blocks、位置编码及原 norm | 冻结，eval | 无 |
| SAM2.1 Hiera/FPN | 冻结，eval | 无 |
| TCSA 分组、目标条件、native spectral encoder、SAM 投影 | 训练 | 1e-4 |
| BSSI prompt、反向光谱更新、SAM 投影/交互、group fusion | 训练 | 1e-4 |
| Domain Adapter（启用时） | 训练 | 1e-4 |
| Query Encoder、SCTM | 训练 | 1e-4 |
| Center Head | 训练；完整兼容迁移时优先低 LR 候选 1e-5，未加载则 1e-4 | 以验证配置为准 |
| history FIFO | 无可学习参数 | 无 |

若首次验证发现 Head 特征分布不匹配，可在训练内部验证集上比较 Head 正常 LR 与低 LR；不得利用最终测试集选择。若冻住的 HiViT/SAM 无法有效适配，再单独消融 FPN 或 HiViT 最后少量 main blocks 解冻（主干 LR 1e-5 候选）。不同时全量解冻两个主干作为首轮方案。

必须冻结原模块本体，而非整个 wrapper；`requires_grad=False` 不等于阻断特征梯度。新增 prompt 插在冻结 blocks 内，后续 blocks 必须保留输入梯度。冻结模块 eval 状态防止 drop path/BN buffer 意外变化；Head 训练状态正常。统计每个参数 `requires_grad`、optimizer group、LR、forward 使用、grad None/zero/nonfinite/finite、step 前后数值变化及 buffer 状态。检查 DDP `module.` 前缀及未使用分支；没有波长或禁用 time_bias 时明确处理闲置参数。

输出 `docs/v03_pretrained_weight_report.md`、机器可读 mapping JSON/TSV、`docs/v03_parameter_trainability_report.md`。至少记录逐源权重映射与冻结参数数值不变、关键新模块真实更新、optimizer 无漏项/重复项。梯度和更新检查使用真实 GPU batch，不估算参数量。

### 9.4 Fresh / Resume / Evaluation

- fresh：新 v0.3 权重初始化；优化器从头构建。
- resume：严格恢复同 architecture/config/data split 的 v0.3 checkpoint、optimizer、scheduler、epoch、global_step、AMP scaler、必要随机状态，不能再用基础权重覆盖。确认优化器状态 device、继续更新和调度器步数。
- evaluation：用 checkpoint 保存的模型配置构建相同结构，严格加载完整 v0.3 模型权重；不需要原始基础 checkpoint 文件重新初始化（SAM/HiViT 源码仍需可用）。沿现有 SHA-256 和 provenance 校验机制，禁止加载 v0.2 不兼容 checkpoint 或误用 pilot/CPU 诊断权重。

## 10. 工程组织、配置、兼容性与命令

保留现有 v0.2 模型源码和默认配置行为；优先在现有 package 中增加有明确边界的 v03 子模块，或独立 `sst_samtrack_v03/` 以隔离版本。避免复制 Dataset/Trainer/Tracker/evaluation 公共实现。参考目录（实际以当前工作区为准）：

```
SST-SAMTrack/
  sst_samtrack/                    # v0.2 保留
  sst_samtrack_v03/                # 候选命名，可改为现有包下 v03/
    model.py
    spectral_grouping.py
    native_spectral_encoder.py
    hivit_tracking_backbone.py
    spectral_prompt.py
    domain_adapter.py
    sam_prior_encoder.py
    prior_interaction.py
    group_fusion.py
    temporal.py
    online.py
  experiments/sst_samtrack/
    v03_hivit_only.yaml
    v03_hivit_groups.yaml
    v03_hivit_prompt.yaml
    v03_hivit_prompt_sam.yaml
    v03_hivit_prompt_query.yaml
    v03_full.yaml
    # 另建 smoke/overfit/pilot 配置，禁止覆盖正式配置
  lib/config/sst_samtrack/         # 最小新增配置字段
  lib/train/                       # 原 Actor/Trainer/注册
  lib/test/                        # 原 Tracker/parameter/evaluation
  tracking/                        # 原训练测试 CLI
  tools/                           # 复用 run_gpu_stages.py 等已有工具
  tests/                           # 新增模型及原工程回归
  docs/                            # 真实证据、继承清单
  output/                          # v0.2 与 v0.3 严格分离
```

### 10.1 配置语义（建议字段名，不能直接假定当前已有）

```yaml
MODEL:
  SST:
    VERSION: v0.3
    BACKBONE_MODE: hivit_sam2_guided
    HIVIT_VARIANT: hivit_base        # 以真实权重为准
    HIVIT_FROZEN: true
    SAM_PRIOR: true
    SAM_VARIANT: tiny               # small/base_plus 对照
    SAM_FROZEN: true
    GROUP_COUNT: 3
    GROUP_MODE: target_soft_projection
    NATIVE_PATCH_STRIDE: 16
    SPECTRAL_DIM: 128
    TRACK_DIM: 512
    SPECTRAL_PROMPT: true
    REVERSE_SPECTRAL: true
    PROMPT_DIM: 16
    DOMAIN_ADAPTER: false
    GROUP_FUSION: learned_soft_attention
    TEMPORAL: true
    TEMPORAL_TOKEN_MODE: query
    TEMPORAL_DIM: 256
    QUERY_TOKENS: 4
    HISTORY_LENGTH: 4
    TRAIN_MODE: joint_bidirectional
    CONTEXT_DROP: 0.1
    TIME_BIAS: false
    # 注入 block index、真实权重路径/加载范围等需审计后填写
TRAIN:
  LR: 0.0001
  BACKBONE_MULTIPLIER: 0.1
  OPTIMIZER: ADAMW
  WEIGHT_DECAY: 0.0001
  GRAD_CLIP_NORM: 0.1
  EPOCH: 30
  LR_DROP_EPOCH: 24
  BATCH_SIZE: 4                    # 初始候选，必须 GPU 实测
  AMP: false                      # 优先做 FP32 smoke，再验证 BF16
DATA:
  TEMPLATE:
    NUMBER: 1
    SIZE: 128
    FACTOR: 2.0
    CENTER_JITTER: 0
    SCALE_JITTER: 0
  SEARCH:
    NUMBER: 4
    SIZE: 256
    FACTOR: 4.0
    CENTER_JITTER: 3.5
    SCALE_JITTER: 0.5
```

字段名、类型、配置位置、stride 及实际训练协议必须与现有 config.py 对齐，不直接复制示例导致未知字段。建议使用独立的 v03 配置，明确各消融开关。默认 T=4；真实帧号非必需。保留原 Sampler 的 sample interval、增强、损失权重等实际配置。不能因为新增模型而更改原有数据流程。

### 10.2 训练测试入口

在实际服务器验证环境：

```bash
source /data/zhouyiqing/anaconda3/etc/profile.d/conda.sh
conda activate SSTtrack_newenv
cd /data/zhouyiqing/tmp/SST-SAMTrack
which python
nvidia-smi
ls -l /dev/nvidia*
```

训练入口参考现有原 CSSTrack CLI（需先验证真实参数并创建配置）：

```bash
CUDA_VISIBLE_DEVICES=<实际可用物理GPU编号> \
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python \
tracking/train.py --script sst_samtrack --config v03_full \
--save_dir output/v03_full_imec16 --mode single --use_wandb 0
```

以上占位符不是可直接执行命令。由 Codex 根据真实 GPU 资源、工作区接口、权重及数据路径生成无占位符的实际命令，核实 `--help`、测试 CLI、run_tracker、GPU 阶段工具真实参数。`CUDA_VISIBLE_DEVICES=k` 时进程内逻辑设备通常为 `cuda:0`，不要混用物理与逻辑 GPU 编号。训练子进程使用 `sys.executable` 或保证同一环境，检查返回码。正式 GPU 训练/测试禁止静默回退 CPU。

## 11. 数据、训练测试差异与 v0.2 失败原因诊断（避免盲目堆模块）

在模型改造并行阶段，优先检查以下事项；不需要为排查重新训练所有旧版本。保留 v0.2 的真实低精度结果，不能删除或美化。

1. 确认 IMEC16 真实 train/test/validation 目录、序列数、帧数、GT 坐标、图像解码、数据归一化、数据域标签和序列重叠；核查 train/val 是否都使用 train split 的旧问题。此前训练路径候选 `/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/train`，测试对应 `test`；实际核实。不能未确认协议就把 IMEC16 标记为官方 HOT2020。
2. 运行原 CSSTrack 和 DaSSP-Net 对照（真实公开权重/独立训练、匹配数据协议）；先验证相同坐标及评价工具能得到可信结果。若两者也异常低，先检查数据、坐标、评估，不能直接归因 SAM2。若无兼容权重或资源不足，记录 BLOCKED，不虚构基线。
3. 检查 v0.2 实际权重映射、Head 初始化、冻结及 optimizer、训练 Loss/IoU 曲线、是否发生 NaN/Inf/参数不更新。比较真实训练数据/内部验证样本的 GT-jitter 裁剪定位和预测框驱动在线定位：前者仅诊断模型局部定位能力，绝不作为正式 OPE 指标。
4. 检查原 Head 的 stride、热图标签、Hann 作用、score/size/offset 解码、坐标尺度、resize_factor、框中心回映及边界裁剪。特别检查 640/实际传感器尺寸、xywh/cxcywh/xyxy 混用和首帧初始化等问题。
5. 用 v0.2 checkpoint 在内部验证数据进行仅 anchor / 禁用历史等推理诊断，分析历史 token 及初步预测框错误；此类推理开关仅用于定位问题，不等价于重新训练的模块消融。
6. 核查 SAM 输入投影/归一化、不同波段值域、数据增强、padding、模板与搜索归一化一致性，比较 Hiera/HiViT 的实际特征分辨率与目标区域。分析低精度序列及初次漂移位置，优先验证相似目标/背景干扰等真实现象。

**科研公平性：** 当前35个测试序列已用于观察 v0.2 表现，后续结构/超参数选择应在训练集内部建立独立、按序列划分的验证集，不把测试集反复当调参集。最终测试按预先确定的配置/epoch 规则执行，透明记录此前测试观察。数据跨 split 重复检查须考虑目标身份及实际图像内容；不擅自删除序列。HOT2023 若官方 validation 即测试集，则另从训练集划分内部验证，不能用最终 validation 反复挑选模型。原异常 IMEC25 序列单独核查，不通过截断 GT 假装修复；不阻塞已验证数据域。真实15/16/25波段分别核查，合成数据测试不能替代真实数据。

## 12. GPU 资源、真实训练与验收顺序

现有服务器有 RTX 4090 24GB 等资源的历史证据；以实时 `nvidia-smi` 为准。此前曾出现 Codex 沙箱缺失 `/dev/nvidia*`、宿主机 GPU 正常的情况。先在真实远程终端或通过正常审批获得合法设备访问，检查 `hostname`、`/dev/nvidia*`、CUDA、`sys.executable`、实际 CUDA 矩阵运算及反传。禁止把沙箱不可见误判为驱动损坏。无法访问时明确 BLOCKED 并生成真实终端命令，不擅自绕过权限、不重复无意义 CPU 实验。

计算规模：B=4,T=4,G=3 时，有48个 HiViT Z-X 配对和20张独立 SAM 输入图像（模板4张 + 搜索16张）；共享参数不等于共享所有激活。初始 G=2/3，SAM Tiny/Small，B=1/2/4 逐级实测。保持四 Search，不为节省显存偷偷关闭模块。使用模板独立 stem 缓存、适当组分块、低维光谱 patch encoder、attention 瓶颈、梯度 checkpoint、AMP BF16（经验证）等；若使用梯度累积，明确 micro-batch/effective batch、loss scaling、梯度裁剪和 scheduler 步数，累积不能完全等同于原 batch（BN等存在差异）。冻结主干不自动消除反向激活开销。

### 12.1 实施阶段及停止条件

| 阶段 | 实际工作 | 验收门槛 |
|---|---|---|
| P0 | 备份/隔离 v0.2、源码及数据审计、环境确认 | 原结果可复现定位，配置及数据来源清楚 |
| P1 | 原 HiViT/Head 权重迁移、跟踪主干单组验证 | 实际参数覆盖率、禁用 prompt 数值一致性、真实数据前反传 |
| P2 | TCSA 多组及原生 patch encoder | 15/16/25波段维度、掩码、模板组一致性、非零梯度 |
| P3 | DaSSP-style BSSI（含反向支路）及组融合 | 真正影响后续 blocks 和最终输出，梯度/参数更新、禁用回归 |
| P4 | SAM 辅助先验 | 每帧单次编码、正确多尺度/空间对齐、真实梯度及冻结验证 |
| P5 | SCTM-Query 联合训练及在线历史 | 4 Search、无帧号、乱序、重复、置换、因果、缓存测试 |
| P6 | 原 Actor/Trainer/Tracker 全链路 | 真实 GPU B=1/2/4、loss/GT 配对、日志及 resume、原评估工具 |
| P7 | 100-step overfit / 200-sample pilot / 在线诊断 | 真实固定样本学习、无数值异常、checkpoint 恢复后继续更新 |
| P8 | 分阶段正式训练和验证 | 独立输出、明确实际数据与训练预算，取得有效 checkpoint |
| P9 | 独立测试和消融 | 原 AUC/DP@20/FPS/曲线/逐序列结果与完整报告 |

Codex 实际实现时可先完成 V1 单组 HiViT 正式验证，再逐步接入后续模块，发现真实错误先修复，不把未通过的阶段标记为 PASS。所有未完成项目标明 FAIL/BLOCKED/NOT RUN/RUNNING/COMPLETED 及证据。不要求一次在单次 Codex 会话内完成所有长期训练，但在资源及权限满足时应真实启动可行实验，而不是反复输出新方案。

### 12.2 必做测试细项

- v0.2 回归：原配置仍可构建、加载已有 checkpoint 和执行原训练/测试；新增 v0.3 不改变默认 v0.2 行为。
- 源码 parity：HiViT wrapper 与原跟踪 HiViT 相同输入/权重、关闭 prompt 时输出一致；SAM 独立 encoder 与对应官方实现一致。验证头输出/解码与原源码一致。
- TCSA：15/16/25通道、混合域、padding 数值不变性、空背景 fallback、全波段扰动影响、group 投影梯度、模板/搜索一致性；真实数据与 synthetic 分开记录。
- BSSI：Q/K/V 空间/光谱对齐、反向 S_next 实际进入下层/最终输出、SAM 融合残差与原 HiViT 保留路径、组分块与并行结果一致（eval 或控制随机性）。
- SCTM：B>1,T=4,G>1 样本隔离；T=1/2/4；可选无 frame_id；乱序、重复；自身 slot 排除；anchor 非空；模板缓存无 Search 污染；online future frame 隔离、序列 reset、train/test 参数共享。
- Actor：用有明确 slot/batch 对应的不同 GT 验证输出顺序和 loss；真实四 Search 一次联合反向传播。禁用组件无虚假梯度和无效参数组。
- GPU：有限 Loss/梯度，关键新模块参数更新，两个冻结主干及其 buffer 不意外变化，显存峰值、训练吞吐量、实际 optimizer 步数。首次小 batch 使用 FP32，再验证 BF16；不得只依据 CUDA is_available 判断模型 GPU 可训练。
- Overfit：原 Sampler/Processing 生成固定真实处理样本，控制随机性，100 次真实 optimizer.step；保存 Loss/GIoU/L1/Focal/IoU 曲线、参数及梯度记录。无学习迹象先查错误，不承诺固定降幅或杜撰收敛。
- Pilot：200 个真实训练样本（每样本 1Z+4X），原 Actor/Trainer 执行，确保记录 drop_last 后实际样本数和更新次数，保存 checkpoint，恢复后继续真实 GPU 更新，检查 scheduler/optimizer/global_step/scaler/split。
- 在线：先在内部验证/诊断序列跑通，不依赖当前/未来 GT；原 Hann/Center Head/回映/Clip，实际 GPU 结果及逐帧框格式正常。

## 13. 实验矩阵与正式训练策略

### 13.1 首轮优先消融（各行独立训练，不用推理删除模块冒充训练消融）

| ID | 跟踪 HiViT | 组数 | 原生全波段 Prompt | SAM prior | SCTM | 目的 |
|---|---|---|---|---|---|---|
| V0 | 无（单 Hiera） | v0.2 | 原模块 | 主干 | Box | 已有真实基线，若预算不同需补匹配对照 |
| V1 | 有 | 1 | 无 | 无 | 无 | 验证跟踪预训练及原 Head 定位能力 |
| V2 | 有 | G | 无 | 无 | 无 | 多组伪彩色判别表征 |
| V3 | 有 | G | 有 | 无 | 无 | DaSSP-style 全波段提示与组互补 |
| V4 | 有 | G | 有 | 有 | 无 | SAM 空间先验贡献 |
| V5 | 有 | G | 有 | 无 | Query | 不含 SAM 的时序贡献 |
| V6 | 有 | G | 有 | 有 | Query | 完整 v0.3 |

V1/V2 关闭原生 prompt 时须确保该支路不会通过 GroupFusion 的 S residual 偷偷进入，明确禁用范围；为控制变量，尽量保持分组策略、Head、训练流程、容量与随机种子一致。V2 与 V3 只改变全波段提示相关路径；V4/V5 分别相对 V3 添加 SAM/SCTM，V6 与两者对比。若 V1 已明显异常低，先检查 pretrained/Head/坐标，不直接堆 V6。若 V3 正常但 V4 下降，单独检查 SAM 先验注入，不能仅凭模型更大就认定更好。

### 13.2 后续专项消融

- 光谱分组：固定单组、原 CSSTrack 分组、模板条件软投影；G=1/2/3/更多；单投影 vs 原生全波段；不同 band mask/domain 处理。
- Prompt：无提示、普通 concat/projection、DaSSP Q/K 来自跟踪特征 V 来自 HSI、标准跨注意力、单向 vs 双向、浅层/中层/深层注入、共享/独立 prompt。
- SAM：无 SAM、Tiny/Small/Base Plus、后置融合 vs 深层注入、冻结 vs 局部微调；随机初始化 vs 官方预训练（明确容量/训练可比性）。
- Temporal：无 SCTM、原 SCTM-Box、SCTM-Query、普通 dense/query attention、光谱 bias、context dropout、仅 anchor/历史长度、可选并行因果 mask。
- 权重：AQATrack/HiViT、SAM2.1、实际可兼容 ViPT 的有效预训练参数贡献；没有有效迁移则不做虚假勾选。区分使用机制与使用预训练权重。
- 冻结：冻结双主干、解冻 HiViT 后若干 blocks、解冻 SAM FPN 等独立对照；参数/算力匹配单主干对照，避免把容量增加全部解释为先验互补。

### 13.3 统一训练预算

先用实际 v0.2 配置和相同数据协议建立可比实验；若确认 v0.2 为 B=4、20,000 samples/epoch、30 epoch，则共600,000个采样训练样本，单卡无 drop_last/梯度累积变化时约150,000次更新。原基线60,000 samples/epoch、B=16、30 epoch 则约112,500次更新，两种日程不能只按 epoch 等同。明确样本预算、优化器更新、batch、LR schedule 与 AMP；需要改变时记录差异并安排匹配对照。不要为追求同一数值而改变测试协议。

首轮推荐在已真实验证的 IMEC16 数据域进行：V1→V2→V3→V4/V5→V6，允许先短预算 pilot/内部验证筛选，不要求一次完成所有大规模消融。正式模型预先锁定 epoch 选择规则（例如内部验证或预设最终 epoch），不要按35个测试序列反复选模型。原 1 Template + 4 Search、128/256、2/4 crop factor、原 jitter、AdamW、LR、WD、loss、日志和 checkpoint 保持对标。后续再扩展真实 HOT2020/HOT2023/HOT2024/IMEC25 等经核实的数据划分及多域适配。

### 13.4 输出指标与定性分析

正式测试严格 OPE、仅首帧 GT、真实 GPU，使用继承的评估工具：AUC、DP@20、Success Plot、Precision Plot、逐序列结果、属性级曲线（若有真实属性标注）、FPS、总参数量、可训练参数量、FLOPs/GMAC 计数范围和 GPU peak memory。FPS 明确预热、CUDA 同步、是否包含解码/裁剪/初始化/数据加载，双主干与单主干使用相同定义。记录所有训练样本、模型、checkpoint、配置哈希和评估 split。

重点分析相似目标干扰、复杂背景、遮挡、低分辨率、尺度及外观变化和跨传感器数据域。定性示例依据真实序列，不捏造属性或生成假跟踪结果。不得声称 v0.3 达到某个精度目标，只有真实训练和独立评估才能判断优劣。

## 14. 必须交付的内容

1. 保留 v0.2 并实现可独立注册和配置的 v0.3 模型；实际代码而非空壳、伪代码或仅 README。
2. 完整可审计源码及最小外围改动；更新 `docs/inheritance_manifest.tsv` 或现有继承清单，记录源 commit/原路径/新路径/哈希/继承级别/差异/原因/测试。不得重构无关通用工程。
3. 实际 v0.3 YAML、fresh/resume/eval 权重策略、GPU smoke/overfit/pilot/正式训练配置与消融配置，原 v0.2 配置保持可用。
4. 三套基础权重审计、逐参数映射、冻结及梯度更新报告；如果权重不可用或无兼容参数，记录真实原因。
5. 实际可执行的 `SSTtrack_newenv` GPU 训练、指定 epoch 测试、单序列/全数据集测试、续训、指标与曲线生成命令。必须以实际源码 CLI 和路径为准，无虚构参数。
6. 真实验证日志、运行环境、GPU 编号及显存、实际训练状态、PID（实际启动时）、日志/权重路径、哈希、评估数据来源及结果。单步/诊断/pilot 与正式实验分开。
7. 更新 README，并新增/更新以下文档（可整合进现有同功能报告，不重复造文件）：
   - `docs/v03_architecture.md`（总图及三模块内部数据流，精确注入点）
   - `docs/v03_tensor_contracts.md`（逐层实际 shape、layout、mask、缓存）
   - `docs/v03_source_audit.md`、`docs/engineering_alignment.md`、`docs/third_party.md`
   - `docs/v03_pretrained_weight_report.md`、`docs/v03_parameter_trainability_report.md`
   - `docs/v03_validation_report.md`、`docs/v03_experiment_plan.md`
   - `docs/gpu_environment_report.md`、`docs/gpu_training_report.md`、`docs/gpu_evaluation_report.md`（注明版本）
8. 最终汇报按 PASS / FAIL / BLOCKED / NOT RUN / RUNNING / COMPLETED 标记，每项有真实证据；缺少资源时提供可复现命令与具体阻塞原因，不能把启动训练等同训练完成。

## 15. 给 Codex 的最终执行命令性要求

现在开始在当前工作区实施 SST-SAMTrack v0.3。先安全记录 v0.2 真实实验和源码状态，审计 CSSTrack/AQATrack HiViT、DaSSP-Net/ViPT 以及 SAM2.1 的实际源码和权重，优先验证 HiViT 单组跟踪链路，再实现共享多组、原生全波段空谱 Prompt、SAM2 辅助先验和 SCTM-Query。保留原高光谱跟踪外围工程、1 Template + 4 Search 并行联合训练及严格因果的在线测试。

不要重复总体概念分析，不创建独立的正式训练框架，不为了强制加载三套权重引入三个完整 Backbone，不使用当前/未来 Search GT 构建上下文，不用测试集反复调参，不擅自删除已有工程数据，不虚构任何实验结果。所有实际操作统一在 SSTtrack_newenv；GPU 可用时按验收阶段真实运行，GPU 受权限限制时使用正常审批或交付真实远程终端命令。发现设计与实际源码接口不一致时，在保留核心思想和外围协议的前提下最小修正，并在报告中说明原因、影响与验证结果。涉及大幅改变模型目标、训练数据、系统环境或实验协议时，不擅自执行。

以真实可训练、可复现的模型、真实 GPU 权重和可信独立测试结果为最终交付，而不是以文件数量、模型模块数量或未经验证的理论性能为完成标准。
