# SST-SAMTrack v0.4：基于真实 v0.3 工程的预训练原生光谱编码、深层空谱交互及 HOT2023 多域统一训练实施任务书

## 0. 任务性质、基线与边界

你是负责高光谱单目标跟踪模型研发、PyTorch 实现、开源代码审计和 GPU 实验的科研工程师。请在现有 SST-SAMTrack 项目内实施本任务，不要只给建议、伪代码或论文描述。本任务是 v0.4 的完整 Codex 提示词；v0.3 已验证的工程、实验和模型须保留。本任务与旧 v0.3 任务书冲突处仅对 v0.4 生效。先读取本地实际源码、git status/diff/log、配置及报告，确认本地是否比本任务基线更新；不得为对齐旧 SHA 而 reset、checkout 覆盖用户未提交工作。

- 私有仓库：https://github.com/zhouyiqingzyq-web/SST-SAMTrack
- 已核查 main 基线：db6565660a3e0a9169a19bb9747ffabfbb3a34a2（2026-12-12 的读取快照，非对服务器实时状态的断言）。
- 服务器项目目录：`/data/zhouyiqing/tmp/SST-SAMTrack`；统一使用 `SSTtrack_newenv`，解释器 `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`。
- v0.2 在 IMEC16 35 个测试序列上的用户提供结果：Epoch10 AUC27.25%、DP@20 45.71%；Epoch20 26.03%、39.79%；Epoch30 26.73%、41.00%。不得伪造或修改。不同 split/配置/实验预算不能直接当作公平对照。
- v0.3 实际 V6 normalized 配置：`experiments/sst_samtrack/v03_v6_norm_imec16.yaml`，G=2、T=4、128/256 crop、B=4、20k samples/epoch、30 epochs、AMP false，IMEC16 train-internal 35/5；报告记录 GPU2 在 2026-12-12 11:40:23+08:00 启动，训练迭代有有限 loss，不等于已获得正式精度。请实时核实而非假定仍在运行。
- 不停止任何已有训练/测试，不覆盖 output、原 checkpoint、日志、模型及旧配置。若用户没有授权停止作业，只观察，不发信号。不擅自变更依赖、系统驱动、环境、全局配置，不外传研究代码、数据、权重、论文或结果；只使用批准的公开源码和私有本地资源。不自动 push 或上传，除非用户明确授权。
- 新版本暂定 v0.4；可在隔离分支/模块 `sst_samtrack_v04/` 中复用 v0.3 稳定实现，优先薄封装与兼容接口，严禁大范围复制多套 lib 或改写通用训练框架。保留 v0.2/v0.3 各自的 net_type、配置和严格加载能力。

## 1. 真实源码审计与明确改造对象

先检查如下文件（以实际本地路径为准），输出 `docs/v04_source_audit.md`，列出基线 SHA、上游源码 commit/许可证、源文件→目标文件、实际继承/修改理由、diff/hash、验证用例。

| v0.3 文件/接口 | 已核查事实 | v0.4 行动 |
|---|---|---|
| `sst_samtrack_v03/spectral.py` / NativeSpectralEncoder | Conv3d(1,128,(3,16,16),stride=(1,16,16))；LayerNorm；Linear(128,1)；masked softmax across windows；forward(image,band_valid) | 增加窗口交互、qz/domain 条件聚合、光谱位置及有效掩码，不能把旧聚合声称为目标条件化 |
| 同文件 TCSA/SpectralTemplate | 目标/背景均值差产生 query；smooth_centers 软投影，group_width=.18；模板共享 group_weights / sam_weights；无实际 domain 输入 | 保留已修复分组初始化，增加 per-sample 域条件及元数据；扩展状态，不污染旧 checkpoint |
| `hivit_tracking_backbone.py` / TrackingHiViT | 调用真实 hivit_base、finetune_track；独立 stem；combine/recover；hook 在 Main Block **之前**，索引从0开始 | 复用原参数与运算顺序；为跨主干同步增加 prepare/run_range/finish 等最小接口；无交互数值一致 |
| `model.py` / SSTSAMTrackV03, V03Config | V1—V6 模式；V6 G=2、PROMPT_BLOCKS=(5,12)；每组独立循环并更新128维 spectral[0]；domain/wavelengths 参数没有实际使用 | 建立 V04Config 和独立实现；共享 ViT 深层光谱流只运行一次/配对；禁止组间循环覆盖状态 |
| `interaction.py` / SpectralPrompt | Q,K 来自512维 visual，V 来自128维 spectral；反向 cross-attn；alpha/rho=.01 | 保留机制，适配128/768两层光谱语义及双流阶段推进 |
| `interaction.py` / GroupFusion | Linear score(groups+WsS+Wqq) 后沿G softmax，Wqq 的直接贡献为各组相同常数 | 非线性组评分或乘性交互，证明固定 U/S 后 q 改变相对组权重；不声称旧 q 完全没有间接作用 |
| `sam_prior.py` | Hiera/FPN frozen；输出 pyramid[2] token（stride16，256维）；仅最后 prompt hook 注入 | 首版保持，不虚称现有分别注入 Stage3/4；多尺度为单独对照 |
| `query_temporal.py` | 初始 anchor 来自独立 group0 stem、native_template、首模板框、q；共享空间权重提取视觉/光谱 token；joint_bidirectional、历史4 | 保持主体与128维光谱接口；独立初始 anchor 不受 Search 污染 |
| `pretrained.py` / `config.py` | AQATrack 严格加载，旧配置兼容；v0.3 ViPT 未迁移 | 独立 ViPT 映射、配置、net_type、strict restore |
| `lib/train/actors/sst_samtrack.py` | Actor 内统一 padding；以 batch 通道数构造 mask；domain=zeros | 多域模式读取 loader 给出的逐样本 mask/domain；不能把 padding 当有效波段 |
| `lib/train/base_functions.py` | names2datasets 仅接受 ['HOT2020']、['IMEC25']、['HSI15']；split 检查有首域假设和 fallback | 多域注册、逐域 split 审计、采样与 manifest；v0.4 禁止错误回退 |
| `lib/train/data/sampler.py` | 原抽帧、dataset.get_name、可选 search_frame_ids | 仅携带真实 sensor/domain 等元数据，保留原抽帧机制 |
| `lib/test/tracker/sst_samtrack.py`、参数、评价入口、Trainer、训练脚本 | 既有 v0.2/v0.3 兼容接口 | 增加 v0.4 分派及真实域元数据、完整严格恢复；尽量不动共性代码 |

真实参考源码（优先用户已有本地可运行副本，固定 commit；禁止复制混合不同上游的 lib 全目录）：
- CSSTrack：https://github.com/hscv/CSSTrack；`CSSTrack-HOT2020/lib/models/csstrack/{hivit,base_backbone,csstrack,utils}.py`，原 head、Actor、Sampler、Processing、Trainer、test/evaluation。
- AQATrack：按实际 CSSTrack 继承的跟踪主干及 checkpoint 来源核查，不替换成分类版 HiViT。
- DaSSP-Net：https://github.com/hscv/DaSSP-Net；`lib/models/vipt/vit_ce_prompt_all.py`（VisionTransformerCE、FusionModule、深层 prompt）、`ostrack_prompt.py`、`domain_adapter.py`、`QRN3D.py`、`lib/models/layers/patch_embed.py`（PatchEmbed_HSI）、其 deep_all 配置和真实三域数据/评价代码。
- ViPT：https://github.com/jiawen-zhu/ViPT；原 ViT/CEBlock、模板搜索 token 与位置编码、prompt、加载及初始化，确认真实文件及类名。
- SSTtrack：https://github.com/YZCU/SSTtrack；组内时序学习、训练测试工程参考。
- SAM2：https://github.com/facebookresearch/sam2；实际使用 Hiera/FPN，沿用已有严格加载接口。不要引入 mask decoder、mask memory 或 video predictor 作为本版必需模块。

## 2. 总体目标与模块职责

继续使用项目名 SST-SAMTrack: Spectral–Spatial–Temporal Adaptation of Segment Anything Model for Hyperspectral Object Tracking。论文仍保持 TCSA、BSSI、SCTM 三个核心模块；新增光谱 ViT 属于 TCSA 的深层光谱条件化分支及 BSSI 的交互载体，而不是新增三个独立 tracker。研究问题：利用全波段材料判别信息、跟踪预训练知识和空间基础模型先验，实现目标实例判别、相似干扰抑制和多域帧间关联。

- HiViT/AQATrack：唯一主导定位的跟踪流，保留多组伪彩色、模板搜索联合编码及512维输出。
- ViT/ViPT：原生光谱 token 的深层条件化编码流，保持768维真实预训练 Transformer 结构，不再次输入所有伪彩色组，不使用第二个定位头。
- SAM2.1 Tiny：辅助空间先验，每图一次编码；保留已有 FPN 及最后层注入。
- 原生全波段编码：局部3D空谱编码 + 轻量光谱窗口交互 + 目标条件化聚合 + 域适配 + 预训练 ViT 深层适配；低层光谱残差不丢弃。
- BSSI：DaSSP式深层提示、双向更新及多组融合；SCTM：保留已有 Query 隐式跨帧学习及在线因果性；单 Center Head 输出所有框。
- 不依赖 mask GT、人工可靠性阈值、Mamba/MoE/额外大型网络、复杂记忆状态机或人为规则筛除目标。深层特征互补和材料判别的有效性待验证，不能由参数加载成功直接推导。

```mermaid
flowchart TD
    X[Native Template and Search] --> T[TCSA: qz / domain / mask]
    T --> H[Grouped projection and shared HiViT stem]
    T --> E[3D patch encoder]
    E --> A[Masked spectral-window attention]
    A --> P[Target-conditioned aggregation S0]
    P --> D[Domain adapter and 128 to 768 projection]
    D --> V[Shared ViPT ViT joint Z-X stream]
    T --> SAM[SAM2 Tiny FPN prior]
    H --> B1[HiViT prefix then BSSI stage 1]
    V --> B1
    B1 --> B2[Advance both streams then BSSI stage 2]
    SAM --> B2
    B2 --> F[Group fusion and spectral residual]
    P --> F
    F --> SCTM[SCTM-Query]
    SCTM --> Head[Original 512-d Center Head]
    Head --> Box[Bounding boxes]
```

## 3. TCSA：保留现有可靠部分并增强原生光谱编码

### 3.1 输入契约与模板条件

B 为样本、T=4 Search、G=2（当前 v0.3 对照）、Cmax=25、Ds=128、Dv=768、Dh=512。模板128×128、Search256×256；stride16 对应 Nz=64、Nx=256、联合 N=320。输入 Z `[B,25,128,128]`、X `[B,T,25,256,256]`、band_mask `[B,25]` bool、domain_id `[B]` long、原生 band_count、可选 wavelength `[B,25]` 和有效性。模板框使用 crop 内归一化 xyxy，原 Actor 传入前完成 xywh 转换。训练中的模板是采样参考模板，并不必然是视频物理首帧；测试才用真实首帧 GT。禁止用 search GT 生成 q、投影、光谱聚合或 query token（允许原训练裁剪、定位监督）。

保留 `TCSA.encode_template` 的目标/背景均值及差异输入；空目标或空背景按原稳定 fallback，并审计 padding。qz `[B,128]`，可加真正使用的 domain embedding；有真实波长才使用，缺失时以带掩码的光谱序号/域嵌入表达，不编造物理波长。Band mask 统一在任何运算前清除无效值（包括极值/NaN），空间 crop padding 不等同于波段 padding。模板与各 search 的投影、光谱组编号、波段顺序、domain 必须一致。

保留 v0.3 `smooth_centers` 已验证初始化、可训练中心和 band_embed；首轮 G=2 不随意恢复3组，另设 G=1/3 对照。原 band 位置归一化公式仅在连续有效前缀假设成立时使用；如果真实数据有内部坏波段，明确物理排序与位置计算并测试，不悄悄压缩导致非相邻波段被当相邻。不得为分组而重排原生光谱路径。HiViT 输入沿用 `HIVIT_INPUT_NORM:true` 的实际三通道 mean/std；SAM 独立投影及归一化；原生分支保持相应辐射尺度，不套 RGB mean/std。相同初始模板得到固定 W `[B,G,3,25]`，用于全部 search，SAM Wsam `[B,3,25]`。记录组间余弦/投影差异，防止组退化，但不引入人工置信门限。不要默认增加额外正则损失。

### 3.2 局部 3D 空谱编码（复用 v0.3）

保留 Conv3d(1,128,kernel=(3,16,16),stride=(1,16,16),padding=0)。`image[:,None] -> [B,128,23,H/16,W/16] -> E[B,23,N,128]`。15/16/25连续有效波段对应13/14/23有效窗口。`window_valid = band_mask.unfold(-1,3,1).all(-1)`；先清除无效原始值，再在卷积、norm、attention、FFN、聚合后显式清零无效窗口，防止 bias/residual 重新产生无效信息。任何有效样本至少一个有效窗口，否则记录真实原因并 fail fast；不能静默伪造数据。掩码使用稳定 softmax/FP32必要时计算，禁止 all-masked NaN。保存 `[B,L,N,Ds]` 张量语义，展平操作可逆。

### 3.3 光谱窗口间交互（新增）

每个空间 patch 独立沿 L=23 光谱窗口维度建模：`[B,L,N,128] -> [B*N,L,128]`；共享轻量 pre-norm MHSA（4 heads，1层起步，2层消融）+ 残差及 FFN（ratio=2），或经资源验证的 bottleneck QKV。窗口位置/实际波长中心编码可加到有效 token，域条件可用；mask 为 key padding mask，且无效 query 输出需清零。禁止将 L*N 当单一全局 token 序列做平方复杂度注意力。保留实际 native 顺序。返回 Ehat 同形状。注意这里的光谱轴交互与后续 ViT 空间 token attention 不同，不能相互替代。

### 3.4 真正的目标条件化全波段聚合（新增）

旧 `window_score=Linear(128,1)` 只使用局部窗口特征。改成非线性条件评分：

`h[j,n] = GELU(We*LN(Ehat[j,n]) + Wq*qz + Wd*domain_embed + Wp*window_position)`

`a[j,n] = masked_softmax_j(w^T h[j,n])`；`S0[n] = sum_j a[j,n]*Ehat[j,n]`。

使用非线性或 q 与窗口特征乘性交互，禁止只用 linear(E)+linear(q) 后沿 j softmax（q 的加性常数会消失）。同一 qz 作用于模板及所有 search，每个空间位置分别评分；非 q 的 mean/linear pooling 作为对照。保留 S0 原生光谱残差供最后融合。固定 Ehat/domain、改变 qz，验证至少某些位置权重发生可测变化且 q 路径有梯度；无效窗口权重严格为0，有效权重和为1。目标条件是学习信息，不保证真实物理材料鉴别已实现，必须做属性/序列消融。

### 3.5 三域残差适配与 ViT token 接口

以轻量 `S_d = S0 + Adapter_d(LN(S0))` 实现域专属残差（128→32→128，GELU，初始小残差）。Red-NIR=0、VIS=1、NIR=2；以数据集元数据绑定而非靠通道数或 batch 首样本推断。共享编码及 prompt 参数。每样本路由，未出现域的 adapter 不应更新（AdamW 对零梯度的 decay/momentum 也可能改权重，需验证 grad=None 或显式正确处理）；DDP 处理未用参数与跨 rank 域分布，如只验证单卡则不宣称 DDP 支持。域嵌入共享表可独立测试。可提供 no-adapter 和两阶段 adapter-only 训练，但默认首轮联合训练。

`U_s^0 = Norm/Linear(128→768)(S_d)`，使用兼容的位置编码和 token layout。保留 S0/Sd 作为直接残差及初始光谱 anchor 来源，不把 ViT 输出当作全部原始波段信息。128维聚合是压缩表征，并不等于无损恢复全部光谱。

## 4. ViPT/DaSSP-Net 真实预训练 ViT 迁移（重点）

### 4.1 必须区分原版机制和本版新设计

DaSSP-Net `VisionTransformerCE` / `vit_base_patch16_224_ce_prompt_all` 实际为 patch16、embed_dim768、depth12、num_heads12；原版 `patch_embed` 处理三通道伪彩色，`patch_embed_prompt_hsi` 处理 HSI，原始深层 prompt 向 ViT 视觉流注入光谱特征。ViPT 原始 checkpoint 不等同于已在 HSI 上预训练的光谱主干。本版主方案是将原生光谱适配 token 输入可兼容的预训练 ViT Blocks，属于输入域迁移；必须保持真实预训练 Attention、MLP、Norm、残差及 tracking token 语义，不手写随机 ViT 冒充继承。不得因 ViT 宽度匹配就强行加载 RGB patch_embed、768维原 HSI patch、prompt 或 head 到不兼容结构。

### 4.2 Token 路径与深度

新增建议 `spectral_vit.py` 的 `SpectralViTEncoder`，真实继承 DaSSP/ViPT/OSTrack 的兼容 Blocks/CEBlock。独立模板 S0/Sd 映射一次，search 每帧映射一次；相同配对形成 `[B*T,64+256,768]` 的 joint Z-X。位置编码优先兼容 tracking checkpoint 的 z/x 位置编码及原插值逻辑；若没有则明确新初始化及训练状态，不能把分类 cls 位置当 tracking 位置。模板和 search token 排列与 HiViT 的 direct CAT_MODE 对齐；原 ViT recover/position/normalization 真实核查。

默认关闭 CE token 剪枝，使用完整稠密网格（keep rate=1 或原实现的等价无裁剪路径，严格验证 global index/recover）。禁止保留剪枝后错配光谱 V 的 token 数/位置。原版 special token、mask、CE 所需接口必须按真实实现处理；不要直接把普通 `nn.Sequential` 套在 CEBlock 上而忽略返回值。建立原 ViT 无改造基线 parity：用原输入/位置/权重在未修改的上游路径与 wrapper 同条件输出对比；光谱 token 输入语义已变，不要求与 RGB forward 数值一致。验证 dense token blocks 子路径与上游在相同输入 token、CE 禁用时的对应输出一致。可设置 `depth=0` 退回增强但无 ViT；首轮4个连续前缀 Blocks（0..3）作为资源可行性候选，完整12层（0..11）是必需参考配置，有条件时实际对照，2/6层为可选。截断版本明确 block 范围、末端 norm 来源，不能声称已继承完整 ViT 或随意拿末四层直接当输入层。实际 ViT 结构以 checkpoint/上游源码审计为准。

原始 ViT block 默认冻结，保留 autograd 通过冻结 block 至光谱适配层和前序 prompt；不全包 `no_grad()` 或 detach。通过小 residual adapter 适配输入分布，先使用已有 BSSI 反向更新作为 ViT 深层提示；若额外 ViT 内部 bottleneck adapter 有必要，单独开关/消融，避免重复机制。预训练 ViT 的位置编码与 final norm 根据真实语义决定冻结或训练，写明。

### 4.3 真实权重与 provenance

已核查 v0.3 报告（不是本次新权重迁移结果）：
- AQATrack `/data/zhouyiqing/tmp/samurai/CSSTrack_SAM2/CSSTrack-HOT2020/pretrained_models/AQATrack-ep150-full-256.pth.tar`；报告 SHA256 `29d3c66a462e8d3ccde8f3069886d501c267e560ba20150b04ec4c6645dde24f`；HiViT 303/303、Head 90/90，393 state entries，70,660,689 values。
- SAM2.1 Tiny `/data/zhouyiqing/tmp/SST-SAMTrack/pretrained_models/sam2.1_hiera_tiny.pt`；报告 SHA256 `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`；Hiera/FPN 162/162。
- ViPT `/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar`；报告 SHA256 `9bbc343b7df1e3e0da779932131cdab6885795646d3b9bc70fa1f36c5bb14b30`；v0.3 NOT TRANSFERRED，不能写已加载。路径与 SHA 运行时重核。SAM2 source root 原报告 `/data/zhouyiqing/tmp/samurai/SAMURI_old/sam2`；确认实际源码版本及许可证。

对 ViPT 先检查真实 top-level/net keys、blocks.*、Attention/MLP/Norm/pos_embed、dtype、CE 配置、训练来源；若本地还有 DaSSP HSI-trained checkpoint，仅在明确训练/验证划分与目标 test 无污染时作为独立实验，不混淆初始 ViPT 与 HSI 训练后权重。用受信任本地 checkpoint、CPU map_location、尽量安全的 weights_only 读取，禁止盲加载未知 pickle。建立模块级映射 allowlist，名称、shape、dtype、语义、源 layer index 核对；每个要求加载的 ViT block 内全部必需权重严格加载并对比值，若不兼容 fail closed，不悄悄冻结随机块继续训练。统计源与目标各自 coverage（state entries、numel、实际使用 block 数），列未加载项和理由。128→768 projection、128维3D patch、spectral-window attention、新条件评分、domain adapter、双向适配一般新初始化；只有实际等价的权重才允许迁移。仅有 ViPT_all.tar 文件不证明预训练参数迁移成功。生成 `docs/v04_pretrained_weight_report.md` 与机器可读映射 JSON。

Fresh 默认从三套经审计源权重初始化（AQATrack/SAM2/ViPT）；若用户选择从现有 v0.3 完整权重 warm start 作为独立实验，只映射语义一致部分、报告来源及训练域，重建新 optimizer/scheduler，不称 resume；不能替换初始预训练对照。Resume/test 从 v0.4 完整 checkpoint 严格恢复，依据保存的真实模型配置和 token layout 构建，不重新覆盖基础权重，不依赖原始预训练文件仍存在；必要的第三方源码仍须可用。新版本与旧 `net_type` 不交叉伪装，保存完整配置、域 ID 映射、block indices、input_norm、mask 规则、SHA、split digest、训练步数、随机状态及 optimizer/scheduler/scaler。

## 5. BSSI：HiViT 与光谱 ViT 的同步深层提示（重点）

### 5.1 不可直接复制 v0.3 的逐组闭包更新方式

当前 v0.3 的 for group + hook 会从各组独立初始化 spectral 列表，得到各组自己的128维更新光谱，再 group fusion。这在原 v0.3 合理，但新增共享 ViT 后若为每组重复跑 ViT，成本乘 G；若在 group 循环中共享并原地更新一份 S，组顺序会改变语义。v0.4 改成阶段同步：每个配对只有一条 ViT 流，同时维护 G 条共享参数 HiViT token 流。可折叠 B*T*G、按组/chunk 运行同一阶段，再恢复 G 轴；光谱 ViT 为 B*T，不折叠 G。每阶段先推进各组和 ViT，再从同一 spectral snapshot 生成所有组正向提示，再对组聚合的 tracking 特征做一次反向提示更新；两流更新后进入下一阶段。禁止跨 B/T 混淆，禁止在一次阶段内做循环依赖或复用被覆盖的列表变量。

### 5.2 保留原 HiViT 真实计算及阶段注入

复用 `TrackingHiViT` 的 stem、pos_embed、combine/recover、pos_drop、norm_。提供 prepare_joint、run_main_blocks(start,end)、finish 等接口或等价同步调度器，原 hook 语义是 block **之前**。以已核查 zero-based [5,12] 为默认候选，运行时断言 main block 数量/索引合法，保留 no-hook 与原 `TrackingHiViT.forward` CPU FP32 parity。4层 ViT 初始可按 [0,2)、[2,4) 对应两个注入阶段；完整12层可按 [0,6)、[6,12) 对应；HiViT 先 run [0,5)，第1次交互，再 run [5,12)，第2次交互，再 run [12,end)。这是明确的初始调度建议，不等同于最优层级。若最终层之后不再有 ViT block，反向更新仍必须进入最终光谱读出/GroupFusion/SCTM。任何层不能漏跑、重跑、错序。若新增第三 stage，独立配置、消融。

### 5.3 DaSSP 式正向提示（光谱→跟踪）

在每个注入点，U `[BT,G,320,512]`，Vspec `[BT,320,768]`，低层 S0 `[BT,320,128]`。将深层光谱上下文通过学习投影压缩，例如 `S = Sd + sigma*P768to128(LN(Vspec))`，可选小残差初始化。使用现有 SpectralPrompt 的 Q/K/V 逻辑，而不是改成普通 concat：

`A_g = softmax(Q(LN(U_g)) K(LN(U_g))^T / sqrt(r))`

`U'_g = U_g + alpha*Wo(A_g V(LN(S)))`

Q/K 是 HiViT 的目标判别空间关联，V 是对齐的深层全波段上下文；r=16/32 初始候选。可以使用实际 v0.3 的 aligned joint 320 tokens，确保 Z/X 位置完全一致，明确是联合空间 attention（允许 Z-X 关联）；如采用分段 Z/X 则作为对照而非无声改变。所有组使用同一 S，参数可共享，G 轴独立。可学习残差 scale 初始化为小非零（如 v0.3 .01），不设置经验置信门限，不同时将两层权重/scale 全零造成死梯度。核查 valid crop mask 若原工程支持；不能将 band/window mask 错用为 320 token 的 mask。

### 5.4 反向提示（跟踪→光谱）

先按 G 聚合 U'_g（初期均值为稳定对照，或目标条件化 soft weights），产生 Ubar `[BT,320,512]`。以 ViT spectral token 为 Q，Ubar 为 K/V，低维跨注意力读出回768：`Vspec' = Vspec + beta*CrossAttn(LN(Vspec), LN(Ubar), LN(Ubar))`。若复用现有128维反向 SpectralPrompt，需把128维更新真实投影回768并被下一 ViT block 使用，避免两个独立未连接的反向路径。默认不复制每组完整 ViT。正向共享 snapshot→各组 U'→聚合→一次反向 update→next blocks。也可先验证单向，再启用双向。测试两方向各自可训练参数的非零梯度、更新、对输出的扰动影响，并验证最后反向更新参与预测。不把单向版本称为双向。

### 5.5 SAM 先验注入

首版直接继承已验证 `SAMSpatialPrior`：Hiera/FPN frozen、pixel_mean/std、`pyramid[2]` flatten 256维，template 缓存一次、search 每帧一次。现有 `SAMTrackingInjection` Q=tracking, K/V=SAM，inner64，最后 prompt hook（12）注入 HiViT，保持行为；不因新增 ViT 而对每组或每层重复计算 SAM；不直接向 ViT 同时重复注入。若研究真实 Stage3/4 多尺度，作为独立配置，审计返回尺度与对齐，不将 FPN[2] 误称为两个 stage。保证 SAM 输入投影有梯度通过冻结 Hiera/FPN。SAM 的实际贡献须用对应训练消融证明，若无收益不要强行扩大。

### 5.6 组间融合及光谱残差（修复既有问题）

现有线性 score(groups + Ws S + Wq q) 在 G 轴 softmax 时直接 Wq q 项抵消。新组评分用 `a_g=softmax_g(w^T GELU(Wu*LN(U_g)+Ws*S+Wq*qz+optional group-specific interaction))` 或显式乘性交互。最终 `F=sum_g a_g U_g + lambda_s*P_s(S_final)`，512维；`S_final` 为128维，可用 `Sd + small_scale*P768to128(Vspec_final)`；在 GroupFusion 处保留原生低层 residual，不重复加同一分支多次。最终 Search 切片 Nx=256，输出 `[B,T,256,512]` 和 `[B,T,256,128]`；若共享 S 不再有 G 维，直接复用 S，不虚构 G 个不同 spectral。证明固定 U/S 改 q 会改变相对权重（G>=2），组权重和为1，置换组轴时一致重排并融合不变（关闭随机行为）。v0.3 GroupFusion 保留用于原 checkpoint；新分支单独实现。

## 6. SCTM-Query 与预测头（最大限度复用）

现有 `QueryTemporal`/`QueryEncoder` 以独立 group0 template stem、原生 template 128维特征、归一化模板框和 q 构造4个固定目标 anchor；用共享 attention 空间分布从 F/S 提取每帧视觉/光谱 query token；原 `forward_joint` joint_bidirectional 与在线历史缓存。保留现有时序机制、4个 query、history=4、context_drop=.1、time_bias disabled，首轮不要改成额外 temporal ViT 或原 SAM mask memory。anchor 优先沿用独立 template stem + 新 TCSA 的独立 Sd，不得用已与任何 search 联合编码的 ViT/HiViT template token 作为固定 anchor。若比较多组独立 stem 聚合 anchor，单独消融。

训练 1 Template + 4 Search 同样本/同序列/同目标/同域；保留原 sampler 随机抽帧及抽样顺序，不要求真实帧号存在或排序，不强制连续帧、不训练 FIFO、不逐帧递归。每个 search 上下文为固定 anchor 和其他 search 的 pre-temporal query token，遮蔽自身 slot，若真实帧号可用遮蔽同帧重复 token；不跨样本。默认 joint_bidirectional 训练可以使用其他采样 search 信息，不可宣传为严格因果训练。T=1 anchor-only 必须合法。测试严格在线：initialize 仅首帧 GT；缓存独立 template stems、q、投影、Sd、SAM prior、anchor；当前帧围绕上一预测框裁剪，HiViT 与 ViT 重新做 Z-X 联合编码；使用历史 token + anchor，预测经原 Hann、decode、map-back、clip，之后 append 当前 pre-temporal token 并 detach，FIFO K=4，reset 每个序列，绝不读未来或当前 GT。新增 ViT 不改变 query encoder 的输入128维光谱契约，先保持现有 SCTM 计算。

保留完整 `CenterHead(dim=512,hidden=cfg.MODEL.HEAD.NUM_CHANNELS,feat_sz=16)`（当前 hidden=256，非输入通道）。实际输出 score/size/offset/pred_boxes 及 v0.3 forward 的 list-of-T dict，与原 Actor 对齐：内部 B-major `[B,T,...]` 转换回原 search-major GT 顺序，B>1/T>1 测试。继续原 GIoU、L1、Focal（权重实际读取，不发明 loss）及共享 Head 监督全部 search；无 mask GT，不增加辅助材料分类/蒸馏损失为默认。保留 v0.3 已迁移 Head 权重语义。

## 7. HOT2023 全部三个波段域：模型、加载、训练、评估端到端

必须实际支持 Red-NIR 15、VIS16、NIR25 原生域同一个模型、一个 optimizer、一个 Trainer、同一完整 checkpoint。不能只给合成输入 shape PASS；不能分别训练三个独立模型代替联合训练。不要混淆 IMEC16/HOT2020 命名别名与官方 HOT2020 split。用户既有 IMEC16 路径 `/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/{train,test}` 为此前记录，实际核实。HOT2023 实际 train/validation 路径由现有 DaSSP 工程、本地配置及真实目录核实，不猜目录或软链。官方 validation 用于最终 test，不参与训练、调参、域专项适配；内部 validation 从 train 按序列（必要时按场景/源视频/重复簇）划分。保留所有合法训练样本纳入采样池，内部分割用于模型选择，若协议允许在冻结超参后可重训完整合法 train 并单独标识。数据集规模、格式、异常、光谱通道排序/辐射尺度/标注坐标和来源必须逐域实际核查，不能把公开名义序列数当实际数量。

### 7.1 数据及元数据

复用真实 Dataset/TrackingSampler/Processing/LTRLoader；从 DaSSP-Net 实际解码路径学习各域的 mosaic、通道排列、标注 scale、位深与文件格式。禁止以合成 .npy 代替真实15波段或套用25波段5×5到其他域。每个序列有唯一 domain-qualified ID，记录真实有效波段数、顺序、domain_id、传感器元数据及可选真实波长。严格按每个 domain 的实际 scale 做 native normalize、crop/resize/jitter/augmentation；不用 RGB 3通道 transform 广播至原生 HSI，不提前转伪彩色再做光谱学习。对所有 train/val/test 做序列、frame/GT 对齐、标注坐标边界、解码、全量精确内容哈希及可疑近重复审计（跨域/跨目标同帧也要检查），如异常先记录及说明处理建议，不能自行删目标或篡改 GT。生成 manifest/split digest，确保官方 validation 无污染。复核真实波长顺序或传感器原始排列，不能用 index 代替已知物理波长。

### 7.2 最小工程修改

`names2datasets` 改为按列表循环注册三个域、正确 `p_datasets`、逐域 split/路径/manifest，替换只查首域的 digest 和 validation check；新 HOT2023 配置不得 val fallback train 或 test。原 IMEC16/V03 路径不受影响。建议环境/配置路径字段 `SST_HOT2023_REDNIR_TRAIN` / `_VAL` / `_TEST` 等同 VIS/NIR；`_VAL` 指训练内部验证，`_TEST` 指官方 validation；这只是新接口建议，要同步所有实际调用位置。记录域采样频率和拒绝采样原因；三域比例 [1,1,1] 候选（按域等概率），与数据量比例做对照，不声称等采样等序列覆盖。支持 homogeneous batch 交替和 mixed batch；默认 mixed 为必要功能，不能要求 B=4 每批严格三域等量，真实三域梯度用 B>=3 的特定验证 batch 或合适分步验证。

在 Processing 完成原生裁剪/归一化之后、LTRLoader stack **之前** pad 至25，逐样本保存 bool mask 与 num_bands，逐域传 domain；采用最小包装器或 collate 接口，不重写采样器。确认现有 LTRLoader stack_dim=1 对 images/anno/metadata 的实际布局：mask/domain 可以专门处理为 `[B,25]`/`[B]`，不要把标量堆叠到不存在的 dim=1；在 Actor 入口断言/明确 transpose，禁止推测。训练与验证同时使用这条链路。Actor 不再由 padded C=25 生成全真 mask、不再 domain=zeros；legacy V03 单域路径保留。`model.forward` / encode_template / track_frame 使用真实域及 mask，在线 tracker 从明确 dataset/sequence metadata 获取，不根据首样本或通道数硬编码；未知域 fail fast 或明确启用经过测试的 shared-only 泛化模式（非本任务默认）。

### 7.3 多域训练及评价

IMEC16 原35/5训练内部划分保留用于和当前 V6 匹配结构对照；正式主线 HOT2023 ALL 三域统一训练及同一 checkpoint 分域/全域测试。先验证原 CSSTrack/DaSSP-Net 在同协议的有效基线（有可合法使用的权重和数据时），检查坐标/归一化/指标，不能虚构基线。HOT2023 official validation 不用于 epoch/超参选择；训练内部 val 选择 checkpoint，最终全域测试按原 OPE 及官方聚合方式，不直接平均三域 AUC 冒充 ALL（可附 macro-average 单独标记）。结果使用 domain-qualified 序列目录以防同名覆盖，报告真实序列数、AUC、DP@20、成功/精度曲线、FPS、Params/Trainable Params/FLOPs或MACs及计数定义、峰值显存（allocated/reserved）和硬件。FPS 统一含/不含预处理及数据加载口径，warmup/synchronize，禁止仅推理禁用模块冒充消融。

## 8. 建议工程结构、配置及兼容性

优先检查实际文件组织，以下仅为新增建议，不声称现有文件：

```
sst_samtrack_v04/
  __init__.py
  config.py                  # V04Config / checkpoint metadata
  model.py                   # staged shared forward / online
  spectral.py                # 复用 v03 TCSA 兼容组件 + enhanced native encoder
  spectral_vit.py            # 实际 ViPT block wrapper
  interaction.py             # staged BSSI + nonlinear group fusion
  pretrained.py              # audited ViPT mapping + reuse AQA/SAM
  # 优先 import v03 已验证 HiViT/SAM/temporal/head, 需要时新增薄 wrapper
experiments/sst_samtrack/
  v04_native_only_imec16.yaml
  v04_vit4_imec16.yaml
  v04_vit12_imec16.yaml
  v04_hot2023_all.yaml
  v04_hot2023_rednir.yaml
  v04_hot2023_vis.yaml
  v04_hot2023_nir.yaml
  # smoke / overfit / pilot 配置独立命名
```

新增 `MODEL.V04`（不覆写 V03 YAML、旧 saved cfg）：`ENABLED`, `MODE`, `C_MAX:25`, `GROUP_COUNT:2`, `SPECTRAL_DIM:128`, `WINDOW_ATTN_DEPTH:1`, `WINDOW_ATTN_HEADS:4`, `TARGET_AGG:true`, `NUM_DOMAINS:3`, `DOMAIN_ADAPTER:true`, `DOMAIN_ADAPTER_DIM:32`, `SPECTRAL_VIT_ENABLED`, `VIT_DIM:768`, `VIT_DEPTH:4`, `VIT_BLOCK_INDICES:[0,1,2,3]`, `VIT_STAGE_ENDS:[2,4]`, `FROZEN_VIT:true`, `VIT_CHECKPOINT`, `CE_KEEP_RATE:1.0`, `FROZEN_HIVIT:true`, `PROMPT_BLOCKS:[5,12]`, `PROMPT_DIM:16`, `REVERSE_PROMPT:true`, `SAM_VARIANT:tiny`, `SAM_ENABLED:true`, `SCTM_ENABLED:true`, `CONTEXT_DROP:.1`, `HISTORY:4`, `HIVIT_INPUT_NORM:true` 等。实际 schema 与原配置系统一致；不要留下无效 YAML 参数；断言互斥项、合法 block indices、权重是否确实加载。数据配置明确 `DATA.TRAIN.DATASETS_NAME:[HOT2023_REDNIR,HOT2023_VIS,HOT2023_NIR]`, ratio [1,1,1]，相应内部 val list，逐域 native_scale/annotation_scale。命名以真实注册名一致。每个模式只实例化/优化实际使用的组件，关闭 ViT/SAM/temporal 等不应创建无效分支。保证旧 net_type、v03 uniform/smooth_centers checkpoint 兼容回归，旧 `V03` 和新 `V04` 分派不能冲突；checkpoint metadata 严格恢复模型结构。新训练仍使用原 `tracking/train.py --script sst_samtrack --config ... --save_dir ... --mode single --use_wandb 0`，测试使用现有入口，具体命令按实测 `--help`/源码生成，不能捏造工具参数。旧版本无需 SAM2/ViPT base 文件重加载时继续保持行为。

## 9. 冻结、优化、梯度与资源

- 默认冻结 HiViT 原始 Patch/Stem/Main/pos、ViT 已真实加载 blocks/兼容 pos/norm、SAM Hiera/FPN。冻结层 eval（drop_path/dropout/BN统计按真实行为），新增适配/Head train，不能把挂在 backbone 下的新增组件一并 freeze。新位置参数若随机初始化则明确可训练。保留 autograd 通过冻结网络到前置 TCSA/3D/window/prompt/SAM 投影；不使用整个 backbone no_grad，除非明确其输入无可训练依赖且经过等价检查。
- 默认训练 q/投影/中心、3D patch、window MHSA/FFN、非线性 target pool、domain embedding/adapter、128↔768/512 映射、BSSI QKV/输出/残差、nonlinear group fusion、SCTM Query、CenterHead；无效可选分支不加入 optimizer。训练时报告真实梯度和 update，而非仅 requires_grad；分别记录 frozen unchanged、各域 adapter active/inactive、optimizer 参数组无重复/遗漏、buffer 统计。旧 optimizer 按名称含 `backbone` 分组不够准确，v0.4 用真实模块语义/参数 ID/显式前缀并处理 DDP `module.`。新组件 LR=1e-4 初始，Head 可 1e-5 候选，解冻预训练 blocks 使用 backbone multiplier .1；与 v03 对比时保持同一 head LR 或作为单独变量。默认 AdamW WD=1e-4、clip=.1、原 step scheduler（30 epoch drop24），实际配置核对。若冻 ViT 适配不足，单独验证后几层/LoRA；不要三主干同时全量解冻。
- 24GB RTX4090，现有 V6 B4 G2 T4 的报告观察16,489 MiB（GPU 整体使用值，不等于新模型峰值）；新增 4 层 ViT 主要权重矩阵约28.3M，12层约84.9M，不含 norm/adapter，实际参数与 FLOPs 必须测。ViT 每配对一次而非 G 次；独立 template stem/光谱/SAM 训练每次 forward 可共享，不跨 optimizer step 缓存可训练激活。B=1→2→4 逐级真实测，固定4 search，G2，SAM Tiny；完整12层单独测。优先使用 torch SDPA（如数学等价）、group chunk、activation checkpointing、经验证 BF16 AMP；原 FP32 为对照。训练梯度累积可达到 effective batch4/16，但不能把 microbatch1 宣称为物理 B4，报告 steps、samples、scheduler、loss scaling；BN/跨样本统计可能不同，不能声称完全等价。不要在 OOM 后自动减少 Search 或偷偷改变分辨率/组数。若不足，记录配置与显存原因，独立降规模/分块。

## 10. 必须执行的验证门与低精度排查

依次 P0—P9，PASS/FAIL/BLOCKED/NOT RUN/RUNNING/COMPLETED 必须有真实证据。不能用单元测试替代真实数据 GPU 训练。已有 v0.3 的 parity、GPU 更新、100步/200样本 pilot 仅证明旧版本，不自动继承给新版本。

P0：实际 git/源码/权重/许可证/数据审计，读取当前作业状态；GPU 通过批准宿主执行确认 `/dev/nvidia*`、CUDA_VISIBLE_DEVICES、解释器、torch CUDA 真正 matmul forward/backward；不要把 sandbox 隔离解释为服务器驱动故障，不杀他人进程。当前无 GPU 权限则记录 BLOCKED 和完整实测参数命令，不伪造 GPU 结果。

P1：旧版回归（v0.2/v0.3 strict load 与旧输入、v0.3 no-hook parity、Head/坐标），新 wrapper dense ViT block parity、实际权重映射及值相等、ViT 不可迁移 fail fast。

P2：native 15/16/25 真实解码 + 3D shape + 有效窗口 mask，测试无效填充值扰动/NaN不影响有效结果，mask key/query、无效权重和为0，空窗口报错，局部空间坐标对齐；改变 q 对 window/group relative weights 有直接影响；域路由正确、未知域报错；G1/2/3、T1/2/4、B1/2/3/4 等契约。真实三域混合 batch 与各样本单独运行比较（eval、固定归一化及随机性，允许数值容差）；训练状态 BN 变化不能混同跨样本泄漏。

P3：阶段调度检查实际每个 HiViT/ViT block 调用次数和顺序；ViT 每 pair 一次（按 stage 合计各 block 一次），SAM 每 frame 一次，组置换等价；两向 prompt 输入输出对齐，后一层确实使用前一层更新，末端反向更新进入预测；扰动每路真实影响输出；检查 frozen through-grad。无 ViT/no prompt 路径真实回归。

P4：继承原 Actor/Trainer 的 GPU 4 Search 真实 batch，各域分别及 B>=3 mixed，梯度、参数/optimizer 更新；记录峰值显存、吞吐、loss、LR。检查 domain adapter 未激活不被 AdamW 隐式改变。可选 AMP BF16 有限性、与 FP32 误差和 checkpointing 兼容，B>1 预测/GT 顺序严格核对。

P5：每个域真实固定样本、小集合100步过拟合（至少先一域再三域，记录 loss/IoU/趋势，不强设必达 AUC）；如果不收敛先检查坐标、原头输入语义、归一化、预训练、伪彩色退化、梯度和 ViT token 分布。200个真实 sample groups 的 GPU pilot 覆盖全部域、4 search、真实采样统计，保留至少第2 epoch 续训机会；报告训练/内部 val，不当正式 benchmark。

P6：完整 checkpoint 保存/sha、原 Trainer 恢复、优化器/scheduler/scaler/RNG/epoch/step/实际参数更新核对；测试构建不依赖基础 checkpoint 权重重复读取；旧 checkpoint regression。

P7：真实视频在线首帧+多帧+完整序列，各域至少一条完整序列；未来帧扰动不影响过去预测、reset、FIFO≤4、append after prediction、固定 anchor；训练 joint 置换、重复帧 mask（有 ids）、无 ids、样本隔离、T=1；训练与在线同上下文参数的局部算子一致（不能要求不同上下文整网数值一样）。诊断 train-internal GT-centered crop 单帧定位 vs 真正在线上一预测框裁剪，分辨定位失败和漂移；GT辅助只作诊断，禁止作正式指标。

P8：资源可行后实际启动分阶段训练。优先同 IMEC16 35/5、G2、T4、20k/epoch、B4或声明有效 batch、30 epochs 与 v03 V6 匹配；记录精确 config snapshot、sample/optimizer budget、seed、日志、ckpt、训练状态。HOT2023 三域作为正式主线，先真实多域 pilot 再正式 train；20k/30是初始匹配候选，不自动声称与 DaSSP 论文 训练预算相同。超参冻结后再做正式测试。若当前 v03 仍在训练，不抢占/停止；资源不足只完成能执行的门及真实可运行命令，不能假称已跑完。

P9：同一完整 v0.4 checkpoint 分域和 ALL 评价，原 OPE，统一坐标/数据协议。训练完成前不能报告测试提升；若原 CSSTrack/DaSSP 也偏低，先排查评估与数据而不是加模型。v0.3 当前尚无确认的正式性能提升，不以报告中的训练 loss/IoU 冒充 AUC。

## 11. 消融与科学问题（训练对应配置）

E1 保留 E0 的 linear pooling，避免引入窗口 Attention 时同时改变聚合规则；masked mean 作为额外单独对照。所有结构消融均独立对应训练，保持 split、seed（资源允许多次）、样本预算、更新步数、head 策略、裁剪、评价协议一致。不要推理直接禁用模块来代替正式消融；诊断开关只能标为诊断。先最小可用组合，后完整模型。

| 编号 | 原生光谱机制 | ViT | 交互 | 目的 |
|---|---|---|---|---|
| E0 | v0.3原3D+linear pooling | 无 | 原BSSI | 现有V6匹配对照 |
| E1 | E0原3D+window attention+原linear pooling | 无 | 原兼容BSSI | 仅改变窗口关联 |
| E2 | E1+target-conditioned aggregation | 无 | 原兼容BSSI | 目标条件 |
| E3 | E2 | 4层随机冻结 ViT | 同E4单向及adapter | 相同结构/可训练预算的预训练对照 |
| E4 | E2 | 4层ViPT冻结 | 光谱→HiViT | 预训练迁移 |
| E5 | E2 | 同E4 | 双向阶段提示 | 反向深层互补 |
| E6 | E2 | 12层ViPT冻结 | 双向阶段提示 | 深度/计算代价 |
| E7 | 同E5 | 同E5 | nonlinear group fusion | 修复目标组评分贡献 |

随机冻结 ViT 与预训练冻结 ViT 的比较仅说明该冻结特征空间初始化差异；有资源再做相同可训练预算的随机/预训练可微调对照、匹配容量的无 ViT 光谱编码器和保留伪彩色+原 DaSSP prompt 的完整分支对照，区分参数量和输入域迁移效应。若无资源不要声称全已完成。SAM/SCTM 在 E0-E7 固定相同；另做 HiViT+增强光谱（无 ViT/SAM）、+ViT、+SAM、+ViT+SAM、SCTM on/off（各自训练），验证三种先验必要性。HOT2023 三域：单域训练、三域共享无 adapter、三域带 adapter、可选第二阶段对应域 adapter-only；三域共用 checkpoint，adapter-only 冻结共享及其他域且核对 optimizer；不使用 test 做适配。分析相似目标干扰、背景杂波、遮挡、外观变化、尺度/低分辨率的官方可用属性；没有官方标签则标明定性选择标准，不伪造属性。记录每域表现与负迁移、分组权重和光谱响应的真实观测；不用虚构曲线。核心结论以真实 AUC/DP、效率及对照为准，而非网络更深就更鲁棒。

## 12. 张量契约汇总（默认 G2,T4,Ds128,Dv768）

| 环节 | 形状/约束 |
|---|---|
| Native Z / X | [B,25,128,128] / [B,T,25,256,256] |
| Band mask / domain | [B,25] bool / [B] long |
| qz / W | [B,128] / [B,G,3,25] |
| Group Z / X | [B,G,3,128,128] / [B,T,G,3,256,256] |
| 3D windows | Z [B,23,64,128] / X [B,T,23,256,128] |
| Spectral MHSA | flatten to [B*N,23,128] or [B*T*N,23,128], restore correct order |
| S0/Sd | Z [B,64,128], X [B,T,256,128] |
| Spectral ViT joint | [B*T,320,768], one stream per pair |
| HiViT joint | [B*T,G,320,512], one set of weights across groups |
| SAM prior joint | [B*T,320,256], existing FPN level, verify actual |
| Prompt bottleneck | Q/K/V [B*T,G,320,r] (V broadcast), affinity [B*T,G,320,320] if materialized |
| Reverse context | Ubar [B*T,320,512], spectral update [B*T,320,768] |
| Group fusion F/S | [B,T,256,512] / [B,T,256,128] |
| SCTM | existing visual/spectral query tokens and anchor; actual inner dims by source; P=4,K=4 |
| Head | [B*T,512,16,16] -> list[T] dicts, original Actor search-major order |

所有接口给出真实 assert、单元测试和可执行真实数据日志。不要使用虚拟维度掩盖模型行为。

## 13. 最终交付与执行要求

在现有工程中真实完成必要源码、配置、训练和测试入口适配。新增/更新 `docs/v04_architecture.md`（总体与TCSA/BSSI/SCTM Mermaid、训练/测试数据流）、`v04_tensor_contracts.md`、`v04_source_audit.md`、`v04_pretrained_weight_report.md` + JSON、`v04_parameter_trainability_report.md`、`v04_multidomain_data_report.md` + split manifest、`v04_validation_report.md`、`v04_experiment_plan.md`、真实 GPU 训练/评价日志及 report；原文件保留。最小化外围变更，列实际 diff、关键文件和函数、源引用、已完成/未完成、资源限制、技术风险。提供根据实际路径、实际配置与真实 CLI 验证的环境激活、GPU选择、训练、resume、测试、绘图、三域全量评估命令，保存环境/config snapshot/exit status/ckpt hash。确认所有工作都在 SSTtrack_newenv。不得把未来计划写成已执行，不允许用合成15/25样本替代真实训练，不得把未运行配置或诊断 IoU 写成正式 AUC/DP。当前仓库是私有研究内容，只在获授权的项目内处理，不将内容发到外部平台；禁止擅自 push。

请现在从 P0 开始，依据本地真实 v0.3 工程逐步实施，而不是重新输出总体分析。先保证增强原生光谱路径正确，再完成 ViPT 实际迁移、阶段同步 BSSI、三域真实链路，最后依据 GPU 可用性开展真实实验。将 V03 的原有低精度/正在运行实验完整保留，勿覆盖，勿为了追求更复杂模型跳过基础定位、权重和数据验证。

## 14. 本次 GitHub 文档包及优先级补充（与真实 v0.3 对齐）

本文件是实施主规范；同时逐一阅读 [文档索引](docs/v04_upgrade/README.md)、[架构与数据流图集](docs/v04_upgrade/architecture_diagrams.md)、[源码改造及验收矩阵](docs/v04_upgrade/source_change_and_acceptance.md)、[原始讨论整理](docs/v04_upgrade/design_discussion.txt)。既有 GitHub v0.3 文档： [架构](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_architecture.md)、[张量契约](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_tensor_contracts.md)、[预训练审计](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_pretrained_weight_report.md)、[验证报告](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_validation_report.md)、[正式配置](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/experiments/sst_samtrack/v03_v6_norm_imec16.yaml)。若早期问答的示意与真实源码冲突，以固定 SHA 源码、本任务书及源码验收矩阵为准；最新本地合法改动另行审计，不强行回退。

关键核对：当前 HiViT 20 个 main blocks，before-block hook 5/12；当前 SAM prior 是 FPN pyramid[2] 单层 256 维，而非 Stage3/4 两层；当前 QueryEncoder 的目标视觉 token/anchor 为512维（内部 attention 投影可为256），光谱128维，保留实际接口。当前 YAML HEAD.NUM_CHANNELS=256 为内部 hidden，不是512维输入被改为256。当前 v0.3 原生光谱窗口的目标条件缺失，GroupFusion 线性 q 项在组轴 softmax 中抵消，不意味着上游 q 没有作用。首轮优先 G=2、ViT 连续前4层、SAM Tiny，完整12层为对照；先保持原有归一化、采样、Head、SCTM。所有新设置均待实验验证。

严格按第10节的 P0—P9 编号执行：P4 为真实 GPU 前反传、P5 为 overfit/pilot、P6 为 resume、P7 为 online、P8 为正式训练、P9 为正式评价；补充矩阵与此编号一致；正式选择 checkpoint 和超参只使用训练内部 validation。任何 v0.4 指标在真实运行前均为 NOT RUN。只在用户明确授权的私有仓库中操作，不上传本地权重、数据或未经许可的日志。此次文档提交本身不表示源码、训练或实验已实施。
