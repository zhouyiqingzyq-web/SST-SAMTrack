# Codex 实施提示词：SST-SAMTrack v0.6（方案 C 最终修订版）

> 将本文完整交给 Codex，或在项目根目录中要求 Codex 阅读并执行 `docs/v06/SST-SAMTrack_v06_Codex_Prompt.md`。配套依据：`docs/v06/SST-SAMTrack_v06_Design_and_Decision_Record.md`。本文是开发任务，不表示 v0.6 已实现或已验证。仅在用户指定的私有仓库及本地/服务器工作区操作。

## 0. 角色、任务与优先级

你是熟悉高光谱单目标跟踪、PyTorch、CSSTrack、DaSSP-Net、HiViT、ViPT、SAM2.1、Transformer 和科研复现的资深工程师。请直接审计、修改、实现、测试当前 SST-SAMTrack 项目，不要只写方案、伪代码或空壳。目标是在保留 v0.5 可复现性的前提下，新增独立 v0.6，实现 NSRA（方案 C）、BSSA、CSTP、USSTD 及标准 anchor-free 预测；强化最终定位的多源信息利用、健壮性与泛化能力。最新明确的用户决议高于旧版 docs、早期草案和你自行推测的建议。

硬约束：1 template、3 search、3个 HiViT 动态 Group（每组3真实波段）、1个 SAM2 独立动态 Group（3真实波段）、独立原生全波段 ViPT；每 HiViT group 4 query，共12 latent tokens。动态选择参考 CSSTrack，不把方案 B 的 Top12 第四组当默认，也不把旧 SAM 软投影或 Gaussian width 当默认。以 ViPT 为光谱枢纽的深层双向 BSSA，所有分支共同进入时序与统一 Decoder。禁止可靠性/置信度阈值、gate 控制是否写入、Reference Box/anchor、人工波段互斥、卡尔曼或手工运动修正、经验模板更新、触发式重检测、Hann window 和多个预测框人工组合。允许合法 mask、固定 Top-K 数量、标准 argmax、归一化 epsilon、配置超参数、数值/边界合法性校验。不要新增不必要模块、MoE/Mamba、扩散、掩膜伪标签或重复损失。旧版本代码、既有权重及日志完整保留。

## 1. P0：真实项目与公开源码审计（先做）

1. 执行 `git status --short`、`git log -1`、检查当前分支、AGENTS.md、README、环境、路径、现有实验和权重；不得覆盖用户未提交修改、删除文件、强推、切换仓库可见性或对外共享。优先独立开发分支/工作树，记录 base commit；新增 v0.6 与旧版本共存，兼容已有运行。
2. 读 v0.4/v0.5 model/config/spectral/group_temporal/fusion/spectral_matching/interaction、`sst_samtrack_v03/spectral.py`、`sam_prior.py`、`sst_samtrack/head.py`、`online.py`、`lib/models/csstrack/csstrack.py`、`lib/train/actors/{csstrack,sst_samtrack}.py`、实际 builder、sampler/processing、trainer、参数/测试 tracker、metric tools；沿真实调用链定位所有硬编码2 groups/4 search、缓存、Hann、margin、match loss阈值、冻结及权重加载。列出函数、真实路径、张量 shape、调用者及迁移方式，不凭名称猜测。
3. 读 `docs/v05/validation_report.md`, `SNAPSHOT_README.md`, `baseline_and_failure_audit.md`, `architecture.md`, `tensor_contracts.md`, `reference_source_audit.md`, `experiment_plan.md`。当前仓库截面是30 epoch训练完成，正式测试 ep1–4: 62.64/83.69,62.94/85.38,62.86/85.20,62.10/83.27（AUC/DP%，非最终最优）；检查服务器是否已有更新的完整 metrics/status/hash，不覆盖已有记录、不终止现有训练/测试、不伪造未完成结果。必要时只读归档至新目录。保留 v0.4 官方全训练及现有 v0.5 baseline/fusion/sstd/match/scfa/GT-center 对照。
4. 重点核对真实 CSSTrack BandSelection/SaRE 与 cg_loss；DaSSP-Net、SSTtrack、ProFiT、SAM2 官方 Hiera/FPN、SUTrack/TGTrack/UETrack 标准 decoder/actor，及 AQATrack/ODTrack 时序实现。参考配套文档公开链接；记录实际 commit、license、源码文件、真实训练入口、权重/数据/说明与可运行性。没有 Python/仅 README 的项目不能列为已移植或已复现。不要发送私有数据到公开检索、第三方服务或新仓库。预训练权重仅使用授权且无测试污染的来源；保留 DaSSP-Net ViPT_all.tar、原 HiViT、SAM2.1 tiny、原 head 权重的独立来源/mapping 核验，新 head 不强行加载不兼容参数。

## 2. P1：统一预测先导及模块化接入

新增 `sst_samtrack_v06/`（可根据现有组织合理合并文件），包含 config、model、structures、nsra、bssa、cstp、usstd；最小修改统一配置/模型构建器/actor/loader/trainer/test tracker/online/checkpoint/metric 接口。实现配置开关和严格 shape/validity 检查，所有配置真正传入模块，不生成无人调用的源码。先使用 v0.5 前端做 USSTD 独立对照；保持 v0.5 入口/结果/权重不变。记录当前数据流与依赖，再按 P2–P5 接入最终方案。

## 3. P2：NSRA / DDSG（方案 C，必须）

- 输入 Z:[B,Cmax=25,128,128]，X:[B,T=3,Cmax,256,256]，band_mask bool:[B,Cmax]，domain long:[B]；15/16/25有效波段，padding 先清零再编码，禁止固定16通道假设。至少9有效波段，不满足给出明确异常；支持不同域同 batch。
- 共享逐波段空间 descriptor encoder（Conv/Pool/Linear/LN/Embedding）输出 E_z/E_x:[B,C,32]；共享基础描述符、独立 HiViT/SAM `SpectralCorrelation`，各 MHA(32,8) 以当前 Search 为 Q、初始 Template 为 K/V。ReLU 后 Gram R=UU^T，屏蔽无效行列、对角，按样本安全归一化，按有效非自身数计算相关行均值；稳定 masked argsort/TopK。HiViT top9 reshape[B,3,3]；SAM top3 [B,3]；每个 pair Z/X 同一有序索引、torch.gather，HiViT 内九个不重复，SAM 内三不重复，允许两分支重合；不固定索引、不强制 SAM 从剩余波段选择。保留 band identity（域内索引/真实波长仅有元数据时）。
- 共享 HiViT 参数而不是复制三个独立 Backbone；SAM 独立三波段输入，可加恒等初始化3→3 Conv1x1 adapter；使用各自预训练 normalization。去掉 v0.6 SAM 主路径 sam_queries、sam_center_logits、sam_weights、Gaussian width=.18；历史软投影只在 ablation 保留。原生 Native+ViPT 独立访问全部有效波段，不受 top9/3 影响。
- 硬索引不可微：实现两个相关头独立的 masked self-expression CG 损失（Z/RZ、X/RX，按样本与有效元素归约、epsilon 防零）；两个头均值，初始 CG_WEIGHT=1。另实现连续 R→per-band patch tokens P:[B,C,N,D]→masked aggregation+projection→[B,N,Ds] 的两条分支特定连续适配路径，送入 BSSA；原生 full-band 主路径不替换。旧 triplet windows 不等于 band tokens，须显式实现可微 per-band 路径。定位损失通过连续路径回传相关头，分别测试 CG-only、tracking-only 梯度；不得声称硬排序可微。无固定可靠性/相似度筛选或 STE/Gumbel 默认。
- Template 缓存原始第一帧 native crop、mask/domain、无 Search 依赖的描述符和原生/身份特征。每个 Search 重新动态分组 Z/X，重算依赖分组的 HiViT Z stem、SAM Z features；pair-conditioned 中间特征不得错误缓存。初始化后不再读取 GT，不把预测框用于模板更新。动态组变化保留 band identity，训练/在线一致。

## 4. P3：BSSA 三分支同步深层双向交互（必须）

以原生全波段 ViPT 为交互枢纽，安排两个真实 Backbone 中间层交互点：HiViT 候选 block5/12，ViPT 候选2/4，SAM Hiera tiny 按真实 stage/channel/resolution 定位，实际核查后在 docs 记录。使用标准 pre-LN、Q/K/V/输出 Linear、MHA、Residual、FFN；统一 interaction dim256、8 heads。异构空间 token 长度允许不同；只在逐位置融合时空间对齐，分别保持 Z/X 位置编码。

每个阶段从同一快照 v0/s0/a0 计算 dv=S→V（逐组，包含全波段及 HiViT 连续关系 tokens）、da=S→A（包含全波段及 SAM 连续关系 tokens）、ds=[V,A]→S（所有 group token 独立保留，禁止预先 mean 压缩；来源 embedding）；统一 `v=v0+dv; s=s0+ds; a=a0+da`。各 delta 同形，不反复串行覆盖；交互结果进入后续 HiViT/ViPT/Hiera blocks。特别是 SAM 全波段注入必须发生在实际 Hiera 中间层并被后续层和 FPN 消费，不能只在 frozen SAM 输出上接残差后宣称深层注入。可选后部 HiViT↔SAM 直接双向交互独立 ablation，默认关闭。提供 pre/post 注入 hook 或可验证测试证明输出变化、adapter 梯度及后续层实际消费。

冻结三个 pretrained backbone 主体，训练 input adapter、native encoder、descriptor/两个 correlation heads、LoRA/adapter（默认 adapter bottleneck64 可核验）、BSSA、CSTP、USSTD、Head。不要对含可训练中间层的整个前向使用 no_grad；仅冻结 requires_grad，保留反向路径。列出所有 trainable/frozen 名称、numel、optimizer groups、LR、pretrained load coverage；冻结 hash 前后不变，新权重确实更新。不要默认解冻全部模型。

## 5. P4：CSTP 多源隐式因果传播（必须）

三 HiViT groups，每组4 query，共12 state tokens；SAM 不另增独立时序组。Band identity 从三个有序原生索引 embedding+MLP 得到，注入各 group/SAM；group-specific spectral tokens 由视觉+真实 band identity 对全波段 tokens attention 得到，不能简单 expand 全组共享谱。12 query 跨组 self-attention，再访问当前组特征、native/ViPT、SAM、稳定初始 Z identity、全部历史12 latent tokens。标准 Transformer 递归状态 `H_t=Decoder(Q_t,[Z,V_t,S_t,A_t,H_prev])`，state `[B,12,256]` 固定大小，初始由模板 identity 与 learnable slots，训练3 search 顺序 unroll 跨帧梯度，推理同 step 无 GT、detach state，不依赖绝对 frame number、不跨未来、不周期重置、不按分数写入、不使用 anchor/reference boxes。已有 frame IDs 仅用于采样排序/因果断言。旧 FIFO 对照 history=2（3 search），不得与递归混用；记录长序列漂移风险和显存。实现 `init_state/step` 统一训练在线接口，验证未来帧扰动不改变过去输出、eval 模式同 crop 的 step parity。

## 6. USSTD / Head（核心，必须完成）

输入三组 HiViT `[B,G,N,512]`、独立 native、增强 ViPT、增强 SAM、稳定 template、12 temporal tokens、可选真实 fine spatial、band identity。通过 `[B,N,G*512]` 动态 G 投影至256（默认1536→256），保留每组身份信息；独立 LN+Linear、来源 embedding、适配空间位置/时序编码；native/ViPT/SAM/Z/H 作为 memory，不可只输入融合后单一 feature。使用两层标准 `nn.TransformerDecoderLayer` (batch_first=True,norm_first=True,activation=gelu,d_model=256,nhead=8,dim_feedforward=1024,dropout=.1)+最终 LN，dense search self-attention + 多源 cross-attention + FFN。真正处理空历史、padding mask 和各 source shape；来源权重/梯度诊断，必要时分源 cross-attention 对照，不设固定比例。保留各分支直接跳连；新主路径去掉重复 late fusion、独立 spectral matcher、score gate。

首版 stride16/16×16，标准共享 Conv + GroupNorm + decoupled Center/Size/Offset，合法宽高与连续偏移，输出 `pred_boxes,score_map,size_map,offset_map`，统一坐标契约。GT-center 仅训练回归监督索引，目标 heatmap Focal、GIoU/L1；不将 GT/reference box 输入网络。`L=Focal+2*GIoU+5*L1+CG_WEIGHT*(Lcg_hivit+Lcg_sam)/2`；按3 Search 正确归约。在线 argmax + 同位置学习回归，禁 Hann、margin=10式人工修正、NMS/候选框融合/score阈值；只保留合法图像边界裁剪。验证坐标换算、offset 范围、stride/heatmap 对齐。独立 stride8 增强配置从真实 SAM FPN/HiViT 中间特征32×32经 lateral 1×1、upsample、3×3 refine，不得假称插值恢复细节，必须同步改 actor/heatmap/head/decode。仅输出一个 bbox。BN/GN、GT/predicted-center 为独立实验；旧 v0.5 仍可按其原协议测试。

## 7. 数据、训练、测试与超参数

保留原有 HOT2023 数据读取、原生 radiometric scaling（核对1023）、采样和裁剪接口，15/16/25有效波段先裁剪再 padding；训练109序列33547帧，官方 validation 87序列28430帧是 test，不建立训练 val loader 指向 test。审查同名序列和帧级重复；不擅自剔除数据、改协议或泄漏。必要开发划分只来自 train，选择锁定后 full train。训练同序列1 template+3非连续按因果顺序 search，GT jitter crop，三帧全部监督；测试连续逐帧围绕上一预测 crop，首帧GT初始化。OPE/AUC/DP@20/OP50/75 沿用原指标脚本，逐序列宏平均、完整预测、域级/序列级结果，不能用 test 最优 epoch 作调参依据。

默认 template128 factor2 center/scale jitter0；search256 factor4 center jitter3.5 scale jitter.5；max interval400、每 epoch10000 sampled items、等域采样；30 epoch，AdamW LR1e-4 WD1e-4，LR drop24、grad clip.1（核对原配置），B4候选；Group3/1，K3，corr32/8，BSSA 2 stages 256/8，CSTP 12×256，USSTD 256/2/8/1024，stride16，no Hann。环境 `SSTtrack_newenv`，优先复用现有依赖，记录 CUDA/Torch 与真实 GPU；B1/B2/B4 逐级测试，不能假定24GB支持B16；BF16 parity/梯度累积有效16仅独立验证。2G×4T→3G×3T=8→9（仅组合数+12.5%），实际 FLOPs、显存、FPS实测。新 run 使用独立 output/日志/权重目录，不覆盖任何 v0.5 记录。

## 8. 验收门槛与实际执行（不可只声明通过）

- 编写可运行 pytest/单元测试：15/16/25域混合、mask invariance（padding任意改变不影响结果）、空 mask/少于9有效波段异常、两组索引合法/不重复/同 Z/X/跨分支可重合、未来帧不影响过去、动态组实际变化、独立 native 上游不受分组影响、三 Search 梯度、两个 correlation heads CG-only/loc-only 梯度、各分支/adapter/USSTD 梯度、SAM 中间层注入生效、冻结 hash、首帧/长序列恒定 state、eval step parity、坐标/边界/小目标/数值、严格 checkpoint restore/resume 和旧版本回归测试。单纯 attention 权重/有接口不能证明分支有益。
- 执行 compile/import/CPU synthetic smoke（清楚标 synthetic），再有权限且 GPU 空闲时用真实三域样本做 B1/B2/B4 前反向、100-step 固定样本过拟合、200-item pilot、恢复实际 optimizer 更新、三域连续 online。记录真实命令、退出码、日志、loss、grad、param delta、GPU峰值 allocated/reserved；失败修复再跑。资源不可用写 BLOCKED 与确切原因，不虚构 PASS。
- 只有前置门槛全部通过且 GPU/磁盘足够、不影响既有任务时，准备/按当前用户授权执行正式训练。不要为追求进度跳过验证或自行停止其他用户进程。记录 checkpoint SHA-256、全量训练/测试命令、每 epoch status、完整预测帧数，测试指标只标真实完成；未执行 NOT RUN。给出可直接在服务器 `conda activate SSTtrack_newenv` 后运行的实际命令（通过真实入口 --help/配置解析确认，不编造参数）。

## 9. 独立训练消融与阶段决策

按配套设计文档第11节建立可运行 YAML/manifest（H 2G4T/2G3T/3G4T/3G3T；G 旧投影/动态/+identity/+跨组；S0–S6 旧软/无高斯软/共用G1/Top12/独立Top3/连续路径/adapter；B0–B6 分支双向及多源时序；D 各 source；E decoder、GT-center、GN、stride；T FIFO/递归）。先 USSTD 旧前端先导、再方案C、再 BSSA、CSTP、完整模型；禁止一次性改所有模块却无对照。消融独立训练而非推理临时遮挡；固定其他条件/随机种子并说明不同 Search 的监督预算。至少报告参数、FLOPs（可核查口径）、同步端到端 FPS、显存、AUC/DP/OP50/75 分域、失败案例。oracle GT crop 仅诊断、不得作为正式结果。任何收益用实验验证，不承诺 SOTA，不写预估指标为真实值。

## 10. 交付与结束条件

1. 实际可运行源码、配置、测试、最小接入，保留旧版本与项目原有工程规范；提交前检查 `git diff --check`、git status、无数据/密钥/模型大文件/私人路径泄漏。遵守 license 并记录继承/改写来源。
2. `docs/v06/` 新增或更新 architecture.md、tensor_contracts.md、reference_source_audit.md、inheritance_manifest.tsv、experiment_plan.md、validation_report.md、reproduction_commands.md、source_changes.md；提供总图/分支交互图/时序/解码图（Mermaid），逐条对应本提示词。不得覆盖本设计记录和提示词，除非用户另行要求。
3. 最终汇报：base commit、改动文件与具体功能、默认配置与冻结/训练参数、真实测试清单 PASS/FAIL/BLOCKED/NOT RUN、指标证据/路径、已知问题、可执行训练/测试/恢复命令、后续对照。不把代码草案、合成测试、未跑的训练或推测说成完成。若某要求与实际仓库冲突，记录证据、采取最小兼容修复，不悄悄降低硬约束；若资源不足先完成可验证部分、明确阻塞。

请现在从实际仓库审计开始，按阶段实现并验证，不要停留在分析。未经进一步授权不要将源码变更推送到主分支或覆盖已有成果。仅将明确授权的内容保存到指定私有仓库。
