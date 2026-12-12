# v0.4 源码改造、张量及验收矩阵

基于固定提交 db6565660a3e0a9169a19bb9747ffabfbb3a34a2 的实际源码和报告。下列行动是待 Codex 实施的要求，不是已完成的代码。

## 1. 源码级定位与最小修改

| 源文件（固定版本） | 现状与风险 | 修改与验收 |
|---|---|---|
| [spectral.py](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/sst_samtrack_v03/spectral.py) | NativeSpectralEncoder.forward(image,band_valid)，3D→LN→Linear→softmax→sum；无 q/domain | 新版保留 Conv3D，窗口 mask、光谱轴 attention、非线性 q/domain 条件聚合；保留 smooth_centers、相同 Z/X 投影；逐样本域和波段位置 |
| [model.py](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/sst_samtrack_v03/model.py) | V03Config/V03TemplateState；逐组 spectral=[...] 闭包，独立更新；domain/wavelength 参数未实际使用 | 新 V04Config、状态及模型；所有组同步推进，ViT 一次/配对，反向更新一次；训练、encode_template、forward_step 一致；旧模式不动 |
| [hivit_tracking_backbone.py](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/sst_samtrack_v03/hivit_tracking_backbone.py) | 20 main blocks，hook before block，direct combine/recover | prepare/run_range/finish 等薄接口，原 state_dict 不变，no-hook parity；索引5/12、运行范围及次数断言 |
| [interaction.py](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/sst_samtrack_v03/interaction.py) | SpectralPrompt Q/K visual，V spectral，reverse；GroupFusion 线性 q 抵消 | 新共享 snapshot / reverse once，非线性评分；固定输入改变 q 的测试；最终光谱残差参与预测 |
| [sam_prior.py](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/sst_samtrack_v03/sam_prior.py) | pyramid[2] stride16，256-d，最后 hook；非两个独立阶段 | 复用同一 encoder/归一化/注入，SAM per-image 一次；独立实验再研究多尺度 |
| [query_temporal.py](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/sst_samtrack_v03/query_temporal.py) | QueryEncoder.anchor 使用独立 stem 与 native template；visual 512，spectral 128；history4 | 复用；独立模板 Sd；训练/测试共享 token encoder，SCTM 跨样本隔离 |
| [pretrained.py](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/sst_samtrack_v03/pretrained.py) | AQATrack strict map | 新 ViPT allowlist、SHA256/源索引/值相等/覆盖率；冻结实际加载的 blocks；fresh 与 full restore 分离 |
| [config.py](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/sst_samtrack_v03/config.py) | V03 saved config 兼容 | 新 net_type/V04，保存深度、层索引、CE、域映射、输入归一化；旧 checkpoint regression |
| [base_functions.py](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/lib/train/base_functions.py) | 单域 names2datasets、首域 split/digest、val fallback、optimizer 名称判断 | 按 list 逐域注册、逐域 scale/manifest/validation，禁新模式 val fallback；显式 optimizer 参数组 |
| [sampler.py](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/lib/train/data/sampler.py) | 原 sampler，已有可选 frame_ids | 保留采样，传递真实元数据；processing 后 stack 前 padding |
| [Actor](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/lib/train/actors/sst_samtrack.py) | padding 太晚、domain=zeros | mixed batch 读取真实逐样本 mask/domain，保持 search-major loss/GT |
| [Tracker](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/lib/test/tracker/sst_samtrack.py) | v0.2/v0.3 版本恢复 | v04 严格恢复、真实域 metadata、序列重置、在线前向；保持预测框裁剪及评价协议 |
| 新 spectral_vit.py | 当前不存在 | 真实 DaSSP/ViPT blocks wrapper，位置、CE keep rate=1、dense index 对齐、输入迁移；无完整伪彩色第三 Tracker |

## 2. 上游源码参考（实际使用前记录 commit / license / diff）

| 来源 | 入口/重点 |
|---|---|
| [CSSTrack](https://github.com/hscv/CSSTrack) | [hivit.py](https://github.com/hscv/CSSTrack/blob/main/CSSTrack-HOT2020/lib/models/csstrack/hivit.py)、[base_backbone.py](https://github.com/hscv/CSSTrack/blob/main/CSSTrack-HOT2020/lib/models/csstrack/base_backbone.py)、[csstrack.py](https://github.com/hscv/CSSTrack/blob/main/CSSTrack-HOT2020/lib/models/csstrack/csstrack.py)、combine/recover、原训练测试 pipeline |
| [DaSSP-Net](https://github.com/hscv/DaSSP-Net) | [vit_ce_prompt_all.py](https://github.com/hscv/DaSSP-Net/blob/main/lib/models/vipt/vit_ce_prompt_all.py)、[patch_embed.py](https://github.com/hscv/DaSSP-Net/blob/main/lib/models/layers/patch_embed.py)、[domain_adapter.py](https://github.com/hscv/DaSSP-Net/blob/main/lib/models/vipt/domain_adapter.py)、[QRN3D.py](https://github.com/hscv/DaSSP-Net/blob/main/lib/models/vipt/QRN3D.py)、真实 CEBlock、deep_all 多域配置及 loader |
| [ViPT](https://github.com/jiawen-zhu/ViPT) | 原 tracking ViT 及 prompt/CE、权重加载 |
| [SSTtrack](https://github.com/YZCU/SSTtrack) | 空谱时跟踪和共性工程 |
| [SAM2](https://github.com/facebookresearch/sam2) | Hiera、FPN/image_encoder、真实 checkpoint |
| [SAMURAI](https://github.com/yangchris11/samurai)、[SAM2Long](https://github.com/Mark12Ding/SAM2Long) | 参考在线跟踪，不将 mask decoder 或复杂 memory 直接作为默认模块 |

所有上游路径以实际 checkout 为准，记录 SHA，禁止复制不兼容完整 lib；不要把公开原始 ViPT 和 HSI-trained DaSSP 权重混为一谈。

## 3. 主要张量契约（G2、T4）

| 对象 | 形状 | 约束 |
|---|---|---|
| Z / X | B×25×128×128 / B×T×25×256×256 | 真实 mask/domain |
| band_valid / domain | B×25 / B | bool / long |
| group W | B×G×3×25 | 模板决定，所有 search 共享 |
| 3D windows | B×23×N×128（X 可 BT） | N=64/256，mask 13/14/23 有效窗口 |
| spectral MHSA | (B*N)×23×128 | 沿窗口轴，非 L*N |
| Sd | B×N×128 | 条件聚合+domain，保留原生残差 |
| grouped joint U | BT×G×320×512 | direct 64Z+256X |
| spectral ViT joint V | BT×320×768 | 同一配对仅一次，不复制 G |
| SAM prior | BT×320×256 | FPN[2]；Z一次/X一次 |
| BSSI forward logits | BT×G×320×320 | bottleneck r=16/32；同一 S snapshot |
| BSSI reverse | BT×320×768 | 聚合 G 后一次更新 |
| fused F / S | B×T×256×512 / B×T×256×128 | 供 SCTM 使用 |
| fixed anchor | B×4×512 / B×4×128 | 独立模板，无 search 信息 |
| per-search target tokens | B×T×4×512 / B×T×4×128 | 实际 QueryEncoder 输出；内部 q/k 可为256 |
| head | BT×512×16×16 | hidden=256，score/size/offset |
| boxes | 每 slot dict；Actor search-major T*B×4 | 预测与 GT 对齐 |

## 4. 关键数学与工程陷阱

- 原生 window mask = band_valid.unfold(1,3,1).all(-1)。无有效窗口报错；无效输入包括 NaN 先清零；Attention 的 key mask 与无效 query 清零均要做。若原生坏波段造成有效波段不在任何有效三连窗口，必须记录并显式定义处理方案（如经过验证的单波段补充路径），不能以“全部有效波段参与”掩盖覆盖缺口。
- target pool: score(j,n) = w^T GELU(We E(j,n) + Wq qz + Wd ed + Wp posj)。沿 j masked softmax。固定 E/domain 改 q 验证权重及梯度，避免线性加法常数抵消。
- GroupFusion 同理：score(g)=w^T GELU(Wu Ug+Ws S+Wq qz)，沿 G softmax；验证非线性条件直接作用。组间置换测试须同时置换已生成组 token/组标识，固定 q/S，关闭随机性；完整 TCSA 的具有独立语义的组不要求任意替换。
- 新 ViT 不是 HSI 预训练的物理光谱主干：ViPT Blocks 主要沿空间 Z/X token 学习，窗口 MHSA 才沿光谱轴学习；128→768 是新训练映射。
- 真实 HiViT stage 调度为 [0,5), [5,12), [12,20)。原光谱共享更新要避免原地修改和依组顺序累积；4层 ViT 可 [0,2),[2,4)，最终 reverse 进入读出，所有层精确一次。
- 训练 sample 参考模板不一定为物理首帧；仅测试首帧 GT。默认训练 joint_bidirectional 允许其他 search（含未来采样），不能声称因果训练；测试严格因果。记录 history 预时序 token、预测后 append/reset。
- SAM2 prior 的真实输出只有 FPN[2]，不是同时使用 Stage3/4；512是 Head 输入、256是 hidden；保持 normalized HiViT 的独立 RGB mean/std，不能套原生波段。
- ViT checkpoint 实际源权重缺失则报告 BLOCKED，不冻结随机块冒充预训练；随机初始化对照与预训练对照必须同结构、同冻结策略/预算，并补充可训练随机模型对照以区分冻结随机的不利条件。
- Domain adapter 缺席域的 AdamW 权重衰减及历史动量也可能更新参数，需验证 grad=None/适当路由；真实混合 batch 要核实 LTRLoader stack_dim=1 的 metadata layout。
- 正式数据划分从真实目录确认，HOT2023 official validation 仅 test，不擅自删重复序列、改标注或用合成15波段代替真实样本。发现污染需报告并经授权形成 manifest。

## 5. 验收清单（全部 v0.4 初始状态 NOT RUN）

| 编号 | 验收项 | 证据/失败处置 |
|---|---|---|
| P0 | 本地 git、权重、数据、许可证和真实 GPU 权限 | 源 SHA / 文件 SHA256 / split manifest / GPU matmul+backward；不杀已有任务 |
| P1 | 旧版回归、ViPT 严格迁移、CE off、ViT wrapper parity | 原输出及旧 checkpoint strict；key/shape/dtype/index/value equality；dense token 数与位置 |
| P2 | 原生三域真实编码、mask、q、域路由及混合 batch | 真实三种域、padding 扰动/NaN、全有效权重和、固定输入 q 权重变化、单独 vs mixed eval、B/T/G 契约 |
| P3 | BSSI stage/组一致性及冻结层梯度路径 | hook 计数、共享 snapshot、组置换、reverse 影响预测、SAM 编码次数；无ViT/Prompt回归 |
| P4 | 继承原 Actor/Trainer 的真实 GPU B1/2/4、T4 前反传 | B≥3三域 mixed 验证、B>1预测GT顺序、frozen unchanged、梯度与更新、缺席域 adapter、optimizer 无遗漏、显存、AMP |
| P5 | 100步真实样本 overfit、200样本组 pilot | 固定数据、loss/IoU趋势、梯度、实际更新、域采样计数；失败先诊断，预留续训机会 |
| P6 | checkpoint 保存/恢复/续训 | optimizer/scheduler/scaler/RNG/epoch/step/实际参数更新；无 base 权重重载；旧 checkpoint regression |
| P7 | 三域真实视频在线跟踪与时序隔离 | 每域至少一完整序列；T1/T4、未来隔离、缓存 reset、预测后 append、同帧 mask 与无 frame IDs |
| P8 | 正式对照及 HOT2023 ALL 联合训练 | 同协议 IMEC16 及三域真实 pilot 后正式训练；内部 val 选择；记录完整配置、权重和实际运行状态 |
| P9 | 同一完整 checkpoint 三域+ALL正式测试 | 原 OPE 和官方聚合；真实 AUC/DP/效率；无资源则 BLOCKED |

## 6. 实验对照（非已有结果）

| 实验 | 控制变量 |
|---|---|
| v0.3 normalized V6 | 当前真实 G2 IMEC16 基线，不覆盖 |
| E1 / E2 | E1 保留 E0 的 linear pooling 仅加窗口注意力；E2 再加真正目标条件聚合；masked mean 独立对照 |
| E3 / E4 | 同构随机/ViPT预训练 ViT，先单向 prompt，公平参数训练预算 |
| E5 | 双向阶段交互 |
| E6 | 4 vs 12 层，必要时2/6 |
| E7 | 非线性 GroupFusion |
| 先验2×2 | spectral ViT / SAM on-off 对应训练，均保留必要3D光谱分支 |
| SCTM | 对应训练 Query temporal on/off |
| 多域 | 单域 vs shared joint no-adapter vs joint adapter；可选第二阶段 |
| 补充对照 | 原 DaSSP 式伪彩色+HSI prompt 分支；HiViT移除对照需匹配512维Head接口并记录其差异；知识蒸馏属于后续可选 |

报告 AUC、DP@20、成功率/精度曲线、参数/可训练参数、FLOPs/MACs定义、FPS/显存。属性按真实数据标注（背景杂波、相似干扰、遮挡、外观变化等可用项），不可编造材料标签；仅凭定性案例不能证明物理材料判别。ALL 按原官方协议汇总，不等同三域简单平均。比较结构改进必须统一数据 split、训练预算、Head、输入归一化等；新 checkpoint 不根据最终测试指标挑选。

## 7. 当前已知证据与资源

- v0.3 AQATrack HiViT 303/303、Center Head 90/90；SAM Tiny 162/162；ViPT 0项。state_dict 条目不是层数。证据见 [权重审计](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_pretrained_weight_report.md)。
- 当前 normalized V6 的 G2、T4、B4、20k samples/epoch、30 epoch，IMEC16 内部 train/val 35/5，SAM Tiny、AMP false、HiViT 输入归一化 true。报告记录的训练 loss 及GPU占用不等于正式测试精度。v0.3实时作业状态须宿主核实。
- ViT 768维、MLP倍率4 的主要矩阵参数约7.08M/层；4层28.31M、12层84.93M，不含其他参数与激活。资源实际验证，固定T4，优先 B1/2/4，必要时显式 BF16、checkpointing、grad accumulation。
- 旧 v0.2 测试日志（用户提供）：epoch10 27.25/45.71%，20 26.03/39.79%，30 26.73/41.00%，不代表 v0.3 或 v0.4 的性能。
- v0.4 所有数值结果待测。本文件仅列实施验收要求，不修改现有源码、配置或运行任务。
