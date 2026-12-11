# SST-SAMTrack — Codex 全流程科研工程实施任务书

**Spectral–Spatial–Temporal Adaptation of Segment Anything Model for Hyperspectral Object Tracking**  
版本：v0.2（修订版，2026-12-10）| 工程对标 + 多 Search 并行跨帧联合学习 | 状态：待源码审计、实现与真实实验验证

**本文件完整替代此前 v0.2：训练不强制真实帧号排序、连续采样、逐帧递归或维护在线 FIFO；默认联合跨帧注意力，在线测试仍严格因果。此前冲突条款失效。**

## 0. 给 Codex 的执行指令

你是高光谱单目标跟踪、PyTorch、SAM2.1 和科研工程复现专家。请在当前授权工作区内建立独立项目 SST-SAMTrack，实现本文所有必选模块、训练和在线推理链路。不要只生成文档、空壳、伪代码、随机特征或不参与主路径的装饰模块。先检查现有目录、Git 状态、环境、GPU、数据和权重，再执行源码审计及分阶段实现；每阶段实际运行测试、记录证据，失败先定位并修复。缺少数据、权重、GPU或权限时明确标为 BLOCKED，不伪造成功，不擅自安装覆盖现有环境，不删除已有项目，不向外部上传私有代码、数据、论文、日志或凭据。只使用已授权的本地/远程工作区；不要推送仓库或公开项目。独立开发目录和分支，已有未提交修改不得覆盖。无须为每个普通代码修改反复确认，但涉及破坏性操作、权限、外发或环境重建须获得授权。

最终交付：完整源码、可执行脚本、配置、README、设计说明及张量流、第三方来源与许可证清单、测试、实测日志和实验清单。按阶段实现，不以生成计划替代实际编码。以下路径均为建议新增路径，原仓库真实路径以 clone 后审计为准。无现有工作区时先建立新目录；不得猜测服务器、数据根目录或 GPU 空闲状态。

## 0.1 最高优先级：高光谱跟踪共性工程继承（覆盖本文其他建议）

用户明确要求：仅模型总体结构、内部方法、模块间交互及模型内数据流属于创新设计范围。其他工程机制以 CSSTrack 为主基线，DaSSP-Net、SSTtrack 为补充参考，尽可能源码级一致。严禁借新模型开发之名另建一套 Dataset/Sampler/Processing/Actor/Trainer/Tracker/配置/评估体系。本文后续若出现不同的目录、CLI、超参数或训练数据流建议，本节优先；不能把历史设计中的建议配置当成必须覆盖原基线的值。

### A. 基线选择、源码审计与改动分级

- 以授权工作区已有的可运行 CSSTrack 分支优先；没有时选择官方 CSSTrack-HOT2020 子工程为主基线，保留 HOT2020、IMEC25 原工程的独立参考。DaSSP-Net（基于 ViPT）和 SSTtrack 用于核查多域解码、配置、训练与评测规范，不混合多个 lib 包，不重建已有组件。先锁定各 repo commit SHA、许可证和原始环境。现有用户改动不可覆盖。
- L0 原样继承：公共训练器、基类、TensorDict、采样裁剪数学、损失基础函数、checkpoint 保存恢复、日志、评估、通用工具。L1 最小适配：数据域注册、原生波段处理、可选帧号元数据、Actor 模型调用、模型注册、优化器参数组、Tracker 状态和新模型配置。L2 新方法：TCSA、BSSI、SCTM、SAM2 wrapper、模型内模板搜索交互。预测头尽可能直接使用原 Center Head 类，仅适配输入通道/stride 与输出契约。
- 在 `docs/engineering_alignment.md` 建立逐文件映射：原仓库@SHA、原路径、目标路径、L0/L1/L2、继承/修改/新增、原因、差异证据、测试；在 `docs/source_audit.md` 记录真实调用链。对每个 L0 变更单独解释，能不改则不改。不要为形式统一而大范围重命名、迁移目录、格式化全部文件。基线原注册项、原配置与原运行命令保持可用。
- 公开源码入口（已查阅 README 与下列 CSSTrack 文件，实际工作区版本仍须审计）：https://github.com/hscv/CSSTrack 、https://github.com/hscv/DaSSP-Net 、https://github.com/YZCU/SSTtrack 。CSSTrack 公开 main 下 `CSSTrack-HOT2020/experiments/csstrack/CSSTrack-ep30-s256.yaml`、`lib/train/data/sampler.py`、`lib/train/actors/csstrack.py`、`lib/test/tracker/csstrack.py` 是本节关键事实来源。相对路径以选定子工程根目录为准。注意公开源码不是本地修改版；实际差异需记录，不盲目覆盖。

### B. 基线参数与训练控制变量

CSSTrack-HOT2020 公开配置（仅用于对标，实际以选定 commit/本地基线为准）：template 128、factor 2.0、center/scale jitter 0/0；search 256、factor 4.0、center jitter 3.5、scale jitter 0.5、NUMBER 4；MAX_SAMPLE_INTERVAL 400、SAMPLE_PER_EPOCH 60000、batch 16、epoch 30、AdamW、LR 1e-4、backbone multiplier 0.1、weight decay 1e-4、step LR drop epoch 24、decay 0.1、grad clip 0.1、num workers 5、print interval 50、validation interval 10、AMP false、GIoU 2、L1 5；test factor/size 与上述一致。公开配置 MEAN/STD 为三通道，不可直接广播到原生 HSI。

- 正式对比配置优先保留所有与新方法无关的参数，包括模板数量、search 数量、采样间隔、训练样本数、扰动、增强、裁剪、优化器、损失权重、epoch、验证和保存频率、预测头与评估协议。原配置中未列出的参数，以代码默认值为准。
- GPU 调试可用 batch 2/4、较少样本、AMP 等单独 debug 配置；不得覆盖正式对照配置。正式训练若因显存调整 batch/AMP/梯度累积，记录每卡 batch、world size、有效 batch、优化器步数、实际学习率与预算，尽可能对基线采用同条件。不得默认将 search 数从 4 改成 3，或将原采样方式换成连续 clip。
- 预训练权重来源不同是模型因素，记录原 CSSTrack 初始化与 SAM2.1 初始化；不能拿 HiViT checkpoint 硬加载到 Hiera，也不得用不同训练数据/测试集调参冒充公平对比。

### C. 原生数据读取、采样与 Processing

沿用 Dataset -> TrackingSampler -> Processing -> LTRLoader/DataLoader -> Actor 的原调用链（类名及实际路径须审计）。保留数据目录、标注 xywh、visible/valid 语义、序列划分、split、dataset 名称、样本比例、数据帧读取、重试策略、joint transform、训练/验证各自的变换、原有 collate/stack_dim。逐域审计实际解码、mosaic 展开、波段顺序、量程和分辨率；不得把原三通道/九通道派生表示误称原生 cube。若原 Dataset 只返回派生图像，在读取阶段增加真实 native cube 输出而非另建数据链路；在同一几何变换下同步所有波段、GT、mask、crop metadata。逐通道不支持的 cv2/PIL 操作用等价 N 通道实现验证，保留插值、边界填充与坐标定义；不得对每波段独立随机裁剪/翻转。RGB 专用颜色扰动及三通道归一化需逐项审计，只在适用分支保留；原生谱值归一化使用训练统计/合法量程，SAM2 输入归一化只在三通道投影后执行一次。空间 padding mask 与 band_mask 分离。

训练保留围绕每个当前帧 GT 进行 center/scale jitter 后的采样框、原 `sample_target` / `jittered_center_crop`（真实名称以源码为准）及 GT 映射到 crop 的逻辑。中心/尺度随机分布、sqrt(w*h) 计算方式、round/ceil、边界填充、resize、坐标归一化严格对齐原实现；不要重新推导近似裁剪。训练中的 GT 扰动裁剪是标准跟踪训练数据生成，不等于测试使用 GT。默认不得改成上一预测中心裁剪训练，也不要默认引入额外遮挡增强/历史扰动；这些均作为独立模型扩展实验，记录控制变量。

### D. 多 Search 并行联合训练（强制）

公开 CSSTrack 的 sampler 在 causal 模式中先抽取 template 再抽取其后的 search，但 `_sample_visible_ids` 使用 `random.choices`，因此 search 可以乱序、重复或非连续。Actor 将所有 template/search 按 list 一次传给模型。保持这些原有行为，不把 sampler 的 causal 采样模式误认为必须逐帧执行时序模块。公开 sampler 的单数据集固定选择逻辑及多域比例是否生效须在实际版本核查。

1. 默认保留原 sampler、1 Template、`DATA.SEARCH.NUMBER=4`、原采样分布、随机数调用、GT jitter、增强和裁剪。不要求连续帧、真实帧号排序、同帧分组或逐帧递归训练。真实帧号仅在已有接口可获得、诊断重复帧或可选时间偏置/因果消融需要时传递，不是默认 forward 的必需输入。
2. 保持原 DataLoader/Actor list 或 `[N_s,B,C,H,W]` 外部契约，模型内部转换 `[B,N_s,C,H,W]`；一次 template 编码，多个 search 可折叠 B*N_s 并行完成 TCSA、BSSI、模板搜索匹配，随后恢复 B、N_s 维度。每个样本内联合进行 SCTM 跨帧特征学习，不跨 batch 样本混合上下文。
3. SCTM 默认 `joint_bidirectional`：每个 search 的 dense query 读取模板 anchor 和其他 search 的目标上下文 token（详见 §6）。同 slot 排除自身；真实帧号可得时屏蔽同帧重复 crop 的互读，无法获得时保留原采样且不强制重采样。重复 slot 均保留定位监督。不使用 slot 编号冒充真实时间，不强制按帧号排序。默认可以使用采样集合内相对未来的 search，因此训练不是严格因果；在线测试绝对不得访问未来帧。
4. 为避免 GT 信息捷径，默认从所有 search 的前时序 J/S 网格与共享原 Center Head 的初步预测框并行构造上下文 ROI tokens。初步框采用不依赖 search GT 的解码，框坐标 detach；ROI 特征保持可微。不新增第二套预测头，不使用 GT-guided head 输出作为默认 context，不建立训练阶段 FIFO；最终定位仍用同一共享 Center Head。详见 §6.1/§7。
5. 所有 search 保持原 slot 顺序输出，按原 Actor flatten 规则与 search_anno 对应；保留原定位监督、损失 reduction 和日志语义。一次联合 forward、一次联合 loss/backward/optimizer step（原有梯度累积若启用则按原机制）。禁止逐 search 独立更新或只监督最后一帧。
6. 随机上下文丢弃仅作用在模型内部 context mask，不改变 sampler、GT jitter 或监督；建议起始概率 0.1（可设 0 单独消融），anchor 始终保留。可选 `parallel_causal` 使用真实 frame id 的 `<` mask 并行限制上下文，不要求排序；无真实 id 时应明确报配置错误，不伪造时间戳。历史框扰动、连续 clip、闭环 crop 和 GT teacher forcing 仅独立扩展实验，默认不启用。训练与测试上下文分布差异必须实际评估，不能宣称双向训练必然更优。

### E. Actor、Center Head、Trainer 与预训练

公开 CSSTrack Actor 接收 TensorDict，构造 template/search list，返回 loss/status；其定位部分采用热图、GIoU、L1 和 focal，并额外含专属于原模型的 `cg_res` 一致性损失。新 Actor 从原 Actor 最小适配：保留 BaseActor 接口、标准定位项、原 heatmap 函数、bbox 转换及 status keys（Loss/total、Loss/giou、Loss/l1、Loss/location、IoU 等）；删除仅依赖原模型 cg_res 的项，而不是造假 cg_res 或零值损失来假装复用。不能将原模型特有 loss 强加于新方法。明确对比原 CSSTrack 全模型 loss 与新模型共享定位 loss 的差异。严禁静默捕获真实 GIoU 错误并以零 loss 掩盖，合法无效标注按协议处理。原 head 的实际 score_map 是否已 sigmoid、size/offset 激活、`cal_bbox` 行为先核查，不重复 sigmoid/softmax 或新增预测头。默认不加入新辅助 loss。

保留 `train_script.py`、`run_training.py`、Trainer/BaseTrainer、原优化器构建、scheduler、DDP、AMP、grad clip、validation、日志/TensorBoard、保存与 resume 格式；新增 model/actor 注册、模型参数组以及有证据的环境兼容修改。用 Trainer 原 checkpoint 路径与命名、net 键、epoch、optimizer/scheduler 等实际可恢复字段；若原格式缺少 scaler 等，向后兼容增量保存，不另建保存体系。训练完整 tracker checkpoint 严格加载；SAM2 初始化单独按官方 checkpoint 结构映射，报告键覆盖、shape 和 missing/unexpected。保留原工程预训练目录命名、配置读取和日志入口，避免重复路径。冻结主干仍需验证 adapter 梯度。

### F. 在线测试、解码、坐标映射、历史更新（强制）

公开 CSSTrack Tracker 使用 `BaseTracker`，首帧 `sample_target(image, init_bbox, template_factor, output_sz=template_size)`，后续 `sample_target(image, self.state, search_factor, output_sz=search_size)`；使用 `hann2d` 加窗、原 `box_head.cal_bbox` 解码、原 query 聚合及 `map_box_back`、`clip_box`（公开代码 margin=10）。新 tracker 保留这一整条链路及原测试参数类、网络加载、结果键 `target_bbox`、save_all_boxes/debug 功能；不另造测试 actor 概念，沿用实际 Tracker/BaseTracker 与 evaluation runner。

- `prev_state = self.state` 先快照；当前 search crop 基于它生成。保留该帧 resize_factor、crop 几何和原坐标映射所需状态；不得先更新 self.state 再回映，避免引用当前框作为旧中心。使用原 Hann 窗、score response、Center Head decode、query 聚合、尺度还原、回映及边界 clipping。不要默认使用裸 score 最大值、mask 转框、直接回归坐标替代原解码。
- SCTM 只读取历史，完成 head 与标准在线解码后，用最终实际跟踪框更新 history（明确使用裁剪后的框映回当前 crop，或固定记录未 clipping 的版本及原因）；ROI 必须与实际 crop 几何一致、使用正确的前时序 J/S 网格，不直接用原图像素作为 feature grid。原 `map_box_back` 若与实际 crop round/ceil 有差异，保留基线输出并单独校验 ROI 的精确 crop metadata；任何修正另列实验。然后更新 `self.state`。不能用 head 训练阶段的 GT-guided bbox 直接写测试历史，不能用未来或当前 GT。
- 初始模板缓存只由首帧生成，序列开始 reset，默认不更新模板；历史容量与首帧 anchor 按模型定义。测试时每帧只由上一预测框定位搜索区域；禁止额外重检测、阈值回退及隐式 GT 纠偏。评估中的 GT 仅供独立指标计算或可选 debug 可视化，绝不输入预测路径。

### G. 目录、入口、结果及指标

尽量保持 `lib/train/{dataset,data,actors,trainers,admin}`、`lib/test/{evaluation,tracker,parameter,analysis,utils}`、`lib/config`、`lib/models`、`lib/utils`、`experiments`、`tracking` 和已有工具目录的实际命名；上述是候选目录，以源代码真实结构为准。优先复用原有工具及其 CLI，缺少的审计/梯度/诊断工具才新增，放入既有工具目录或新增小型 `tools`；不迁移原工具、不另建第二个正式 evaluator。官方 CSSTrack README 测试入口是 `tracking/test_epoch.py --checkpoint_path ...`，新增模型参数/注册时保留原调用兼容；标准训练入口仍是 `tracking/train.py --script sst_samtrack --config ... --save_dir ... --mode ... --nproc_per_node ...`（最终以真实已实现 CLI 为准）。DaSSP-Net 的多域脚本与 SSTtrack 的 benchmark 工具用于对照和补充，非默认替代主工程。

统一输出原图 xywh 每帧结果、序列命名、文件分隔符、FPS/timing、首帧处理、无效/不可见标注策略、数据域与序列列表；沿用基准 OPE 指标脚本的 success/precision 计算、阈值网格、比较符号、序列平均及 AUC 计算，DP@20 使用原图中心误差。SSTtrack README 指向 HOTC/OTB 风格 toolkit 与 perfPlot.m；以对应 benchmark 版本的官方协议为准。不要用单一 IoU 均值或逐帧总平均冒充官方 AUC，不擅自改变首帧或空框规则。若新增 Python evaluator 用于诊断，必须对同一 GT 与预测结果逐序列对齐原 evaluator（同阈值、聚合和误差容限）；不一致时以基准为准并说明原因。指标不预填。

### H. 额外硬验收（先于正式训练）

- 固定 seed/样本及输入，比较原基线与新工程兼容路径的数据帧 id、GT jitter、crop、padding/mask、变换、annotation、batch layout；原生波段差异单独验证，同一波段几何应一致。对比不要求不同 backbone 输出相同。
- 多 search：真实样本 4 search 一次联合 forward；乱序/重复帧、N_s=1/2/4、缺省帧号、不同样本与上下文 mask 用例；默认无时间/slot 编码时在 eval 且关闭随机丢弃条件下验证 slot permutation equivariance（输入与输出同样置换，允许数值误差）；同 slot 排除、已知同帧重复屏蔽、全部定位监督、无跨样本串扰、一次联合更新。默认双向训练允许集合内未来信息；仅可选 parallel_causal 模式检查未来上下文不影响当前输出。在线未来隔离另测。
- Head/坐标：相同人工构造的 response、size/offset、上一框、resize_factor、边界条件下，原 Head/Tracker 解码与新路径逐项数值一致；检查 Hann 是否实际启用、回映前状态未覆盖、最终跟踪框与下一帧 crop 的一致性、ROI 对齐。原基线实际存在的 bug 不静默复制，必要修复单独列出并记录对照。
- Trainer/日志/权重：原训练入口真实运行、原 status 与日志路径、正常保存、resume 后 epoch/optimizer/scheduler 行为；严格加载测试 checkpoint。原基线仍可运行；缺权重或环境不兼容则 BLOCKED，不宣称通过。
- 评估：同预测文件通过原 evaluator 与（如存在）新增工具，逐序列及总指标对齐。至少运行一个真实视频全序列，测试不读当前 GT；实际记录原图坐标、AUC、DP@20、FPS。先通过回归测试再进行 100-step、200-sample pilot，正式训练不得跳过。
- 最终提交 `docs/engineering_alignment.md`、实际 Git diff/name-status、继承/修改/新增列表、关键配置 diff、数据/训练/测试/指标对齐实测报告。任何不一致说明为什么必要、是否影响公平比较、如何验证。不得用人工估算的代码继承比例或伪造测试结果。

## 1. 源码基线与工程约束

| 源码 | 官方入口 | 使用方式 |
|---|---|---|
| CSSTrack | https://github.com/hscv/CSSTrack | 主工程基线：复用数据、裁剪、采样、训练 actor、Center Head、评测 |
| DaSSP-Net | https://github.com/hscv/DaSSP-Net | 审计多域适配与提示路径，选择性复用并重新组织 |
| SAM2.1 | https://github.com/facebookresearch/sam2 | 官方 Hiera、FPN、预训练权重；可选兼容时序权重迁移 |
| SAMURAI | https://github.com/yangchris11/samurai | 参考历史关联；不移植 Kalman 或阈值筛选至默认模型 |
| SAM2Long | https://github.com/Mark12Ding/SAM2Long | 参考遮挡及错误传播分析；不移植多假设树至默认模型 |
| SSTtrack | https://github.com/YZCU/SSTtrack | 对照与空谱时建模参考 |
| DRSST-Net | https://github.com/hscv/DRSST-Net | 波段冗余抑制参考 |

首阶段只需 CSSTrack、DaSSP-Net、SAM2.1 三个核心仓库；其余按需获取。审计实际 commit SHA、文件路径、类、函数、调用链、依赖、许可证、checkpoint 键值与模型结构，写入 docs/source_audit.md 和 docs/third_party.md。未明确许可的代码不可默认复制再分发；需要时采用独立实现并注明来源。原项目能跑时先记录基线结果；原环境不兼容则隔离环境，不篡改基线。可用只读参考目录 references/（位于主项目之外），SAM2 只允许一个明确版本的可导入包。确认 `sam2.__file__` 和 `lib.__file__`。

官方参考：CSSTrack README 提供 `python tracking/train.py --script csstrack --config CSSTrack-ep30-s256 --save_dir ./output --mode single --nproc_per_node 1`；此命令只属于原项目。SAM2.1 Small 官方配置 `sam2/configs/sam2.1/sam2.1_hiera_s.yaml`，Memory Attention 参见 `sam2/modeling/memory_attention.py`、`sam2/modeling/memory_encoder.py`、`sam2/modeling/sam2_base.py`。审计 `backbones/hieradet.py` 和 `backbones/image_encoder.py` 的实际 stage/neck 接口。SAM2 安装依赖以固定 commit README/pyproject 为准（常见 Python >=3.10、PyTorch >=2.5.1、torchvision >=0.20.1）；若现有环境为 Python 3.9，不应强行混装。新环境须经用户许可，且记录 CUDA/PyTorch ABI 与可选 CUDA 扩展状态。

硬性约束：单目标跟踪，只有初始框和训练帧框监督；无 Mask GT、无强制伪 mask、无人工可靠性阈值、无长短时状态机、无周期重检测；不额外引入 Mamba/MoE/Diffusion/Kalman。保留全部原生有效波段，不用简单伪 RGB 取代光谱分支。在线仅可访问当前与过去帧。固定初始模板与有限 FIFO 历史是容量策略，不是可靠性判断。所有实验使用真实结果，空缺标 N/A 或未运行。

## 2. 工程布局与接口注册

```text
SST-SAMTrack/
  lib/models/sst_samtrack/
    __init__.py              # build_sst_samtrack
    model.py                 # encode_template, forward_step, forward_clip
    spectral_adapter.py      # TCSA, band metadata, target/context descriptors
    sam2_backbone.py         # SAM2.1 stage wrapper and checkpoint loading
    spectral_spatial.py      # BSSI stage interaction + spectral pyramid
    template_search.py      # target-conditioned template/search matching
    box_token_encoder.py     # differentiable feature pooling + metadata
    temporal_attention.py   # SCTM, optional compatible SAM2 init
    history.py              # immutable anchor and bounded FIFO
    tracking_head.py         # audited CSSTrack head or adapter
    types.py                 # typed tensor/state contracts
  lib/config/sst_samtrack/config.py
  lib/train/actors/sst_samtrack.py
  lib/test/tracker/sst_samtrack.py
  lib/test/parameter/sst_samtrack.py
  experiments/sst_samtrack/{baseline,tiny,small,ablation_*.yaml}
  tracking/{train.py,test.py,...}  # retain existing launcher where possible
  tools/{audit_sources.py,check_env.py,check_data.py,inspect_ckpt.py,smoke.py,overfit.py,pilot.py,profile.py} # only missing diagnostics; retain upstream tools/entrypoints
  tests/{test_spectral.py,test_backbone.py,test_bssi.py,test_history.py,test_temporal.py,test_coords.py,test_training.py,test_online.py,test_ablation.py}
  docs/{source_audit.md,engineering_alignment.md,architecture.md,tensor_contracts.md,third_party.md,experiment_plan.md,validation_report.md}
  pretrained_models/  # ignored
  output/             # ignored
  README.md
```

实际继承目录不同时按源码调整；保持原始 `csstrack` 注册项可用，新增 `sst_samtrack`，不得覆盖其他模型。新增配置从现有 yacs/easydict 实现继承，不引入第二套不必要的配置系统。所有运行路径可通过配置或环境变量覆盖，禁止硬编码私有路径。

## 3. 总体数据流（训练与在线测试分开）

### 3.A 训练：一个 Template + 多 Search 并行联合学习

```mermaid
flowchart TD
 D[Original Dataset / Sampler / GT jitter / Processing / Loader] --> Z[Template + template bbox]
 D --> X[Unordered N searches in original slots]
 Z --> T[TCSA + Hiera + BSSI: encode once]
 X --> S[TCSA + Hiera + BSSI: parallel B*N]
 T --> A[Template anchor tokens]
 T --> J[Template-search matching]
 S --> J
 J --> Q[All pre-temporal J/S query grids]
 Q --> P[Shared Center Head: preliminary GT-free boxes]
 P --> R[Shared Box Token Encoder]
 Q --> R
 R --> K[Other search context tokens]
 A --> M[SCTM: joint cross-frame attention]
 K --> M
 Q --> M
 M --> H[Shared original Center Head: final outputs]
 H --> L[Original Actor: all-search localization loss]
 L --> O[Original Trainer: joint backward and optimizer]
```

训练保留采样顺序与全部监督；不执行在线 FIFO，不使用真实帧号排序。前时序特征和初步预测均并行生成，不形成循环依赖。初步预测与最终预测共享原 head 参数；初步框仅用于 context 构造，默认无额外 loss。可选因果 mask 不改变并行执行方式。

### 3.B 测试：当前帧查询已处理历史

```mermaid
flowchart TD
 Z[First HSI template + init bbox] --> A[Template state + anchor]
 X[Current HSI cropped around previous predicted box] --> P[TCSA: projected input + native spectral pyramid]
 P --> B[SAM2.1 Hiera / stage-wise BSSI / FPN]
 A --> J[Template-search matching]
 B --> J
 J --> Q[Current pre-temporal J/S query]
 A --> M[Anchor + bounded historical FIFO]
 M --> T[Shared SCTM]
 Q --> T
 T --> H[Original Center Head]
 H --> W[Original Hann / decode / map back / clip]
 W --> E[Final bbox in original image]
 E --> R[Box Token Encoder with correct crop mapping]
 J --> R
 R --> N[Append after prediction for next frame]
 N -. next frame .-> M
 E -. next crop .-> X
```

TCSA、BSSI、模板搜索匹配、Box Token Encoder、SCTM 和 Center Head 的参数训练/测试共享；区别仅在上下文来源、构造时机与 mask。在线模板缓存仅由初始帧生成，当前预测完成后才写历史，序列间 reset。双向训练不等于双向视频测试。

### 3.1 统一张量契约（示例 B=2, Cmax=25, D=256, K=4, 每历史帧 P=4）

| 张量 | shape | 语义 |
|---|---|---|
| template | [B,Cmax,128,128] | native HSI；padding 非有效波段 |
| searches | [B,T,Cmax,256,256] | 原采样 slot 顺序（可乱序、重复、非连续），不强制排序 |
| band_mask | [B,Cmax] bool | 真值表示有效波段；每样本至少一波段 |
| wavelengths | [B,Cmax] optional | 真实波长；未知时 metadata mask，不编造 |
| template_box | [B,4] | 模板 crop 内 normalized xyxy |
| target descriptor q_z | [B,Cmax,Ds] | 逐波段目标/背景统计编码 |
| projected image | [B,3,H,W] | SAM2 归一化输入前的三通道投影 |
| spectral pyramid R_l | [B,Ds_l,H_l,W_l] | 保留原生波段判别信息的空间网格 |
| Hiera F_l | [B,D_l,H_l,W_l] | wrapper 对外 NCHW；内部布局遵循官方源码 |
| template fused grid | [B,D,8,8] | 默认 stride16，实际输出动态检查 |
| search fused grid | [B,D,16,16] | 默认 stride16，实际输出动态检查 |
| train J/S | [B,T,D,Hf,Wf] / [B,T,Ds,Hf,Wf] | 全部 search 的前时序网格 |
| Q | train [B,T,N,D]; test [B,N,D], N=Hf*Wf | 搜索网格序列 |
| spectral Qs | train [B,T,N,Ds]; test [B,N,Ds] | 与 Q 严格空间对齐 |
| train context | [B,T+1,P,D] / [B,T+1,P,Ds] | anchor + 全部 search 的候选 tokens；每 query mask 排除自身 |
| train context mask | [B,T,T+1,P] bool | 合法槽位、排除自身、可选同帧屏蔽/丢弃/因果限制 |
| memory M | [B,L,P,D], L<=K+1 | anchor + recent FIFO；P=4（2x2 ROI） |
| spectral memory Ms | [B,L,P,Ds] | 对齐的光谱历史 token |
| history_valid | [B,L,P] bool | padding/空槽，不表示人工可靠性 |
| frame_ids | test [B,L] int64; train optional [B,T] | 在线真实时间；训练默认可省略 |
| history_boxes | [B,L,4] | 原图 normalized xyxy，几何元数据 |
| temporal output | train [B,T,D,Hf,Wf]; test [B,D,Hf,Wf] | 残差跨帧增强 |
| score_map | per search [B,1,Hf,Wf] | 按原 head 定义，核查是否已经 sigmoid |
| size_map/offset_map | [B,2,Hf,Wf] each | 尺度与网格内偏移，依原 head 定义 |
| pred_boxes | per search [B,4] 或 [B,Q,4] | 原 head 契约；normalized crop cxcywh；与训练 loss 对齐 |

B 可变，Cmax 可配置且须覆盖数据；所有空谱层必须验证 H/W 对齐。不同域同 C 不等同于同波长，按元数据域 ID 显式区分。真实 HSI 若为 mosaic，必须沿用/核查实际 demosaic 与 band 顺序，不能把普通三通道图片或 mosaic 灰度当作 C 波段 cube。统一所有归一化、crop affine、坐标转换与数据 split 协议。

## 4. TCSA — Target-Conditioned Spectral Adaptation

### 4.1 目标条件化波段编码

输入 template Z、初始框 bz、search X、有效波段 mask 和可选真实波长。对每个波段共享 2D patch/stem（reshape B*C,1,H,W），形成 E[B,C,ds,h,w]，加入有效 wavelength/domain embedding；无波长时使用可学习 band index + domain embedding，并在实验中标明不可保证跨传感器物理对齐。可选择更轻量共享卷积 + masked band attention，避免在原分辨率构建巨大 C×HW×C 注意力矩阵。

在模板框内与框外局部环形区域进行软区域池化，得到 q_obj、q_bg；构建 q_z = MLP([q_obj,q_bg,q_obj-q_bg])，shape [B,C,Ds]。框内只是弱目标区域，不声称纯材质；空背景池化使用合法 mask 和 eps。搜索提取逐 band 描述，与 q_z 计算可学习匹配 logits，softmax 沿有效 C；无效波段先屏蔽再归一化，输入无效位置置零，防止 padding 信息泄漏。模板与搜索共享参数；模板权重不使用未来帧。

### 4.2 双路径输出

Spatial path：由目标条件产生 A[B,3,C]，沿 C 做 masked softmax，I[b,k,h,w]=sum_c A[b,k,c]*X[b,c,h,w]。三组投影独立学习，记录波段权重可视化；可采用已知合法伪 RGB 初始化或等权初始化加小扰动，后者需检查通道塌缩。投影采用训练集统计归一化或明确传感器量程标定，之后按 SAM2 官方输入归一化；不得重复归一化。保持可微。

Spectral path：用独立逐 band 特征加权聚合成 R[B,Ds,h,w]，结合目标描述进行条件化，构建 stride4/8/16/32 金字塔；不把原生光谱信息从三通道投影中重新计算。无效波段不得影响结果。初期 Ds=128，stage-specific 维度按配置。该路径不是物理光谱重建，不宣称无损保留。

接口：`encode_template(z, box, band_meta)->TemplateSpectralState`；`forward_search(x, state, band_meta)->SpectralOutput(projected, pyramid, descriptor, band_weights)`。

消融：固定有效波段投影；无模板条件但相同参数量；去掉原生残差路径；完整 TCSA。模板交换应引起搜索投影/特征变化；对无效波段随机填充值输出保持不变。

## 5. BSSI — Bidirectional Spectral–Spatial Interaction

SAM2.1 Hiera-Tiny/Small 作为共享空间编码器。加载官方 checkpoint 后冻结 image encoder 参数；保持前置 TCSA 与交互 adapter 的计算图，禁止在训练时把整个 frozen backbone 包入 no_grad。冻结的模块保持 eval，防止 stochastic depth/dropout 干扰；adapter 单独 train。

官方 Small 配置参考 stage channels [96,192,384,768]（FPN 配置反向排列），默认 FPN d_model=256，实际取值以审计为准。默认在 stage3/4 输出边界进行双向交互。封装原始 blocks、stage ends、pos embed、patch embedding、downsampling，必须先做 wrapper 与原官方 encoder 在关闭交互时同输入数值对齐测试；若阶段3已融合，融合结果必须继续输入 stage4，不能把模型跑完后声称中间层被修改。Hiera 内部 NHWC/NCHW 变换需严格核验；对可变 128/256 分辨率验证位置编码、窗口和 FPN 是否支持，禁止未经验证强行固定 1024 或静默 resize。先实测可用尺寸并记录真实 stride。

### 5.1 单阶段内部流

对 F_l[B,D_l,h,w] 与 R_l[B,Ds_l,h,w] 做空间对齐；将二者投影至 d_a=128，再 flatten 成 [B,N_l,d_a]。默认仅 stride16/32 执行全局交叉注意力，必要时对 KV 做池化，低层交互仅可选局部窗口。

1. `F1 = F + alpha * OutV(CrossAttn(Q=LN(F),K=LN(R),V=LN(R)))`
2. `R1 = R + beta * OutS(CrossAttn(Q=LN(R),K=LN(F1),V=LN(F1)))`
3. F1 送入下一 Hiera stage；R1 经 learned downsample 结合原生下一层特征 R_next（concat + 1x1 projection）。
4. 最终将交互后的 Hiera 多层输出送入官方或兼容 FPN，选 stride16 层。将最终 R 对齐并投影，融合 `U=Conv1x1(cat(F_fpn,R_aligned))`。

alpha/beta 可学习、初始小非零（如 1e-2），避免严格零初始化阻断整支路首步梯度。空间和光谱输出尺寸保持原 stage 契约。方向开关分别配置，禁止只声明 adapter 不调用。

### 5.2 模板搜索交互

模板与搜索独立共享 Hiera/TCSA/BSSI，模板缓存 `Uz`，目标框在模板网格内构造软空间权重/ROI tokens，搜索 `Ux` 查询模板 `Uz`。默认使用轻量多头 cross-attention，Q=search，K/V=template，残差 + FFN；模板目标区域作为可学习关联偏置而非人工置信度门。输出 J[B,D,Hf,Wf]，另返回对齐的 native spectral map S[B,Ds,Hf,Wf]。复用 CSSTrack 真实模块前先确认其与原 HiViT token layout 的耦合；无法直接兼容则独立实现并如实注明。无历史时 J 可以直接送统一 Center Head。

消融：关闭 BSSI（保留统一融合适配层）；仅 S→V；仅 V→S；双向；stage3 vs stage3+4；预训练 vs 随机权重，比较时控制冻结策略和容量，另设相同架构全训练对照。

## 6. SCTM — Spectral-Conditioned Temporal Modeling

### 6.1 共享 Box Token Encoder：训练上下文与在线历史

从**时序增强前的融合网格 J** 与对齐的原生光谱网格 S 提取紧凑目标 tokens，避免递归缓存已聚合历史的表征。初始模板 U_z 和首框构成 anchor。默认 ROIAlign 输出 2×2（P=4），分别得到 M[B,P,D]、Ms[B,P,Ds]。crop normalized xyxy 乘对应 Wf,Hf 转 feature grid；ROIAlign spatial_scale=1、aligned=True；验证边界、裁剪几何与宽高。ROI 特征可微，预测框坐标 detach。不得直接以原图像素索引 feature grid。

- **训练**：将全部 search 的 J/S 批量送入共享原 Center Head，使用其不依赖 GT 的预测与标准解码（不使用 GT center map，尽量复用线上 Hann/解码规则；实际差异须记录）获取初步框。合法化 crop 坐标后并行抽取每个 search 的 ROI tokens，形成 [B,T,P,D] / [B,T,P,Ds]。上下文是 anchor + 其他 search 的 tokens；对自身 slot mask。所有 token 来自时序增强前特征，因此没有循环依赖。初步框可能不准，作为训练上下文扰动来源；不得把低置信框硬筛掉。无辅助 head、无默认额外监督。初步 head 调用产生的计算及其 BN 统计影响须审计，比较基线并记录；若原 head 有 BN，可为无梯度初步解码使用暂时 eval 的同一 head 并恢复训练状态，避免重复更新 running stats。最终 head 才负责原定位 loss。若改用共享模板条件 token pooling 以减少 head 开销，须作为明确的备选对照而非静默改架构。
- **在线测试**：以当前帧 J/S 和原 Tracker 最终预测框（Hann、解码、回映、clip 后，按正确 crop 坐标还原）调用相同 encoder。`HistoryState(anchor, recent_fifo, valid, frame_ids, boxes)` 初始 anchor 不覆盖，recent FIFO 默认 K=4（可选 8），真实帧预测后写入，不用置信度阈值。历史 detach、序列间 reset，内存有界。训练不维护这一 FIFO，不采用 BPTT 或逐帧写入作为默认机制。

训练初步预测框与测试最终框的来源存在差异，须通过真实序列验证；不得声称完全消除了训练测试分布差异。默认不将 search GT 用于上下文 ROI 提取（GT 扰动裁剪、模板框及定位监督仍合法）。

### 6.2 光谱条件化跨帧注意力（训练/测试共享）

每个 query J flatten 为 Q0[B,N,D]，S flatten 为 spectral query。上下文 M/Ms 为 [B,L*P,D] / [B,L*P,Ds]。训练可批量处理 T 个 query（内部 reshape B*T 或等价向量化，保证样本隔离）；context pool 共享，query-specific mask 排除自身。空间 Q/K/V 默认 8 heads、D=256；光谱投影后 L2 normalize，`Cspec=Sq @ Sk.transpose(-1,-2)`。统一计算：

`logits = QK^T/sqrt(d_head) + gamma_h * Cspec + OptionalTimeBias + OptionalGeometryBias`

`A = masked_softmax(logits, valid_context_mask)`；`Y = J + alpha_t * Out(A @ V)`；可接 FFN。

- `joint_bidirectional` 默认：任意其他有效 search 可作为上下文，不以真实帧号限制先后，不设置 slot 顺序 embedding。已知重复真实帧时屏蔽同帧 search 互读；未知帧号时仅排除自身，不改变 sampler。可选随机丢弃非 anchor 上下文（建议 p=0.1，独立消融 p=0）。T=1 时正常退化为 anchor-only。
- `parallel_causal` 可选：提供真实 frame id 时对 search context 添加 `frame_id_context < frame_id_query`；并行实现，无需排序或逐帧执行。anchor 若涉及模板在未来的异常样本也需按合法时间处理。缺失 ids 则明确拒绝此模式。
- 在线：只使用已处理的历史 token 与 anchor，读入前检查历史 frame id<t。预测完成后再追加当前 token。禁止使用当前/未来 GT 或未来图像。

默认关闭相对时间及几何偏置；可选相对时间编码使用真实时间间隔，不用 slot 顺序伪装时间。几何偏置仅使用预测框、模板框及合法坐标变换；不得使用 search GT。gamma_h 可学习，初始小正值；spectral bias 必须真正进入 softmax 前 logits。全 mask 时安全残差 fallback，避免 NaN；验证 SDPA 的 bool/additive mask、dtype、broadcast。注意力权重仅诊断时导出。

### 6.3 SAM2 时序权重迁移（可选、独立实验）

官方 Small Memory Attention d_model=256、kv_in_dim=64、RoPE 网格结构、4 层；本项目历史为紧凑 ROI tokens，默认多头自定义结构，不能直接原封不动复用。实现 `init_from_sam2_memory(checkpoint, mapping)`，逐键核对语义、形状及 head/layout；仅迁移经确认兼容的 Q/out projection、FFN/Norm 等（实际集合由审计确定，不强制迁移），不对不兼容 K/V 静默 reshape。可选独立 `sam2_compatible` 模式用 64-d memory projection 并显式处理无二维网格的 token positional encoding、mask 和可学习 spectral bias；如结构确实无法保持兼容，则标为 BLOCKED 或改用部分迁移，禁止声称完整原生 Memory Encoder 已复用。报告 matched/skipped/missing、参数占比与数值验证；随机初始化与部分迁移须同架构对照。默认不使用 SAM2 mask decoder/prompt encoder/video predictor。

### 6.4 联合训练与在线适配

保留原 sampler、GT jitter crop、数据增强与 4-search 联合监督。训练无严格帧序、无默认 FIFO 或递归更新；随机上下文丢弃在模型内执行，不修改数据。默认双向训练学习帧间目标关联、材质差异与外观变化；在线只提供过去 token，存在上下文数量与分布差异，必须验证 anchor-only、短历史、正常历史及不同采样间隔。可选并行因果 mask、历史框扰动及连续 clip 单独消融。论文须称训练为 cross-frame spectral-temporal modeling，不能把默认双向训练称为严格因果；在线推理严格因果。

## 7. 模型前向、训练与推理接口

```python
# 接口规范 / 伪代码，不是已运行源码
class SSTSAMTrack(nn.Module):
    def encode_template(self, template, template_box, band_meta):
        # TCSA -> Hiera/BSSI -> template grid + anchor tokens
        return template_state

    def encode_searches(self, searches, template_state, band_meta):
        # [B,T,C,H,W] -> parallel TCSA/Hiera/BSSI/matching -> J,S
        return J, S

    def forward_clip(self, template, searches, template_box,
                     band_meta, frame_ids=None, crop_metas=None):
        state = self.encode_template(template, template_box, band_meta)
        J, S = self.encode_searches(searches, state, band_meta)
        # same original Center Head; GT-free preliminary box decode
        boxes = self.decode_context_boxes(J.detach(), crop_metas).detach()
        tokens = self.box_token_encoder(J, S, boxes)
        pool = build_context_pool(state.anchor, tokens)
        mask = build_joint_mask(pool, frame_ids=frame_ids)  # no sorting
        Y = self.sctm(J, S, pool, mask)  # all queries in parallel
        return self.predict_all(Y)      # shared Center Head, original slot order

    def forward_step(self, search, template_state, history_state,
                     band_meta, crop_meta, frame_id):
        J, S = self.encode_current(search, template_state, band_meta)
        pool, mask = get_past_context(history_state, frame_id)
        Y = self.sctm(J, S, pool, mask)
        return self.predict_current(Y), (J, S)

    def append_history(self, history_state, current_context, box_crop,
                       box_image, frame_id, valid=None):
        # same Box Token Encoder; only after final online decode
        return next_history_state
```

实际接口按原 Actor/Tracker 适配，使用 typed dataclass/NamedTuple 或原 TensorDict 约定；伪代码中的 helper 必须实现。训练默认 `frame_ids=None` 可运行；测试 frame_id 由 Tracker 维护。训练/测试共享 TCSA/BSSI、模板搜索关联、Box Token Encoder、SCTM 与原 Center Head，不要求 `forward_clip` 调用 `forward_step`。禁止独立两套时序参数。原 Actor 的标准定位损失与权重保持（公开配置 L1=5、GIoU=2，focal 以实际源码为准），原 cg_res 专属辅助损失不强行继承；默认 lambda_spec=lambda_temp=0。若原 head 的训练回归需要 GT heatmap，必须与不依赖 GT 的 context 解码和在线解码隔离。训练可使用其他采样 search 的图像特征，但不以 search GT 直接产生默认上下文。所有 search 参与定位 loss，保持原 slot 对应关系与 reduction。

在线 tracker 严格按 §0.1 F：原 initialize/track、上一预测框 crop、Hann、cal_bbox、query 聚合、map_box_back、clip_box；最终预测后抽取历史 tokens 并更新 self.state，返回原图 xywh `target_bbox`。测试不进行权重更新。

## 8. 配置建议与运行命令契约

建议配置（按原工程 YAML schema 合并，键名由 Codex 实际实现）：

```yaml
MODEL:
  NAME: sst_samtrack
  BACKBONE: {TYPE: sam2.1_hiera_tiny, FROZEN: true, CHECKPOINT: pretrained_models/sam2/sam2.1_hiera_tiny.pt}
  SPECTRAL: {ENABLED: true, TARGET_CONDITION: true, NATIVE_RESIDUAL: true, C_MAX: 25, DIM: 128}
  BSSI: {ENABLED: true, STAGES: [3, 4], S_TO_V: true, V_TO_S: true, DIM: 128}
  MATCH: {DIM: 256, HEADS: 8}
  TEMPORAL: {ENABLED: true, SPEC_BIAS: true, INIT: random, TRAIN_MODE: joint_bidirectional, CONTEXT_DROP: 0.1, TIME_BIAS: false, HISTORY: 4, ROI_SIZE: 2, DIM: 256, HEADS: 8, GEOMETRY_BIAS: false}
  HEAD: {TYPE: CENTER}
DATA:
  TEMPLATE: {SIZE: 128, FACTOR: 2.0, CENTER_JITTER: 0, SCALE_JITTER: 0}
  SEARCH: {SIZE: 256, FACTOR: 4.0, NUMBER: 4, CENTER_JITTER: 3.5, SCALE_JITTER: 0.5}
  MAX_SAMPLE_INTERVAL: 400
TRAIN:
  BATCH_SIZE: 16  # reference config; debug may be 2/4 after memory check
  EPOCH: 30
  LR: 0.0001
  BACKBONE_MULTIPLIER: 0.1
  AMP: false  # reference; use separate debug/AMP config if supported
  WEIGHT_DECAY: 0.0001
  SEED: 42
```

此片段只展示合并字段，不是完整 YAML；其余原配置原样保留。Tiny 起步、Small 对照；24GB GPU 调试 batch=2/4，真实显存测试后 8/16 或梯度累积。不得承诺固定 batch 可运行。记录每 GPU batch、梯度累积、world size 与有效 batch。所有训练/测试路径须在 README 给出经过实测的命令；以下是要求实现的 CLI 约定，并非已存在或已运行的脚本：

```bash
python tools/audit_sources.py --out docs/source_audit.md
python tools/check_env.py
python tools/check_data.py --config tiny --split train
python tools/inspect_ckpt.py --config tiny
python -m pytest tests -q
python tools/smoke.py --config tiny --device cuda --bands 15 16 25
python tools/overfit.py --config tiny --dataset hot2020 --steps 100
python tools/pilot.py --config tiny --dataset hot2020 --samples 200
CUDA_VISIBLE_DEVICES=0 python tracking/train.py --script sst_samtrack --config tiny --save_dir ./output --mode single --nproc_per_node 1
 # 正式测试复用 tracking/test_epoch.py 等原入口；具体新增模型参数以实际审计为准。
 # 不强制实现独立 eval_sst.py。
python tools/profile.py --config tiny --checkpoint <actual-checkpoint-path> --device cuda
```

GPU 编号仅示例，以当前 nvidia-smi 与授权为准。若原训练框架支持 resume/DDP，新增模型必须实现并验证 checkpoint resume；不能因导入 SAM2 破坏原模型。配置校验应拒绝未知字段/不合法开关组合。保存 optimizer、scheduler、scaler（适用时）、epoch/global_step、seed、配置、commit SHA、数据 split 摘要及 checkpoint hash。

## 9. 数据与实验协议

HOT2020 主消融，HOT2023 主训练/测试验证，HOT2024、IMEC25 跨域与波段泛化。所有数据版本、实际波段数、split、解码类型、文件格式由源码与真实数据审计确认；可支持 15/16/25，但不要假定每个数据集所有序列都使用同一波段数。严格按官方 split，检测序列重复、跨 split 文件 hash/近重复问题。训练统计只用 train；测试不可调参。若多域联合训练，按域采样策略记录每域样本数；不同波长/传感器仅 padding 不代表完成域对齐。没有数据则生成检查报告，而非模拟实验结果。

每个实验记录 AUC(success plot)、DP@20(原图像素)、必要时 normalized precision、FPS(同步 GPU，含/不含 IO 分别报告)、总参数/可训练参数、峰值显存、数据配置和 seed。不同分辨率的 DP@20 不宜直接解释为同尺度误差；同协议比较。属性级 AUC、遮挡恢复、相似干扰、波段缺失与跨域分析均使用真实样本和可复查结果。与基线同训练数据/搜索尺寸/预算时优先直接对照；不同预训练或协议需注明。

### 9.1 最小消融矩阵

| ID | 配置 | 目标 |
|---|---|---|
| B0 | 原始 CSSTrack | 基线 |
| B1 | 原始 DaSSP-Net | 多域基线 |
| B2 | 原始 SAM2.1 + 固定假彩色 + box prompt/掩膜转框 | 额外公开基线，空掩膜策略须声明 |
| B3 | SAM2.1 encoder + fixed projection + template/search + head | 统一工程基线 |
| A1 | B3 + learnable spectral projection | 适配贡献 |
| A2 | A1 + target conditioning | 目标条件贡献 |
| A3 | A2 + native spectral residual | 原生光谱贡献 |
| A4 | A3 + S→V only | 单向贡献 |
| A5 | A3 + V→S only | 反向贡献 |
| A6 | A3 + bidirectional BSSI | 双向贡献 |
| T1 | A6 + ordinary temporal attention | 普通时序贡献 |
| T2 | T1 + spectral bias | 完整主模型 |
| T3 | T2 + compatible SAM2 weight initialization | 可选时序迁移贡献 |

P0/P1：同架构随机/预训练空间权重，控制冻结和训练预算（随机冻结不宜作唯一对照）；P2/P3：同架构随机/兼容时序权重。追加 T4：同架构 joint_bidirectional vs parallel_causal（真实 ids，均并行）；T5：context dropout=0 vs 0.1；T6：在线 History K=1/4/8、anchor-only；记录训练初步预测上下文与在线最终预测上下文差异。所有实验输出真实 CSV/JSON，未运行不填数字。T2 可在 T3 尚未通过时作为完整主模型，但论文需明确时序模块是受 SAM2 启发的自研模块，而非完整原生时序参数继承。

## 10. 分阶段执行与硬验收（不能跳过）

P0 源码/环境审计：真实 Git SHA、许可、依赖、现有路径、GPU、权重 hash、baseline 启动日志；若未获得许可复制代码则独立实现。P1 原生数据：15/16/25 波段真实读取，检查全量 split，记录坏文件/NaN/bbox 与尺寸；padding 不变性，crop/affine round trip、ROIAlign 对齐。P2 SAM2 baseline：真实预训练匹配清单，关闭 BSSI wrapper 与原 encoder 输出数值对齐，128/256 尺寸与 FPN stride 检查，真实 GPU forward/backward。P3 TCSA+BSSI：分别真实梯度检查；记录每个启用分支的 grad norm、参数更新、冻结参数不变；模板换位和无效波段扰动测试；双向路径确实影响后续 stage。P4 SCTM：默认无 ids 的 4-search 并行联合训练，N_s=1/2/4、乱序/重复、slot 对应、同样本隔离、已知重复 mask、GT-free 初步解码、ROI 梯度、spectral bias 梯度、context dropout、空上下文安全性；关闭随机因素后的置换等变性；可选因果 mask 下未来扰动不影响较早输出；在线 memory 上限、anchor 不变、reset、history id<t；禁用模块无残留路径。P5 全链训练：在真实少量样本 overfit 100 step，记录实际 loss/IoU 走势与有限梯度，不设虚构精度阈值；若不收敛先诊断。真实 200 样本 pilot，测试至少一次 optimizer step、checkpoint save/resume、eval；训练与测试无 GT 泄漏。P6 在线闭环：真实序列仅初始 GT，完整逐帧预测，坐标合法、无 NaN、历史有界；同一 J/S、同一 context tokens/mask、eval 模式下并行 SCTM 与单 query SCTM 数值一致（不要求默认双向 clip 与在线 step 整体输出一致）；同一视频前缀追加/替换未来帧不得改变已产生在线输出；记录实际 AUC/DP@20 与 FPS/显存。P7 正式训练：仅在前述关键检查通过且 GPU/数据许可满足时运行；保留原 checkpoint，训练日志不伪造；失败报告 traceback、已试修复和未完成项。正式训练轮数可从 30 起，依据验证集收敛调整。不得以 dry run、随机张量 smoke 或单元测试通过代替真实数据/GPU 验证。

### 10.1 验收报告模板

| 检查项 | 状态 PASS/FAIL/BLOCKED/NOT RUN | 真实命令 | 日志/证据 | 问题及修复 |
|---|---|---|---|---|
| 源码审计 | | | | |
| 数据解码及 split | | | | |
| 权重加载及覆盖率 | | | | |
| 三模块真实梯度 | | | | |
| 100-step overfit | | | | |
| 200-sample pilot | | | | |
| checkpoint resume | | | | |
| 在线跟踪 | | | | |
| 消融开关 | | | | |
| 性能评估 | | | | |

最终汇报实际创建/修改文件、commit/diff、运行命令、真实测试数量、数据量、GPU 峰值、checkpoint 路径、训练和评测状态、现有不足。不可将源代码下载、接口预案或假想结果写为已完成实验。

## 11. 最终设计主线

原生光谱信息不是仅被压缩成 SAM2 可接受的 RGB-like 输入，而是作为贯穿空间适配、双向表征与跨帧身份关联的条件。TCSA 保留并选择原生波段，BSSI 使空间/光谱互相补充，SCTM 以光谱关联约束跨帧注意力（训练并行联合、在线因果），Center Head 统一定位。无额外 mask GT、无人工记忆可靠性阈值。三模块创新性仍需与现有公开研究完整排查，并通过真实消融证明。本文是工程实施规范，不是已完成、已验证的新模型。
