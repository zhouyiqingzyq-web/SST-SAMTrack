# SST-SAMTrack — Codex 全流程科研工程实施任务书

**Spectral–Spatial–Temporal Adaptation of Segment Anything Model for Hyperspectral Object Tracking**  
版本：v0.1 设计规范 | 状态：待源码审计、实现与真实实验验证

## 0. 给 Codex 的执行指令

你是高光谱单目标跟踪、PyTorch、SAM2.1 和科研工程复现专家。请在当前授权工作区内建立独立项目 SST-SAMTrack，实现本文所有必选模块、训练和在线推理链路。不要只生成文档、空壳、伪代码、随机特征或不参与主路径的装饰模块。先检查现有目录、Git 状态、环境、GPU、数据和权重，再执行源码审计及分阶段实现；每阶段实际运行测试、记录证据，失败先定位并修复。缺少数据、权重、GPU或权限时明确标为 BLOCKED，不伪造成功，不擅自安装覆盖现有环境，不删除已有项目，不向外部上传私有代码、数据、论文、日志或凭据。只使用已授权的本地/远程工作区；不要推送仓库或公开项目。独立开发目录和分支，已有未提交修改不得覆盖。无须为每个普通代码修改反复确认，但涉及破坏性操作、权限、外发或环境重建须获得授权。

最终交付：完整源码、可执行脚本、配置、README、设计说明及张量流、第三方来源与许可证清单、测试、实测日志和实验清单。按阶段实现，不以生成计划替代实际编码。以下路径均为建议新增路径，原仓库真实路径以 clone 后审计为准。无现有工作区时先建立新目录；不得猜测服务器、数据根目录或 GPU 空闲状态。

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
  tools/{audit_sources.py,check_env.py,check_data.py,inspect_ckpt.py,smoke.py,overfit.py,pilot.py,profile.py,eval_sst.py}
  tests/{test_spectral.py,test_backbone.py,test_bssi.py,test_history.py,test_temporal.py,test_coords.py,test_training.py,test_online.py,test_ablation.py}
  docs/{source_audit.md,architecture.md,tensor_contracts.md,third_party.md,experiment_plan.md,validation_report.md}
  pretrained_models/  # ignored
  output/             # ignored
  README.md
```

实际继承目录不同时按源码调整；保持原始 `csstrack` 注册项可用，新增 `sst_samtrack`，不得覆盖其他模型。新增配置从现有 yacs/easydict 实现继承，不引入第二套不必要的配置系统。所有运行路径可通过配置或环境变量覆盖，禁止硬编码私有路径。

## 3. 总体数据流

```mermaid
flowchart TD
 Z[Initial HSI template + bbox] --> TCSA[TCSA: native-band target-conditioned adaptation]
 X[Current HSI search] --> TCSA
 TCSA --> P[3-channel spatial projection]
 TCSA --> R[Native spectral pyramid]
 P --> H[Pretrained SAM2.1 Hiera stages]
 R <--> H
 H --> B[BSSI: stage 3/4 bidirectional interaction + FPN]
 R --> B
 B --> J[Template-search interaction]
 J --> Q[Current dense spatial-spectral query]
 Z --> A[Immutable anchor tokens]
 A --> M[History: anchor + FIFO]
 M --> T[SCTM: spectral-conditioned causal attention]
 Q --> T
 T --> O[Center tracking head]
 O --> C[Predicted bbox in current crop]
 C --> E[Box Token Encoder]
 J --> E
 E --> N[Append AFTER prediction; next frame only]
 N --> M
 C --> W[Map to original frame]
```

图中双向箭头表示阶段内顺序执行的两次交互，并非循环依赖。模板缓存由初始帧生成一次；搜索分支逐帧运行。TCSA 的模板描述固定，搜索波段权重可以随当前输入变化。训练和推理都必须使用同一 `forward_step`。当前帧预测后才产生下一帧历史。历史状态不得被跨视频共享。

### 3.1 统一张量契约（示例 B=2, Cmax=25, D=256, K=4, 每历史帧 P=4）

| 张量 | shape | 语义 |
|---|---|---|
| template | [B,Cmax,128,128] | native HSI；padding 非有效波段 |
| searches | [B,T,Cmax,256,256] | 有序连续训练片段 |
| band_mask | [B,Cmax] bool | 真值表示有效波段；每样本至少一波段 |
| wavelengths | [B,Cmax] optional | 真实波长；未知时 metadata mask，不编造 |
| template_box | [B,4] | 模板 crop 内 normalized xyxy |
| target descriptor q_z | [B,Cmax,Ds] | 逐波段目标/背景统计编码 |
| projected image | [B,3,H,W] | SAM2 归一化输入前的三通道投影 |
| spectral pyramid R_l | [B,Ds_l,H_l,W_l] | 保留原生波段判别信息的空间网格 |
| Hiera F_l | [B,D_l,H_l,W_l] | wrapper 对外 NCHW；内部布局遵循官方源码 |
| template fused grid | [B,D,8,8] | 默认 stride16，实际输出动态检查 |
| search fused grid | [B,D,16,16] | 默认 stride16，实际输出动态检查 |
| Q | [B,N,D], N=256 | 当前搜索网格序列 |
| spectral Qs | [B,N,Ds] | 与 Q 严格空间对齐 |
| memory M | [B,L,P,D], L<=K+1 | anchor + recent FIFO；P=4（2x2 ROI） |
| spectral memory Ms | [B,L,P,Ds] | 对齐的光谱历史 token |
| history_valid | [B,L,P] bool | padding/空槽，不表示人工可靠性 |
| frame_ids | [B,L] int64 | 真实因果时间戳 |
| history_boxes | [B,L,4] | 原图 normalized xyxy，几何元数据 |
| temporal output | [B,D,16,16] | 残差时序增强 |
| score_map | [B,1,Hf,Wf] | center logits |
| size_map/offset_map | [B,2,Hf,Wf] each | 尺度与网格内偏移，依原 head 定义 |
| pred_boxes | [B,4] | 明确 normalized crop cxcywh；与训练 loss 对齐 |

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

### 6.1 历史结构与 Box Token Encoder

从当前 **预测前的融合网格 J** 和对齐光谱网格 S 提取历史，避免递归缓存已经融合全部历史的表征造成难以解释的重复传播。初始模板 U_z 以初始框 ROI 建立 anchor；每帧输出预测框后，从 J、S 使用 ROIAlign (2×2, P=4) 得到 M[B,P,D]、Ms[B,P,Ds]，附带原图归一化 box、时间 id、有效槽位。明确使用 crop normalized xyxy→feature grid xyxy（乘各自 Wf,Hf）且 ROIAlign spatial_scale=1、aligned=True；用测试验证边界/宽高/crop affine。不得将原图像素直接作为 feature 坐标。ROIAlign 对输入特征可微；默认预测框坐标 detach，不声称支持 box 坐标梯度。

历史状态 `HistoryState(anchor, recent_fifo, valid, frame_ids, boxes)`：初始 anchor 永不覆盖；recent FIFO 最大 K=4（可选 8）。每个真实有效帧写一次，不依据得分、光谱角或手工可靠性门。无效 padding 帧不写；不依赖当前 GT 参与预测。序列边界必须 reset。张量显式设备与 dtype；在线历史 detach，测试中长序列内存有界。训练默认 truncated BPTT，可配置历史 detach（默认最近 clip 内特征保留梯度，clip 边界 detach），记录实际行为。

### 6.2 因果时序注意力

当前 J flatten 为 Q0[B,N,D]；历史 M flatten 为 [B,LP,D]。光谱查询 S_q 与历史 Ms 分别经 learned projection 并 L2 normalize，得到 `Cspec=Sq @ Sk.transpose(-1,-2)`，shape [B,N,LP]。空间 Q/K/V 使用 8 heads、D=256；注意力 logits：

`logits = QK^T/sqrt(d_head) + gamma_h * Cspec + RelativeTimeBias(delta_t) + OptionalGeometryBias`

`A = masked_softmax(logits, history_valid & frame_id < t)`，`Y = J + alpha_t * Out(A @ V)`；可接 FFN。gamma_h 学习，初始小正值；相对时间使用可学习 embedding 或连续编码。默认几何偏置关闭；开启时仅使用历史框与当前 search grid 映射至同一原图坐标系，不能使用当前 GT/未来框。mask 仅表示合法/过去 token。全 mask/无历史时返回 J（或按 batch 样本 fallback），避免 NaN；初始 anchor 正常有效。光谱关联偏置必须实际进入 softmax 前 logits；不允许用普通 attention + 无效外置 spec loss 冒充。PyTorch SDPA 若使用 additive mask 要验证 dtype/broadcast 与 bool 语义；调试注意力权重只在诊断时导出，避免内存过大。

### 6.3 SAM2 时序权重迁移（可选、独立实验）

官方 Small Memory Attention d_model=256、kv_in_dim=64、RoPE 网格结构、4 层；本项目历史为紧凑 ROI tokens，默认多头自定义结构，不能直接原封不动复用。实现 `init_from_sam2_memory(checkpoint, mapping)`，逐键核对语义、形状及 head/layout；仅迁移经确认兼容的 Q/out projection、FFN/Norm 等（实际集合由审计确定，不强制迁移），不对不兼容 K/V 静默 reshape。可选独立 `sam2_compatible` 模式用 64-d memory projection 并显式处理无二维网格的 token positional encoding、mask 和可学习 spectral bias；如结构确实无法保持兼容，则标为 BLOCKED 或改用部分迁移，禁止声称完整原生 Memory Encoder 已复用。报告 matched/skipped/missing、参数占比与数值验证；随机初始化与部分迁移须同架构对照。默认不使用 SAM2 mask decoder/prompt encoder/video predictor。

### 6.4 时序训练抗漂移

同一序列取严格递增连续/有限间隔 clip，初始模板早于所有 search。训练时以可配置 scheduled sampling 混合历史 GT 框与模型预测框（仅用于 **过去帧写入**）；最终必须完成全预测历史训练及评测。初始模板框为唯一测试 GT。引入历史 box jitter、随机历史槽位 dropout、搜索遮挡/背景扰动；clip 内 crop 由上一预测/扰动历史生成或预裁剪模拟，必须明确区分 oracle crop 与真实 online rollout，并进行真实闭环评测。禁止把当前 GT crop 中心当作在线中心。遮挡不可见标注是否参与损失依据数据协议，不假设额外 visibility GT。

## 7. 模型前向、训练与推理接口

```python
# 接口规范，非可直接执行的完整代码
class SSTSAMTrack(nn.Module):
    def encode_template(self, template, template_box, band_meta):
        # TCSA -> Hiera stage-wise BSSI -> FPN/fusion -> anchor
        return template_state, history_state

    def forward_step(self, search, template_state, history_state,
                     band_meta, crop_meta, frame_id):
        # TCSA -> Hiera/BSSI -> template-search -> SCTM -> head
        # return output AND pre-temporal features used to build next memory
        return outputs, current_context

    def append_history(self, history_state, current_context, box_crop,
                       box_image, frame_id, valid=None):
        # ROI tokens -> immutable anchor + bounded FIFO
        return next_history_state

    def forward_clip(self, template, searches, template_box,
                     band_meta, crop_metas, frame_ids, targets=None):
        template_state, history = self.encode_template(template, template_box, band_meta)
        results = []
        for i in range(searches.shape[1]):
            out, ctx = self.forward_step(searches[:, i], template_state, history,
                                        band_meta, crop_metas[i], frame_ids[:, i])
            results.append(out)
            # teacher forcing only if training, explicitly configured; never at eval
            box_crop = choose_past_write_box(out, targets, i, training=self.training)
            box_image = crop_to_image(box_crop, crop_metas[i])
            history = self.append_history(history, ctx, box_crop, box_image, frame_ids[:, i])
        return results
```

真实实现使用 typed dataclass/NamedTuple，选择 box 与坐标转换函数必须实现。区分 `cxcywh`/`xyxy`，禁止重复归一化。`forward_step` 无 GT 参数；history 更新在输出之后。Center Head 沿用 CSSTrack 中心热图/尺度/偏移及解码；实际 head 接口审计后适配，不强制使用不存在的方法。训练回归框、热图 target 构建、归一化及 loss 与原 head 一致。默认 `L = L_focal + 5 L1 + 2 L_GIoU` 仅为建议起点，优先沿用已审计基线权重。初期 `lambda_spec=lambda_temp=0`；后续若加入对比学习，正负样本取有明确 box 标签的目标/周围背景区域，避免假设同一目标全像元同光谱。不能通过使用未来帧构造前向特征；训练损失可使用当前 GT 监督定位。

在线 tracker：`initialize(image, info)` 从真实初始 bbox 取 template crop 并缓存；`track(image, info=None)` 由上一预测框构造搜索 crop，保持全波段，调用 forward_step、head decode、crop_to_image、边界裁剪，再 append_history 并更新 previous_bbox；返回 `target_bbox`（原图 xywh）。坐标 clipping 只为合法几何，不是可靠性筛选。不要从测试 `info` 读取当前 GT；首帧按基准协议计分。测试不进行权重更新。

## 8. 配置建议与运行命令契约

建议配置（按原工程 YAML schema 合并，键名由 Codex 实际实现）：

```yaml
MODEL:
  NAME: sst_samtrack
  BACKBONE: {TYPE: sam2.1_hiera_tiny, FROZEN: true, CHECKPOINT: pretrained_models/sam2/sam2.1_hiera_tiny.pt}
  SPECTRAL: {ENABLED: true, TARGET_CONDITION: true, NATIVE_RESIDUAL: true, C_MAX: 25, DIM: 128}
  BSSI: {ENABLED: true, STAGES: [3, 4], S_TO_V: true, V_TO_S: true, DIM: 128}
  MATCH: {DIM: 256, HEADS: 8}
  TEMPORAL: {ENABLED: true, SPEC_BIAS: true, INIT: random, HISTORY: 4, ROI_SIZE: 2, DIM: 256, HEADS: 8, GEOMETRY_BIAS: false}
  HEAD: {TYPE: CENTER}
DATA:
  TEMPLATE: {SIZE: 128}
  SEARCH: {SIZE: 256}
  CLIP_LENGTH: 3
TRAIN:
  BATCH_SIZE: 4
  EPOCH: 30
  LR: 0.0001
  BACKBONE_MULTIPLIER: 0.1
  AMP: bf16
  WEIGHT_DECAY: 0.0001
  SEED: 42
```

Tiny 起步、Small 对照；24GB GPU 初始 batch=2/4，真实显存测试后 8/16 或梯度累积。不得承诺固定 batch 可运行。记录每 GPU batch、梯度累积、world size 与有效 batch。所有训练/测试路径须在 README 给出经过实测的命令；以下是要求实现的 CLI 约定，并非已存在或已运行的脚本：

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
CUDA_VISIBLE_DEVICES=0 python tools/eval_sst.py --config tiny --dataset hot2020 --checkpoint <actual-checkpoint-path>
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

P0/P1：同架构随机/预训练空间权重，控制冻结和训练预算（随机冻结不宜作唯一对照）；P2/P3：同架构随机/兼容时序权重。History K=1/4/8，anchor-only，移除历史扰动。所有实验输出真实 CSV/JSON，未运行不填数字。T2 可在 T3 尚未通过时作为完整主模型，但论文需明确时序模块是受 SAM2 启发的自研模块，而非完整原生时序参数继承。

## 10. 分阶段执行与硬验收（不能跳过）

P0 源码/环境审计：真实 Git SHA、许可、依赖、现有路径、GPU、权重 hash、baseline 启动日志；若未获得许可复制代码则独立实现。P1 原生数据：15/16/25 波段真实读取，检查全量 split，记录坏文件/NaN/bbox 与尺寸；padding 不变性，crop/affine round trip、ROIAlign 对齐。P2 SAM2 baseline：真实预训练匹配清单，关闭 BSSI wrapper 与原 encoder 输出数值对齐，128/256 尺寸与 FPN stride 检查，真实 GPU forward/backward。P3 TCSA+BSSI：分别真实梯度检查；记录每个启用分支的 grad norm、参数更新、冻结参数不变；模板换位和无效波段扰动测试；双向路径确实影响后续 stage。P4 SCTM：测试 memory 长度上限、anchor 不变、跨视频 reset、历史 id<t、未来帧扰动不影响过去输出、空历史、batch 混合有效 mask、history spectral bias 梯度、禁用模块无残留路径。P5 全链训练：在真实少量样本 overfit 100 step，记录实际 loss/IoU 走势与有限梯度，不设虚构精度阈值；若不收敛先诊断。真实 200 样本 pilot，测试至少一次 optimizer step、checkpoint save/resume、eval；训练与测试无 GT 泄漏。P6 在线闭环：真实序列仅初始 GT，完整逐帧预测，坐标合法、无 NaN、历史有界；同输入、同历史、eval 模式下 step 与 clip 输出一致；记录实际 AUC/DP@20 与 FPS/显存。P7 正式训练：仅在前述关键检查通过且 GPU/数据许可满足时运行；保留原 checkpoint，训练日志不伪造；失败报告 traceback、已试修复和未完成项。正式训练轮数可从 30 起，依据验证集收敛调整。不得以 dry run、随机张量 smoke 或单元测试通过代替真实数据/GPU 验证。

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

原生光谱信息不是仅被压缩成 SAM2 可接受的 RGB-like 输入，而是作为贯穿空间适配、双向表征与跨帧身份关联的条件。TCSA 保留并选择原生波段，BSSI 使空间/光谱互相补充，SCTM 以光谱关联约束因果历史注意力，Center Head 统一定位。无额外 mask GT、无人工记忆可靠性阈值。三模块创新性仍需与现有公开研究完整排查，并通过真实消融证明。本文是工程实施规范，不是已完成、已验证的新模型。
