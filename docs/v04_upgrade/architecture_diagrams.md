# v0.3 实际架构与 v0.4 候选设计图集

基线： [v0.3 实际架构](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_architecture.md)、[张量契约](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_tensor_contracts.md)。图1及图2左半基于该版本；其余为实施候选示意，不是已实现的代码证据。所有 Mermaid 为可维护源文本；原对话中没有随粘贴文本提供独立图片，以下按已知数据流重建。图中颜色只区分语义。

## 图1 · v0.3 已实现 V6 总体数据流

~~~mermaid
flowchart TD
 Z["Native Z + box"] --> T["TCSA: qz, smooth centers, mask"]
 X["Native X1...X4"] --> T
 T --> G["G=2 grouped 3-channel projections"]
 T --> N["Native Conv3D + LN + Linear masked pool"]
 T --> P["Independent SAM projection"]
 G --> H["Shared HiViT: stem + joint Z/X"]
 N --> B["Per-group BSSI: before blocks 5 and 12"]
 H --> B
 P --> S["Frozen SAM Tiny Hiera/FPN: pyramid[2]"]
 S --> B
 B --> F["GroupFusion: F 512 / S 128"]
 F --> Q["SCTM-Query"]
 Q --> O["Center Head: input 512, hidden 256"]
 O --> BOX["Box"]
~~~

实际依据：20 个 HiViT main blocks；每组独立128维光谱更新；SAM 在最后一个 hook 注入，FPN[2] 256维；固定初始 anchor 来自 group0 独立 stem。G2 normalized V6，而非所有模式均有 SAM/temporal。

## 图2 · 原生光谱编码器变化

~~~mermaid
flowchart LR
 subgraph OLD["v0.3 actual"]
 A["Native HSI"] --> B["Conv3D"]
 B --> C["LayerNorm"]
 C --> D["Linear window score"]
 D --> E["Masked softmax + sum"]
 E --> F["S: N x 128"]
 end
 subgraph NEW["v0.4 proposed PSCE"]
 N["Native HSI + mask"] --> L["Local 3D patch"]
 L --> W["Spectral-axis MHSA + FFN"]
 W --> Q["Target-conditioned masked pool"]
 Q --> DA["Domain Adapter"]
 DA --> PR["128 to 768"]
 PR --> V["ViPT-compatible ViT blocks"]
 V --> S["Deep spectral context"]
 Q --> R["Low-level spectral residual"]
 end
~~~

## 图3 · v0.4 整体架构（非对称三流）

~~~mermaid
flowchart TD
 Z["HSI template + reference box"] --> T["TCSA: qz + valid mask + domain"]
 X["HSI searches"] --> T
 T --> H0["G=2 pseudo-color groups"]
 T --> E["Full-band 3D windows"]
 T --> SM["SAM-specific projection"]
 H0 --> H1["AQATrack HiViT stem + early blocks"]
 E --> A["Spectral-axis attention"]
 A --> P["Target-conditioned full-band pool S0"]
 P --> D["Per-domain residual adapter"]
 D --> V1["128 to 768 + ViPT early joint blocks"]
 SM --> SAM["SAM2.1 Tiny FPN prior"]
 H1 --> B1["BSSI stage 1"]
 V1 --> B1
 B1 --> H2["Next HiViT blocks"]
 B1 --> V2["Next ViT blocks"]
 H2 --> B2["BSSI stage 2"]
 V2 --> B2
 SAM --> B2
 B2 --> H3["Remaining HiViT blocks"]
 B2 --> SF["Updated deep spectral state"]
 D --> SF
 H3 --> F["Nonlinear group fusion"]
 SF --> F
 F --> C["F: 512 + S: 128"]
 C --> SC["SCTM-Query"]
 SC --> HEAD["Shared pretrained-compatible Center Head"]
 HEAD --> BOX["Target box"]
 classDef spectral fill:#dceaf7,stroke:#7795b3,color:#244665
 classDef track fill:#e0eee4,stroke:#89a795,color:#315d40
 classDef fusion fill:#ece4f5,stroke:#aa98bf,color:#594675
 class E,A,P,D,V1,V2,SF spectral
 class H0,H1,H2,H3,F track
 class B1,B2,C,SC fusion
~~~

## 图4 · TCSA / PSCE 局部与全波段特征

~~~mermaid
flowchart TD
 Z["Reference Z"] --> OB["Object / background means"]
 GT["Reference box only"] --> OB
 OB --> Q["qz 128"]
 M["Band mask / domain / optional wavelengths"] --> Q
 Q --> W["Fixed per-sample group weights"]
 W --> P["Same projection for Z and X"]
 Q --> SAMW["Separate SAM projection"]
 R["Raw HSI Z or X"] --> P
 R --> SAMW
 R --> MASK["Zero invalid bands"]
 MASK --> C["Conv3D: kernel 3,16,16; stride 1,16,16"]
 C --> E["B x 23 x N x 128"]
 M --> WM["Valid triplet mask"]
 E --> AT["Reshape B*N x 23 x 128; MHSA along 23"]
 WM --> AT
 AT --> AG["Nonlinear conditional scores + masked softmax"]
 Q --> AG
 M --> AG
 AG --> S0["Weighted sum S0: B x N x 128"]
 S0 --> AD["Domain residual Adapter"]
 AD --> V["128 to 768 token projection"]
 S0 --> RES["Native residual"]
~~~

| 域 | 有效波段 | 有效窗口（连续有效前缀） | 补齐窗口 | 搜索网格 |
|---|---:|---:|---:|---|
| Red-NIR | 15 | 13 | 23 | 16×16 |
| VIS | 16 | 14 | 23 | 16×16 |
| NIR | 25 | 23 | 23 | 16×16 |

## 图5 · ViPT 真实原版与新光谱 Token 迁移路径

~~~mermaid
flowchart LR
 subgraph DA["DaSSP-style original path"]
 PC["Pseudo-color"] --> PE["2D patch embedding"]
 HSI["Native HSI"] --> HE["3D HSI patch embedding"]
 HE --> PP["Spectral prompt"]
 PE --> VT["ViT tracking blocks"]
 PP --> VT
 VT --> HD["Original tracking head"]
 end
 subgraph OUR["v0.4 candidate transfer"]
 Z["S0 / Sd template: 64 x 128"] --> ZP["128 to 768 + z position"]
 X["S0 / Sd search: 256 x 128"] --> XP["128 to 768 + x position"]
 ZP --> J["Direct joint 320 x 768"]
 XP --> J
 J --> V["Audited ViPT blocks; CE disabled"]
 V --> B["Deep BSSI exchange"]
 B --> S["Deep context plus native residual"]
 end
~~~

ViT 的原始视觉 patch embed 不直接用于新分支；4层连续前缀与完整12层对照；ViPT 预训练来源需审计，不自动视为 HSI 预训练。

## 图6 · BSSI 阶段同步（4层 ViT 候选）

~~~mermaid
flowchart TD
 H0["BT x G x 320 x 512"] --> H1["HiViT [0,5)"]
 V0["BT x 320 x 768"] --> V1["ViT [0,2)"]
 H1 --> P1["Forward prompt: same spectral snapshot to all groups"]
 V1 --> P1
 P1 --> U1["Updated grouped U"]
 U1 --> R1["Group pool then one reverse update"]
 V1 --> R1
 U1 --> H2["HiViT [5,12)"]
 R1 --> V2["ViT [2,4)"]
 H2 --> P2["Second forward prompt"]
 V2 --> P2
 P2 --> U2["Enhanced groups"]
 SAM["One SAM prior per image"] --> U2
 U2 --> H3["HiViT [12,20)"]
 U2 --> R2["One reverse update: final spectral readout"]
 V2 --> R2
 H3 --> F["Nonlinear group fusion"]
 R2 --> F
 S0["Low-level spectral residual"] --> F
 F --> OUT["F 512 / S 128"]
~~~

原 before-block hook 5/12；ViT 的 [0,2), [2,4) 是候选调度；若采用12层，可对照 [0,6), [6,12)。注意 stage2 反向结果即使没有剩余 ViT block，也必须进入最终读出。SAM 注入时机与 v0.3 对齐，若反向从 SAM 增强后特征读取，明确这一变化并单独验证。

## 图7 · DaSSP 式双向提示和组间融合

~~~mermaid
flowchart LR
 U["HiViT U_g"] --> Q["Q / K"]
 S["Shared spectral S"] --> V["V"]
 Q --> A["Spatial affinity softmax"]
 A --> P["A times V"]
 V --> P
 P --> U1["Residual enhanced U_g"]
 U --> U1
 U1 --> POOL["Aggregate all G groups"]
 POOL --> REV["K / V of reverse attention"]
 SV["Spectral ViT state"] --> REVQ["Spectral query"]
 REVQ --> REV
 REV --> SV1["Updated shared spectral ViT"]
 SV --> SV1
 U1 --> GF["Nonlinear group scores"]
 SV1 --> GF
 QZ["Template qz"] --> GF
 GF --> F["Weighted U + spectral residual"]
~~~

GroupFusion 评分需非线性/乘性交互；同组广播的线性 q 常数被 softmax 抵消。固定 U/S 改 q，验收相对权重变化。

## 图8 · HOT2023 三域联合数据链路

~~~mermaid
flowchart TD
 R["15-band Red-NIR train"] --> D["Domain-aware native decoder"]
 V["16-band VIS train"] --> D
 N["25-band NIR train"] --> D
 D --> S["Original sampler / processing: one Z + four X"]
 S --> P["Pad to 25 BEFORE stack; mask + domain + count"]
 P --> L["Mixed-domain batch"]
 L --> M["Shared v0.4 model + routed domain adapters"]
 M --> O["One joint loss / optimizer / trainer"]
 O --> C["One complete checkpoint"]
 C --> R1["Red-NIR official test"]
 C --> V1["VIS official test"]
 C --> N1["NIR official test"]
 R1 --> ALL["ALL OPE aggregation by official rule"]
 V1 --> ALL
 N1 --> ALL
~~~

Official validation 仅最终 test；train 内独立 validation 用于选择。每个样本内同一视频/目标/域，不同样本不能在时序 attention 中互联。

## 图9 · SCTM 训练与在线测试

~~~mermaid
flowchart TD
 Z["Independent template stem + native S + reference box"] --> A["Fixed anchor: 4 visual 512 / spectral 128"]
 X["Four search F/S"] --> Q["Query encoder: pre-temporal tokens"]
 A --> Q
 Q --> C["Other search tokens + anchor; self mask"]
 A --> C
 C --> T["Spectral-biased temporal attention"]
 X --> T
 T --> H["Shared Center Head"]
 H --> L["All four search localization losses"]
~~~

~~~mermaid
flowchart TD
 I["First frame and initial GT"] --> A["Cache independent template / qz / anchor"]
 F["Current frame t"] --> C["Crop around previous predicted state"]
 C --> E["TCSA / HiViT / ViT / BSSI"]
 A --> E
 E --> T["Current F/S + historical query tokens"]
 A --> T
 H["History of prior processed frames"] --> T
 T --> O["Center Head + Hann + decode + map back + clip"]
 O --> B["Current prediction"]
 B --> C
 E --> Q["Extract current pre-temporal query tokens"]
 Q --> AP["Append and detach after prediction"]
 B --> AP
 AP --> H
~~~

Online 图的回边表示下一帧，不表示当前帧循环。训练不要求严格帧号排序；默认 joint bidirectional 不称严格因果训练。

## 图10 · 权重与梯度

~~~mermaid
flowchart LR
 A["AQATrack"] --> H["Frozen HiViT"]
 A --> HE["Trainable compatible head"]
 V["ViPT_all.tar"] --> VT["Audited frozen ViT blocks"]
 S["SAM2.1 Tiny"] --> SAM["Frozen Hiera/FPN"]
 N["New parameters"] --> AD["TCSA / 3D / window / pool / domain / maps"]
 N --> P["BSSI / fusion / SCTM"]
 AD --> H
 AD --> VT
 AD --> SAM
 H --> P
 VT --> P
 SAM --> P
 P --> HE
 HE --> L["Localization loss"]
~~~

冻结原主干不阻断到新增适配器的反向梯度。Fresh 加载三套审计权重，resume/test 严格加载完整 v0.4 checkpoint。
