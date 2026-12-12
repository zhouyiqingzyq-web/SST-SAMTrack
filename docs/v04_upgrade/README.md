# SST-SAMTrack v0.4 升级文档包

> 状态：设计与实施规范，非 v0.4 已实现或已完成训练的证明。基线固定为 [v0.3 源码 db6565660a3e](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/tree/db6565660a3e0a9169a19bb9747ffabfbb3a34a2)。保持原 v0.2/v0.3 代码、配置、权重、日志及运行中任务不变。本目录仅包含研发文档。

## 阅读顺序

| 文件 | 内容 |
|---|---|
| [完整 Codex 实施任务书](../../SST-SAMTrack_Codex_Prompt_v0.4.md) | 0–14 节，模型、工程、GPU、权重、数据、消融及交付 |
| [Codex 启动提示词](Codex_start_prompt.md) | 直接复制至 Codex，引用完整文档 |
| [架构与数据流图集](architecture_diagrams.md) | v0.3 实际结构、v0.4 候选结构、TCSA/PSCE、ViT、BSSI、SCTM、训练和在线推理、权重与三域 |
| [源码改造及验收矩阵](source_change_and_acceptance.md) | 固定提交的源码引用、差异、数学问题、张量契约、验收用例和实验矩阵 |
| [原始讨论整理](design_discussion.txt) | 用户提供的两轮完整技术问答文本；去除浏览器 Mermaid CSS，仅重建图形，不声称保留原图片像素 |

## 已有 v0.3 证据（固定版本）

- [v03_architecture.md](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_architecture.md)
- [v03_tensor_contracts.md](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_tensor_contracts.md)
- [v03_pretrained_weight_report.md](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_pretrained_weight_report.md)
- [v03_source_audit.md](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_source_audit.md)
- [v03_parameter_trainability_report.md](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_parameter_trainability_report.md)
- [v03_validation_report.md](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_validation_report.md)
- [v03_experiment_plan.md](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/docs/v03_experiment_plan.md)
- [v03_v6_norm_imec16.yaml](https://github.com/zhouyiqingzyq-web/SST-SAMTrack/blob/db6565660a3e0a9169a19bb9747ffabfbb3a34a2/experiments/sst_samtrack/v03_v6_norm_imec16.yaml)

## 决策摘要

HiViT/AQATrack 主导跟踪判别；原生 HSI 经过3D局部编码、光谱窗口 attention、模板条件聚合、域适配和 ViPT 兼容 ViT Blocks 建模；SAM2.1 Tiny 提供单次空间先验；BSSI 双流阶段同步、共享光谱状态；SCTM-Query 和原512输入 Center Head 尽量不变。三域统一模型与共享 checkpoint 是必要能力。先基于真实 v0.3 实验协议验证增量，再转 HOT2023 ALL。原始 ViPT 视觉预训练不等于原生高光谱预训练；材料判别和相似干扰抑制是待验证目标，而不是现成结果。

保留 G=2 作为初始对照；4层 ViT 轻量候选、12层完整对照；不使用当前测试 GT、不使用人工可靠性门限、不新增完整 Tracker。外部开源代码仅在许可证及真实来源审计后复用。本提交不包含模型权重、数据或 v0.4 实验结果。
