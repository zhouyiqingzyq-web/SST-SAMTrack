# Codex 启动提示词：SST-SAMTrack v0.4

请在当前 SST-SAMTrack 项目内读取根目录 `SST-SAMTrack_Codex_Prompt_v0.4.md` 及 `docs/v04_upgrade/` 下 README、architecture_diagrams.md、source_change_and_acceptance.md、design_discussion.txt。结合真实 v0.3 源码及 docs/v03_*，不要仅依据旧对话里的假设。固定参考 commit db6565660a3e0a9169a19bb9747ffabfbb3a34a2，本地更新需审计，不 reset、不覆盖未提交工作。保留 v0.2/v0.3 模型、日志、权重、配置和当前运行任务。

按完整任务书实际实施独立 v0.4：HiViT/AQATrack 主导，原生光谱分支保留 Conv3D 3×16×16/stride(1,16,16)，增加沿窗口轴的掩码 attention、模板目标/背景条件非线性聚合、三域适配、128→768 token 映射及真实 ViPT 预训练 ViT Blocks。共享 ViT 每个 Z-X 配对一次，G 个 HiViT 共享权重，SAM 每图一次；保留真实 HiViT 20 main blocks 的 before-block 5/12 注入语义，阶段同步双向 BSSI，共享光谱状态一次反向更新；修复 GroupFusion 的线性 q 常数抵消；保留512维 Head、128维 SCTM 光谱接口与独立初始模板 anchor。SCTM 训练1T+4S、同样本联合隐式学习，不强制真实帧号排序、连续或逐帧递归；测试严格在线因果、上一框裁剪、Hann、坐标回映及预测后缓存。禁止 Mask GT、人工阈值和不必要的整套主干叠加。

核实真实 `ViPT_all.tar` 的 key/shape/dtype/语义及来源，按 allowlist 严格迁移实际兼容的768维 Blocks；首轮连续前4层，完整12层对照；关闭 CE 剪枝、保持稠密 Z-X layout。仅冻结成功迁移的原主干，autograd 穿过冻结层，新光谱/提示/域适配及 Head 训练。Fresh、resume、test 分离，旧 checkpoint 严格兼容。真实补齐 HOT2023 Red-NIR15/VIS16/NIR25 数据链路：逐域真实解码与标注核对、Loader stack 前 padding、逐样本 mask/domain、同一个模型和 optimizer、mixed batch、同一完整 checkpoint 分域与 ALL OPE；官方 validation 仅最终 test，内部验证从 train 划分，不擅删异常或改 GT。保留 IMEC16 与 v0.3 匹配的实验。

全部使用 `SSTtrack_newenv`，遵照 P0–P9、源码验收矩阵和图集；真实 GPU B1→2→4、T4 不变、100步过拟合、200样本 pilot、实际参数更新、checkpoint resume、在线跟踪及正式训练测试。不得绕过权限、杀其他任务或以 CPU 结果冒充 GPU；资源阻塞时明确 BLOCKED、给出按实际入口核实的运行命令。按任务书交付源码、配置、权重映射、真实验证报告及指标。不要停留在伪代码，不伪造实验，不擅自向外部上传任何研究内容或数据。现在从 P0 开始。
