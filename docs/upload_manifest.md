# GitHub 同步范围

目标私有仓库：`zhouyiqingzyq-web/SST-SAMTrack`。

同步根目录规范与 README，以及 `docs/`、`experiments/`、`lib/`、`sst_samtrack/`、`sst_samtrack_v03/`、`tests/`、`tools/`、`tracking/` 内的源码和文本文件，以及 `data_splits/` 下的 `manifest.json`。`docs/conversation_transcript.md` 收录本地会话日志中可取得的用户和助手可见正文；它不是聊天服务端的完整导出。

以下本地内容保留在原位，不纳入普通 Git 同步：

| 内容 | 原因 |
| --- | --- |
| `output/`（约 18 GB） | 包含训练 checkpoint、正在写入的运行文件和大量实验产物；单个权重常超过 GitHub 100 MB 文件上限。关键验证结果已在 `docs/` 记录。 |
| `pretrained_models/`、`*.pt`、`*.pth`、`*.pth.tar` | 原始预训练权重和训练权重。 |
| `tensorboard/` | 生成的事件文件。 |
| `data_splits/*/train/`、`data_splits/*/val/` | 指向服务器原始数据集的绝对路径软链接。 |
| 缓存文件、虚拟环境、凭据 | 不属于可复现源码。 |

远端已有历史保留；同步仅添加或更新本地现有的上述文件，不删除远端其他文件。
