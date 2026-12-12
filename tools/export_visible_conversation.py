"""Export user and assistant text from a local Codex JSONL session.

This deliberately excludes tool traffic, internal reasoning, and session metadata.
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    messages = []
    with args.session.open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            if entry.get("type") != "response_item":
                continue
            payload = entry.get("payload", {})
            if payload.get("type") != "message":
                continue
            role = payload.get("role")
            if role not in {"user", "assistant"}:
                continue
            parts = [
                part["text"]
                for part in payload.get("content", [])
                if part.get("type") in {"input_text", "output_text"}
                and isinstance(part.get("text"), str)
            ]
            body = "\n\n".join(parts).strip()
            if not body or body.startswith((
                "<environment_context>",
                "<external_codex_apps_open_page>",
                "Another language model started to solve this problem",
                "## 当前任务\n\n用户要求将 `/data/zhouyiqing/tmp/SST-SAMTrack`",
            )):
                continue
            if body.startswith("<send_user_message_question_reply>"):
                try:
                    response = body.split("\n", 2)[1]
                    answers = json.loads(response)
                    body = "\n".join(
                        f"问题：{item['question']}\n回答：{item['answer']}"
                        for item in answers
                    )
                except (IndexError, KeyError, ValueError):
                    continue
            messages.append((role, entry.get("timestamp", ""), body))

    lines = [
        "# SST-SAMTrack 对话记录",
        "",
        "来源：本地 Codex 会话日志中可读取的用户与助手可见文本消息。",
        "不包含工具调用、工具输出、内部推理、系统提示和环境元数据。时间为 UTC。",
        "",
    ]
    for index, (role, timestamp, body) in enumerate(messages, 1):
        label = "用户" if role == "user" else "助手"
        lines.extend((f"## {index}. {label} · {timestamp}", "", body, ""))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Exported {len(messages)} visible messages to {args.output}")


if __name__ == "__main__":
    main()
