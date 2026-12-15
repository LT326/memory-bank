"""Prompt 组装（方案 §5.7）。

T4.1 先提供最小版：system 人设占位 + 最近窗口历史 + 本轮 user；
T4.2 会替换为完整七段组装（含 latest_reminder、冲突优先级与 stale 标注）。
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from app.memory import episodic, short_term

DEFAULT_PERSONA_TEXT = "你是长期陪伴用户的 AI 助手。"


async def build_messages(
    session_id: int,
    current_turn_id: int,
    user_message: str,
    recalls: Sequence[episodic.Recall] | None = None,
    *,
    persona_text: str | None = None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """组装发给主聊天模型的 OpenAI 兼容消息列表（T4.1 最小版）。"""
    del recalls, now
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": persona_text or DEFAULT_PERSONA_TEXT}
    ]
    for message in await short_term.build_window(session_id):
        if message.turn_id == current_turn_id:
            continue
        if message.role not in ("user", "assistant"):
            continue
        messages.append({"role": message.role, "content": message.content})
    messages.append({"role": "user", "content": user_message})
    return messages
