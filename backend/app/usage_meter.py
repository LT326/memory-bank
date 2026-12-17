"""压测专用只读 usage 埋点（§C V75）。

仅当环境变量 `EVAL_USAGE_LOG_PATH` 被设置时把每次 LLM 调用的 usage 追加为 JSONL；
生产环境未设置该变量时所有函数立即返回，不改变接口、不落盘。由 soak 启动后端子进程时注入。
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from typing import Any

_LOCK = threading.Lock()


def _usage_dict(usage: Any) -> dict[str, int]:
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return {
            key: int(value)
            for key, value in usage.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
    result: dict[str, int] = {}
    for key in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
    ):
        value = getattr(usage, key, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            result[key] = int(value)
    details = getattr(usage, "completion_tokens_details", None)
    if details is not None:
        reasoning = getattr(details, "reasoning_tokens", None)
        if isinstance(reasoning, (int, float)) and not isinstance(reasoning, bool):
            result["reasoning_tokens"] = int(reasoning)
    return result


def record_usage(
    kind: str,
    model: str | None,
    usage: Any,
    *,
    at: datetime | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    """记录一次调用 usage；未开启 EVAL_USAGE_LOG_PATH 时零开销直接返回。"""
    path = os.environ.get("EVAL_USAGE_LOG_PATH")
    if not path:
        return
    timestamp = at or datetime.now().astimezone()
    entry: dict[str, Any] = {
        "ts": timestamp.isoformat(timespec="seconds"),
        "kind": kind,
        "model": model,
        **_usage_dict(usage),
    }
    if meta:
        entry["meta"] = meta
    line = json.dumps(entry, ensure_ascii=False)
    with _LOCK:
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            return
