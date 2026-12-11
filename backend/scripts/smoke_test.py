"""外部依赖探针（方案 §6.2 / §5.7）。

验收命令（工作目录 backend）：`uv run python scripts/smoke_test.py --probe deepseek`
任一断言失败 → 退出码 1，实际输出记入 `docs/spike-results.md` 对应节。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import date
from typing import Any, cast

import openai

from app.clients import make_deepseek_client
from app.config import get_settings

WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")

# §6.2.4：JSON Output 要求 prompt 里出现 json 字样并给出格式样例
AUX_PROMPT = (
    "你在做检索式改写。只输出 json，不要解释。格式样例："
    '{"queries": ["检索式一", "检索式二"]}\n'
    "用户消息：我昨天说的那个电影好看吗"
)

# §6.2.4：content 只剩空格时必须重试，不能当成功
MAX_ATTEMPTS = 3


def _reasoning_tokens(usage: Any) -> tuple[int, bool]:
    """返回 (reasoning_tokens, completion_tokens_details 是否存在)。

    实测：关闭思考时 API 整个省略 `completion_tokens_details`（为 null），不是返回 0；
    开思考时该对象出现且 `reasoning_tokens > 0`。缺省按 0 计。
    """
    details = getattr(usage, "completion_tokens_details", None)
    if details is None:
        return 0, False
    return int(getattr(details, "reasoning_tokens", 0) or 0), True


async def aux_json_call(prompt: str) -> dict:
    """非思考辅助调用：temperature=0、max_tokens=1024、强制关思考、JSON Output。"""
    cfg = get_settings()
    client = make_deepseek_client(cfg)

    result: dict = {}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = await client.chat.completions.create(
            model=cfg.deepseek_aux_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=1024,
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "disabled"}},
        )
        choice = response.choices[0]
        content = choice.message.content or ""
        usage = response.usage
        reasoning_tokens, details_present = _reasoning_tokens(usage)
        result = {
            "content": content,
            "data": json.loads(content) if content.strip() else None,
            "finish_reason": choice.finish_reason,
            "reasoning_tokens": reasoning_tokens,
            "reasoning_details_present": details_present,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "prompt_cache_hit_tokens": getattr(usage, "prompt_cache_hit_tokens", None),
            "prompt_cache_miss_tokens": getattr(usage, "prompt_cache_miss_tokens", None),
            "attempts": attempt,
        }
        if content.strip():
            return result
    return result


async def reminder_position_probe(position: str) -> int:
    """`latest_reminder` 位置探针，返回 HTTP 状态码。

    `before_user`：紧挨本轮 user 消息之前（方案 §5.7 顺序 7.5），期望 200。
    `first`：放消息列表最前（v1.4 的错法），期望 400。
    """
    cfg = get_settings()
    client = make_deepseek_client(cfg)

    today = date.today()
    reminder = {
        "role": "latest_reminder",
        "content": f"{today.isoformat()},{WEEKDAYS[today.weekday()]},武汉,Web,中文",
    }
    system = {"role": "system", "content": "你是一个中文助手。"}
    history_user = {"role": "user", "content": "我喜欢香蕉。"}
    history_assistant = {"role": "assistant", "content": "好的，我记住了。"}
    current_user = {"role": "user", "content": "今天是星期几？"}

    if position == "before_user":
        messages = [system, history_user, history_assistant, reminder, current_user]
    elif position == "first":
        messages = [reminder, system, history_user, history_assistant, current_user]
    else:
        raise ValueError(f"unknown position: {position}")

    try:
        await client.chat.completions.create(
            model=cfg.deepseek_chat_model,
            messages=cast(Any, messages),
            max_tokens=64,
            extra_body={"thinking": {"type": "disabled"}},
        )
        return 200
    except openai.APIStatusError as exc:
        return exc.status_code


async def probe_deepseek() -> int:
    failures: list[str] = []

    print("=== 辅助调用（非思考 + JSON Output） ===")
    aux = await aux_json_call(AUX_PROMPT)
    print(f"  attempts            = {aux['attempts']}")
    print(f"  content 非空白      = {bool(aux['content'].strip())}")
    print(f"  JSON 解析           = {aux['data']}")
    print(f"  reasoning_tokens    = {aux['reasoning_tokens']}")
    print(f"  details 存在        = {aux['reasoning_details_present']}")
    print(f"  finish_reason       = {aux['finish_reason']}")
    print(
        f"  usage               = prompt={aux['prompt_tokens']} "
        f"completion={aux['completion_tokens']} "
        f"cache_hit={aux['prompt_cache_hit_tokens']} "
        f"cache_miss={aux['prompt_cache_miss_tokens']}"
    )

    if not aux["content"].strip():
        failures.append("content 为空白（JSON Output 兜底重试后仍空）")
    if aux["data"] is None:
        failures.append("content 无法解析为 JSON")
    if aux["reasoning_tokens"] != 0:
        failures.append(f"reasoning_tokens = {aux['reasoning_tokens']}，未关思考")
    if aux["finish_reason"] != "stop":
        failures.append(f"finish_reason = {aux['finish_reason']}，非 stop")

    print("\n=== latest_reminder 位置（S4） ===")
    statuses: dict[str, int] = {}
    for position in ("before_user", "first"):
        status = await reminder_position_probe(position)
        statuses[position] = status
        print(f"  position={position:11} -> HTTP {status}")

    if statuses["before_user"] != 200:
        failures.append(f"紧挨 user 消息之前返回 {statuses['before_user']}，期望 200")
    if statuses["first"] != 400:
        failures.append(f"放消息列表最前返回 {statuses['first']}，期望 400")

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


PROBES = {"deepseek": probe_deepseek}


def main() -> int:
    parser = argparse.ArgumentParser(description="外部依赖探针")
    parser.add_argument("--probe", required=True, choices=sorted(PROBES))
    args = parser.parse_args()
    return asyncio.run(PROBES[args.probe]())


if __name__ == "__main__":
    sys.exit(main())
