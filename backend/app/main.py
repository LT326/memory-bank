"""FastAPI 应用入口：聊天主链路（方案 §4、§6.1、§6.2）。

- 启动入口必须是 `python -m app.main`：`main()` 在 uvicorn 创建事件循环前调用
  `use_selector_event_loop()`（§C V21）；直接 `uvicorn app.main:app` 在 Windows
  上事件循环策略来不及生效。只监听 `APP_HOST`（默认 127.0.0.1，风险 12）。
- lifespan 持有共享客户端（§C V41）、后台常驻记忆 worker；关停时按序取消 worker、
  关闭客户端、关闭连接池。
- `POST /api/chat` 为 SSE：`session → recall → reasoning/content… → done`，失败发
  `error`（§C V54）；只有 `finish_reason == "stop"` 才写 assistant 消息并入队记忆任务
  （§C V62 / V25）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from datetime import datetime
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from psycopg.errors import UniqueViolation
from pydantic import BaseModel, field_validator

from app import events, prompt
from app.clients import (
    async_client_ctx,
    close_app_clients,
    make_app_clients,
    make_deepseek_client,
    set_shared_clients,
)
from app.config import Settings, get_settings
from app.db import close_pool, connection, transaction
from app.event_loop import use_selector_event_loop
from app.memory import episodic, jobs, pipeline, short_term

logger = logging.getLogger(__name__)

CHAT_MAX_TOKENS = 16384
MAX_TURN_INDEX_ATTEMPTS = 3
TITLE_MAX_CHARS = 30

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}

EVENTS_HEARTBEAT_SEC = 15.0

# T4.5 `/api/debug/last-turn` 的快照接缝；T4.5 会替换为完整快照存取
_last_prompt_result: prompt.PromptResult | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """应用生命周期：共享客户端 + 后台记忆 worker。"""
    cfg = get_settings()
    clients = make_app_clients(cfg)
    set_shared_clients(clients)
    app.state.clients = clients
    app.state.worker_task = asyncio.create_task(pipeline.run_worker())
    try:
        yield
    finally:
        task = getattr(app.state, "worker_task", None)
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        set_shared_clients(None)
        await close_app_clients(clients)
        await close_pool()


app = FastAPI(title="Memory Bank", lifespan=lifespan)


class ChatRequest(BaseModel):
    session_id: int | None = None
    message: str
    deep_thinking: bool | None = None

    @field_validator("message")
    @classmethod
    def _message_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message 不能为空")
        return value


def _sse(event: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n"


def _effective_thinking(requested: bool | None, cfg: Settings) -> bool:
    return requested if requested is not None else cfg.thinking_chat_default


def _usage_to_dict(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage
    model_dump = getattr(usage, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump()
        except Exception:  # noqa: BLE001 - usage 只做诊断字段
            dumped = None
        if isinstance(dumped, dict):
            return dumped
    result: dict[str, Any] = {}
    for key in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
    ):
        value = getattr(usage, key, None)
        if value is not None:
            result[key] = value
    return result or None


def _recall_payload(recall: episodic.Recall) -> dict[str, Any]:
    payload = asdict(recall)
    payload["paths"] = list(recall.paths)
    return payload


async def _create_session_row(title: str) -> int:
    async with connection() as conn, transaction(conn), conn.cursor() as cur:
        await cur.execute(
            "INSERT INTO sessions (title) VALUES (%s) RETURNING id",
            (title,),
        )
        row = await cur.fetchone()
    assert row is not None
    return int(row[0])


async def _session_exists(session_id: int) -> bool:
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT 1 FROM sessions WHERE id = %s", (session_id,))
        row = await cur.fetchone()
    return row is not None


async def _create_turn_row(session_id: int, message: str) -> tuple[int, int]:
    last_exc: Exception | None = None
    for _ in range(MAX_TURN_INDEX_ATTEMPTS):
        try:
            async with connection() as conn, transaction(conn), conn.cursor() as cur:
                await cur.execute(
                    "SELECT id FROM sessions WHERE id = %s", (session_id,)
                )
                if await cur.fetchone() is None:
                    raise HTTPException(status_code=404, detail="session not found")
                await cur.execute(
                    "SELECT COALESCE(MAX(turn_index), 0) + 1 FROM turns "
                    "WHERE session_id = %s",
                    (session_id,),
                )
                turn_index = int((await cur.fetchone())[0])
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index) VALUES (%s, %s) "
                    "RETURNING id",
                    (session_id, turn_index),
                )
                turn_id = int((await cur.fetchone())[0])
                await cur.execute(
                    "INSERT INTO messages (turn_id, role, content) "
                    "VALUES (%s, 'user', %s)",
                    (turn_id, message),
                )
                await cur.execute(
                    "UPDATE sessions SET updated_at = now() WHERE id = %s",
                    (session_id,),
                )
                return turn_id, turn_index
        except UniqueViolation as exc:
            last_exc = exc
            continue
    raise HTTPException(
        status_code=409, detail="turn_index conflict, please retry"
    ) from last_exc


async def _recent_turn_texts(session_id: int, current_turn_id: int) -> list[str]:
    grouped: dict[int, list[str]] = {}
    order: list[int] = []
    for message in await short_term.build_window(session_id):
        if message.turn_id == current_turn_id:
            continue
        if message.turn_id not in grouped:
            grouped[message.turn_id] = []
            order.append(message.turn_id)
        grouped[message.turn_id].append(f"{message.role}: {message.content}")
    return ["\n".join(grouped[turn_id]) for turn_id in order]


async def _save_assistant_and_enqueue(
    session_id: int,
    turn_id: int,
    content: str,
    reasoning_content: str | None,
) -> None:
    async with connection() as conn, transaction(conn), conn.cursor() as cur:
        await cur.execute(
            "SELECT id FROM messages WHERE turn_id = %s AND role = 'assistant' "
            "ORDER BY id DESC LIMIT 1",
            (turn_id,),
        )
        existing = await cur.fetchone()
        if existing is None:
            await cur.execute(
                "INSERT INTO messages (turn_id, role, content, reasoning_content) "
                "VALUES (%s, 'assistant', %s, %s)",
                (turn_id, content, reasoning_content),
            )
        else:
            await cur.execute(
                "UPDATE messages SET content = %s, reasoning_content = %s "
                "WHERE id = %s",
                (content, reasoning_content, int(existing[0])),
            )
        await cur.execute(
            "UPDATE sessions SET updated_at = now() WHERE id = %s",
            (session_id,),
        )
    await jobs.enqueue_turn_jobs(turn_id)
    await jobs.enqueue_due_cross_turn_jobs(session_id, trigger_turn_id=turn_id)


async def _chat_event_stream(
    cfg: Settings,
    payload: ChatRequest,
    session_id: int,
    turn_id: int,
    turn_index: int,
) -> AsyncIterator[str]:
    yield _sse(
        "session",
        {"session_id": session_id, "turn_id": turn_id, "turn_index": turn_index},
    )

    queries: list[str] = [payload.message]
    time_range: tuple[int, int] | None = None
    recalls: list[episodic.Recall] = []
    try:
        recent = await _recent_turn_texts(session_id, turn_id)
        rewritten = await episodic.rewrite_queries(payload.message, recent)
        if rewritten:
            queries = rewritten
    except Exception as exc:  # noqa: BLE001 - 辅助失败不打断聊天
        logger.warning("chat rewrite 降级：%s", type(exc).__name__)
    try:
        time_range = episodic.parse_time_window(
            payload.message, datetime.now().astimezone()
        )
    except Exception as exc:  # noqa: BLE001 - 解析失败按无时间条件处理
        logger.warning("chat 时间解析失败：%s", type(exc).__name__)
    try:
        recalls = await episodic.retrieve(queries, time_range=time_range, cfg=cfg)
    except Exception as exc:  # noqa: BLE001 - 检索失败降级为空召回
        logger.warning("chat 检索降级：%s", type(exc).__name__)
        recalls = []
    yield _sse(
        "recall",
        {
            "queries": list(queries),
            "time_range": list(time_range) if time_range is not None else None,
            "items": [_recall_payload(recall) for recall in recalls],
        },
    )

    try:
        global _last_prompt_result
        prompt_result = await prompt.build_prompt(
            session_id, turn_id, payload.message, recalls=recalls
        )
        _last_prompt_result = prompt_result
        messages = prompt_result.messages
    except Exception as exc:  # noqa: BLE001
        logger.warning("chat prompt 组装失败 turn=%s: %s", turn_id, type(exc).__name__)
        yield _sse(
            "error",
            {"code": "persistence_error", "message": "本轮 Prompt 组装失败"},
        )
        return

    deep_thinking = _effective_thinking(payload.deep_thinking, cfg)
    kwargs: dict[str, Any] = {
        "model": cfg.deepseek_chat_model,
        "messages": messages,
        "stream": True,
        "max_tokens": CHAT_MAX_TOKENS,
    }
    if not deep_thinking:
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

    started = time.monotonic()
    reasoning_started: float | None = None
    reasoning_ended: float | None = None
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None

    try:
        async with async_client_ctx(
            cfg, None, "deepseek", make_deepseek_client
        ) as client:
            stream = await client.chat.completions.create(**kwargs)
            async for chunk in stream:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = _usage_to_dict(chunk_usage)
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                choice = choices[0]
                chunk_finish = getattr(choice, "finish_reason", None)
                if chunk_finish:
                    finish_reason = chunk_finish
                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue
                reasoning_delta = getattr(delta, "reasoning_content", None)
                if reasoning_delta:
                    now_mono = time.monotonic()
                    if reasoning_started is None:
                        reasoning_started = now_mono
                    reasoning_ended = now_mono
                    reasoning_parts.append(reasoning_delta)
                    yield _sse("reasoning", {"delta": reasoning_delta})
                content_delta = getattr(delta, "content", None)
                if content_delta:
                    content_parts.append(content_delta)
                    yield _sse("content", {"delta": content_delta})
    except asyncio.CancelledError:
        logger.info("chat 客户端断开 turn=%s", turn_id)
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("chat 上游失败 turn=%s: %s", turn_id, type(exc).__name__)
        yield _sse(
            "error",
            {"code": "upstream_error", "message": "上游生成失败"},
        )
        return

    elapsed_ms = int((time.monotonic() - started) * 1000)
    if reasoning_started is not None and reasoning_ended is not None:
        reasoning_ms = max(0, int((reasoning_ended - reasoning_started) * 1000))
    else:
        reasoning_ms = 0

    if finish_reason != "stop":
        logger.warning(
            "chat 非正常结束 turn=%s finish_reason=%s", turn_id, finish_reason
        )
        yield _sse(
            "error",
            {
                "code": f"finish_reason_{finish_reason or 'missing'}",
                "message": "生成未正常结束",
            },
        )
        return

    content = "".join(content_parts)
    reasoning_content = "".join(reasoning_parts) or None
    try:
        await _save_assistant_and_enqueue(
            session_id, turn_id, content, reasoning_content
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("chat 落库失败 turn=%s: %s", turn_id, type(exc).__name__)
        yield _sse(
            "error",
            {"code": "persistence_error", "message": "本轮保存失败"},
        )
        return

    yield _sse(
        "done",
        {
            "session_id": session_id,
            "turn_id": turn_id,
            "turn_index": turn_index,
            "finish_reason": finish_reason,
            "reasoning_ms": reasoning_ms,
            "elapsed_ms": elapsed_ms,
            "usage": usage,
        },
    )


@app.post("/api/chat")
async def chat(payload: ChatRequest) -> StreamingResponse:
    """聊天流式接口：同步落原文 → 检索 → 生成 → 落 assistant → 入队记忆任务。"""
    cfg = get_settings()
    if payload.session_id is None:
        session_id = await _create_session_row(
            payload.message.strip()[:TITLE_MAX_CHARS]
        )
    else:
        session_id = payload.session_id
        if not await _session_exists(session_id):
            raise HTTPException(status_code=404, detail="session not found")
    turn_id, turn_index = await _create_turn_row(session_id, payload.message)
    return StreamingResponse(
        _chat_event_stream(cfg, payload, session_id, turn_id, turn_index),
        media_type="text/event-stream; charset=utf-8",
        headers=SSE_HEADERS,
    )


@app.get("/api/memory/events")
async def memory_events(request: Request) -> StreamingResponse:
    """记忆更新事件 SSE：握手 `ready` → 推送 `memory_updated`（无回放）。"""
    queue = events.subscribe()

    async def stream() -> AsyncIterator[str]:
        try:
            yield events.format_sse("ready", {})
            while True:
                if await request.is_disconnected():
                    break
                try:
                    message = await asyncio.wait_for(
                        queue.get(), timeout=EVENTS_HEARTBEAT_SEC
                    )
                except TimeoutError:
                    yield ": ping\n\n"
                    continue
                yield events.format_sse(message["event"], message["payload"])
        finally:
            events.unsubscribe(queue)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream; charset=utf-8",
        headers=SSE_HEADERS,
    )


def main() -> None:
    use_selector_event_loop()
    cfg = get_settings()
    uvicorn.run(
        "app.main:app",
        host=cfg.app_host,
        port=cfg.app_port,
        loop="app.event_loop:selector_loop_factory",
    )


if __name__ == "__main__":
    main()
