"""FastAPI 应用入口：聊天主链路（方案 §4、§6.1、§6.2）。

- 启动入口必须是 `python -m app.main`：`main()` 在 uvicorn 创建事件循环前调用
  `use_selector_event_loop()`（§C V21）；直接 `uvicorn app.main:app` 在 Windows
  上事件循环策略来不及生效。只监听 `APP_HOST`（默认 127.0.0.1，风险 12）。
- lifespan 持有共享客户端（§C V41）、后台常驻记忆 worker、启动自动备份后台任务（§C V76）；
  关停时按序取消任务、关闭客户端、关闭连接池。
- `POST /api/chat` 为 SSE：`session → recall → reasoning/content… → done`，失败发
  `error`（§C V54）；只有 `finish_reason == "stop"` 才写 assistant 消息并入队记忆任务
  （§C V62 / V25）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from datetime import datetime
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from psycopg.errors import UniqueViolation
from pydantic import BaseModel, StrictBool, field_validator

from app import events, predicates, prompt, usage_meter
from app.clients import (
    async_client_ctx,
    close_app_clients,
    get_shared_clients,
    make_app_clients,
    make_dashscope_client,
    make_deepseek_client,
    make_milvus_client,
    set_shared_clients,
)
from app.config import Settings, get_settings
from app.db import close_pool, connection, transaction
from app.event_loop import use_selector_event_loop
from app.memory import episodic, jobs, pipeline, profile, short_term

logger = logging.getLogger(__name__)

CHAT_MAX_TOKENS = 16384
MAX_TURN_INDEX_ATTEMPTS = 3
TITLE_MAX_CHARS = 30

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}

EVENTS_HEARTBEAT_SEC = 15.0
HEALTH_CHECK_TIMEOUT_SEC = 3.0
_SECRET_TOKEN_RE = re.compile(r"sk-[A-Za-z0-9_\-]+")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """应用生命周期：共享客户端 + 后台记忆 worker + 启动自动备份。"""
    cfg = get_settings()
    clients = make_app_clients(cfg)
    set_shared_clients(clients)
    app.state.clients = clients
    app.state.worker_task = asyncio.create_task(pipeline.run_worker())
    app.state.backup_task = asyncio.create_task(_run_startup_backup(cfg))
    try:
        yield
    finally:
        for task_name in ("backup_task", "worker_task"):
            task = getattr(app.state, task_name, None)
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        set_shared_clients(None)
        await close_app_clients(clients)
        await close_pool()


async def _run_startup_backup(cfg: Settings) -> None:
    """启动自动备份（V76）：后台任务，异常只告警，不影响服务启动。"""
    from scripts import backup as backup_module

    try:
        report = await backup_module.run_backup(cfg=cfg, trigger="startup")
        logger.info(
            "startup backup: created=%d deleted=%d",
            len(report.created_files),
            len(report.deleted_files),
        )
    except Exception as exc:  # noqa: BLE001 - 自动备份失败不能拖垮服务
        logger.warning("startup backup failed: %s", type(exc).__name__)


# 创建 FastAPI 应用对象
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


class SessionCreateRequest(BaseModel):
    title: str | None = None

    @field_validator("title")
    @classmethod
    def _title_trim(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if len(trimmed) > 200:
            raise ValueError("title 不能超过 200 字")
        return trimmed or None


class PersonaPayload(BaseModel):
    name: str
    personality: str
    style: str
    relationship: str
    deep_thinking: StrictBool

    @field_validator("name")
    @classmethod
    def _name_valid(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("name 不能为空")
        if len(trimmed) > prompt.PERSONA_NAME_MAX:
            raise ValueError(f"name 不能超过 {prompt.PERSONA_NAME_MAX} 字")
        return trimmed

    @field_validator("personality", "style", "relationship")
    @classmethod
    def _text_valid(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("字段不能为空")
        if len(trimmed) > prompt.PERSONA_FIELD_MAX:
            raise ValueError(f"字段不能超过 {prompt.PERSONA_FIELD_MAX} 字")
        return trimmed


_FACT_COLUMNS = (
    "id, subject, predicate, object, status, retracted_at, supersedes_id, "
    "evidence_turn_id, evidence_quote, created_at, updated_at, "
    "last_confirmed_at, confirm_count, last_recalled_at, recall_count"
)


def _fact_payload(row: tuple) -> dict[str, Any]:
    subject, predicate, obj = row[1], row[2], row[3]
    try:
        text = predicates.render_fact(subject, predicate, obj)
    except ValueError:
        text = f"{subject} {predicate} {obj}"
    return {
        "id": int(row[0]),
        "subject": subject,
        "predicate": predicate,
        "object": obj,
        "text": text,
        "status": row[4],
        "retracted_at": row[5],
        "supersedes_id": int(row[6]) if row[6] is not None else None,
        "evidence_turn_id": int(row[7]),
        "evidence_quote": row[8],
        "created_at": row[9],
        "updated_at": row[10],
        "last_confirmed_at": row[11],
        "confirm_count": int(row[12]),
        "last_recalled_at": row[13],
        "recall_count": int(row[14]),
    }


def _sse(event: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n"


def _effective_thinking(requested: bool | None, default: bool) -> bool:
    return requested if requested is not None else default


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
    recall_items = [_recall_payload(recall) for recall in recalls]
    yield _sse(
        "recall",
        {
            "queries": list(queries),
            "time_range": list(time_range) if time_range is not None else None,
            "items": recall_items,
        },
    )

    try:
        persona = await prompt.load_persona()
        prompt_result = await prompt.build_prompt(
            session_id,
            turn_id,
            payload.message,
            recalls=recalls,
            persona_text=prompt.render_persona(persona),
        )
        messages = prompt_result.messages
    except Exception as exc:  # noqa: BLE001
        logger.warning("chat prompt 组装失败 turn=%s: %s", turn_id, type(exc).__name__)
        yield _sse(
            "error",
            {"code": "persistence_error", "message": "本轮 Prompt 组装失败"},
        )
        return

    deep_thinking = _effective_thinking(payload.deep_thinking, persona.deep_thinking)
    snapshot: dict[str, Any] = {
        "session_id": session_id,
        "turn_id": turn_id,
        "turn_index": turn_index,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": cfg.deepseek_chat_model,
        "deep_thinking": deep_thinking,
        "queries": list(queries),
        "time_range": list(time_range) if time_range is not None else None,
        "messages": messages,
        "sections": dict(prompt_result.sections),
        "date_reminder": prompt_result.date_reminder,
        "recalls": recall_items,
        "dropped_recall_pks": list(prompt_result.dropped_recall_pks),
        "reasoning_ms": None,
        "elapsed_ms": None,
        "finish_reason": None,
        "usage": None,
    }
    prompt.remember_last_prompt(snapshot)
    kwargs: dict[str, Any] = {
        "model": cfg.deepseek_chat_model,
        "messages": messages,
        "stream": True,
        "max_tokens": CHAT_MAX_TOKENS,
    }
    if not deep_thinking:
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    if os.environ.get("EVAL_USAGE_LOG_PATH"):
        kwargs["stream_options"] = {"include_usage": True}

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

    if usage is not None:
        usage_meter.record_usage("chat_main", cfg.deepseek_chat_model, usage)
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

    snapshot.update(
        {
            "reasoning_ms": reasoning_ms,
            "elapsed_ms": elapsed_ms,
            "finish_reason": finish_reason,
            "usage": usage,
        }
    )
    prompt.remember_last_prompt(snapshot)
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


@app.get("/api/sessions")
async def list_sessions() -> dict[str, Any]:
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT id, title, created_at, updated_at FROM sessions "
            "ORDER BY updated_at DESC, id DESC"
        )
        rows = await cur.fetchall()
    return {
        "items": [
            {
                "id": int(row[0]),
                "title": row[1],
                "created_at": row[2],
                "updated_at": row[3],
            }
            for row in rows
        ]
    }


@app.post("/api/sessions")
async def create_session(payload: SessionCreateRequest) -> dict[str, Any]:
    async with connection() as conn, transaction(conn), conn.cursor() as cur:
        await cur.execute(
            "INSERT INTO sessions (title) VALUES (%s) "
            "RETURNING id, title, created_at, updated_at",
            (payload.title,),
        )
        row = await cur.fetchone()
    assert row is not None
    return {
        "id": int(row[0]),
        "title": row[1],
        "created_at": row[2],
        "updated_at": row[3],
    }


@app.get("/api/history/{session_id}")
async def get_history(session_id: int) -> dict[str, Any]:
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT 1 FROM sessions WHERE id = %s", (session_id,))
        if await cur.fetchone() is None:
            raise HTTPException(status_code=404, detail="session not found")
        await cur.execute(
            "SELECT id, turn_index, created_at FROM turns "
            "WHERE session_id = %s ORDER BY turn_index ASC, id ASC",
            (session_id,),
        )
        turn_rows = await cur.fetchall()
        await cur.execute(
            "SELECT m.turn_id, m.id, m.role, m.content, m.reasoning_content, "
            "m.created_at FROM messages m JOIN turns t ON t.id = m.turn_id "
            "WHERE t.session_id = %s ORDER BY t.turn_index ASC, m.id ASC",
            (session_id,),
        )
        message_rows = await cur.fetchall()
    messages_by_turn: dict[int, list[dict[str, Any]]] = {}
    for row in message_rows:
        messages_by_turn.setdefault(int(row[0]), []).append(
            {
                "id": int(row[1]),
                "role": row[2],
                "content": row[3],
                "reasoning_content": row[4],
                "created_at": row[5],
            }
        )
    return {
        "session_id": session_id,
        "turns": [
            {
                "id": int(row[0]),
                "turn_index": int(row[1]),
                "created_at": row[2],
                "messages": messages_by_turn.get(int(row[0]), []),
            }
            for row in turn_rows
        ],
    }


@app.get("/api/memory/profile")
async def list_profile_facts(
    status: str | None = Query(default=None),
) -> dict[str, Any]:
    if status is not None and status not in ("active", "superseded", "retracted"):
        raise HTTPException(status_code=422, detail="invalid status")
    sql = f"SELECT {_FACT_COLUMNS} FROM facts"
    params: list[Any] = []
    if status is not None:
        sql += " WHERE status = %s"
        params.append(status)
    sql += " ORDER BY (status = 'active') DESC, updated_at DESC, id DESC"
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(sql, params)
        rows = await cur.fetchall()
    return {"items": [_fact_payload(row) for row in rows]}


@app.delete("/api/memory/profile/{fact_id}")
async def manual_soft_delete(fact_id: int) -> dict[str, Any]:
    """手动软删除：facts 置 retracted + stale 传播同事务；提交后清理 Milvus 并发事件。"""
    async with connection() as conn, transaction(conn), conn.cursor() as cur:
        await cur.execute(
            f"SELECT {_FACT_COLUMNS} FROM facts WHERE id = %s FOR UPDATE",
            (fact_id,),
        )
        row = await cur.fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="fact not found")
        if row[4] != "active":
            raise HTTPException(status_code=409, detail="fact not active")
        await cur.execute(
            "UPDATE facts SET status = 'retracted', retracted_at = now(), "
            f"updated_at = now() WHERE id = %s RETURNING {_FACT_COLUMNS}",
            (fact_id,),
        )
        updated_row = await cur.fetchone()
        assert updated_row is not None
        payload = _fact_payload(updated_row)
        evidence_turn_id = int(payload["evidence_turn_id"])
        await cur.execute(
            "SELECT session_id FROM turns WHERE id = %s", (evidence_turn_id,)
        )
        turn_row = await cur.fetchone()
        session_id = int(turn_row[0]) if turn_row is not None else None
        await jobs.propagate_stale_in_tx(conn, fact_id)
        summary_version: int | None = None
        if session_id is not None:
            await cur.execute(
                "SELECT max(version) FROM summaries WHERE session_id = %s",
                (session_id,),
            )
            summary_row = await cur.fetchone()
            summary_version = (
                int(summary_row[0])
                if summary_row is not None and summary_row[0] is not None
                else None
            )
    try:
        await profile.index_facts([fact_id])
    except Exception as exc:  # noqa: BLE001 - Milvus 清理失败只记日志，召回侧仍按 status 丢弃
        logger.warning(
            "手动软删除 Milvus 清理失败 fact=%s: %s", fact_id, type(exc).__name__
        )
    events.publish(
        "memory_updated",
        {
            "turn_id": evidence_turn_id,
            "status": "done",
            "added": 0,
            "updated": 0,
            "retracted": 1,
            "summary_version": summary_version,
        },
    )
    return payload


@app.get("/api/memory/short-term")
async def get_short_term(session_id: int = Query(...)) -> dict[str, Any]:
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT 1 FROM sessions WHERE id = %s", (session_id,))
        if await cur.fetchone() is None:
            raise HTTPException(status_code=404, detail="session not found")
        await cur.execute(
            "SELECT version, range_start, range_end, topic, open_items, tone, "
            "stale, stale_reason, created_at FROM summaries "
            "WHERE session_id = %s ORDER BY version DESC LIMIT 1",
            (session_id,),
        )
        summary_row = await cur.fetchone()
    window = await short_term.build_window(session_id)
    summary = (
        {
            "version": int(summary_row[0]),
            "range_start": int(summary_row[1]),
            "range_end": int(summary_row[2]),
            "topic": summary_row[3],
            "open_items": summary_row[4],
            "tone": summary_row[5],
            "stale": bool(summary_row[6]),
            "stale_reason": summary_row[7],
            "created_at": summary_row[8],
        }
        if summary_row is not None
        else None
    )
    return {
        "session_id": session_id,
        "window": [
            {
                "turn_id": message.turn_id,
                "turn_index": message.turn_index,
                "role": message.role,
                "content": message.content,
            }
            for message in window
        ],
        "summary": summary,
        "summary_version": summary["version"] if summary is not None else None,
    }


@app.get("/api/memory/reflection")
async def get_reflection(session_id: int = Query(...)) -> dict[str, Any]:
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT 1 FROM sessions WHERE id = %s", (session_id,))
        if await cur.fetchone() is None:
            raise HTTPException(status_code=404, detail="session not found")
        await cur.execute(
            "SELECT id, version, range_start, range_end, content, stale, "
            "stale_reason, created_at FROM reflections WHERE session_id = %s "
            "ORDER BY version DESC",
            (session_id,),
        )
        rows = await cur.fetchall()
    versions = [
        {
            "id": int(row[0]),
            "version": int(row[1]),
            "range_start": int(row[2]),
            "range_end": int(row[3]),
            "content": row[4],
            "stale": bool(row[5]),
            "stale_reason": row[6],
            "created_at": row[7],
        }
        for row in rows
    ]
    return {
        "session_id": session_id,
        "latest": versions[0] if versions else None,
        "versions": versions,
    }


@app.get("/api/memory/search")
async def search_memory(q: str = Query(...)) -> dict[str, Any]:
    query = q.strip()
    if not query:
        raise HTTPException(status_code=422, detail="q 不能为空")
    cfg = get_settings()
    try:
        time_range = episodic.parse_time_window(query, datetime.now().astimezone())
        result = await episodic.debug_search(query, time_range=time_range, cfg=cfg)
    except Exception as exc:
        logger.warning("search 失败：%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="search unavailable") from exc
    return {"query": query, **result}


@app.get("/api/memory/jobs")
async def list_jobs(
    session_id: int | None = Query(default=None),
    turn_id: int | None = Query(default=None),
    status: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    if status is not None and status not in jobs.JOB_STATUSES:
        raise HTTPException(status_code=422, detail="invalid status")
    clauses: list[str] = []
    params: list[Any] = []
    if session_id is not None:
        clauses.append("session_id = %s")
        params.append(session_id)
    if turn_id is not None:
        clauses.append("turn_id = %s")
        params.append(turn_id)
    if status is not None:
        clauses.append("status = %s")
        params.append(status)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = (
        "SELECT id, task_type, session_id, turn_id, stage, range_start, "
        "range_end, trigger_turn_id, status, attempts, error, heartbeat_at, "
        f"created_at, updated_at FROM memory_jobs{where} "
        "ORDER BY id DESC LIMIT %s"
    )
    params.append(limit)
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(sql, params)
        rows = await cur.fetchall()
    return {
        "items": [
            {
                "id": int(row[0]),
                "task_type": row[1],
                "session_id": int(row[2]),
                "turn_id": int(row[3]) if row[3] is not None else None,
                "stage": row[4],
                "range_start": int(row[5]) if row[5] is not None else None,
                "range_end": int(row[6]) if row[6] is not None else None,
                "trigger_turn_id": int(row[7]) if row[7] is not None else None,
                "status": row[8],
                "attempts": int(row[9]),
                "error": row[10],
                "heartbeat_at": row[11],
                "created_at": row[12],
                "updated_at": row[13],
            }
            for row in rows
        ]
    }


@app.post("/api/memory/retry/{turn_id}")
async def retry_turn(turn_id: int) -> dict[str, Any]:
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT 1 FROM turns WHERE id = %s", (turn_id,))
        if await cur.fetchone() is None:
            raise HTTPException(status_code=404, detail="turn not found")
        await cur.execute(
            "SELECT stage, status FROM memory_jobs "
            "WHERE task_type = 'turn' AND turn_id = %s ORDER BY id",
            (turn_id,),
        )
        before = [(row[0], row[1]) for row in await cur.fetchall()]
    if not before:
        raise HTTPException(status_code=404, detail="turn has no jobs")
    try:
        await jobs.enqueue_turn_jobs(turn_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="turn not found") from exc
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT stage, status FROM memory_jobs "
            "WHERE task_type = 'turn' AND turn_id = %s ORDER BY id",
            (turn_id,),
        )
        after = {row[0]: row[1] for row in await cur.fetchall()}
    requeued = [
        stage
        for stage, status in before
        if status != "pending" and after.get(stage) == "pending"
    ]
    return {"turn_id": turn_id, "requeued": requeued}


def _persona_payload(persona: prompt.Persona) -> dict[str, Any]:
    return {
        "name": persona.name,
        "personality": persona.personality,
        "style": persona.style,
        "relationship": persona.relationship,
        "deep_thinking": persona.deep_thinking,
    }


@app.get("/api/persona")
async def get_persona() -> dict[str, Any]:
    return _persona_payload(await prompt.load_persona())


@app.put("/api/persona")
async def put_persona(payload: PersonaPayload) -> dict[str, Any]:
    try:
        saved = await prompt.save_persona(
            prompt.Persona(
                name=payload.name,
                personality=payload.personality,
                style=payload.style,
                relationship=payload.relationship,
                deep_thinking=bool(payload.deep_thinking),
            )
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _persona_payload(saved)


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


def _sanitize_health_error(exc: Exception) -> str:
    raw = str(exc).strip()
    first = raw.splitlines()[0] if raw else ""
    cleaned = _SECRET_TOKEN_RE.sub("sk-***", first)
    cleaned = re.sub(r"Bearer\s+\S+", "Bearer ***", cleaned)
    text = f"{type(exc).__name__}: {cleaned}" if cleaned else type(exc).__name__
    return text[:200]


async def _check_postgres(cfg: Settings) -> None:
    del cfg
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT 1")
        await cur.fetchone()


async def _check_milvus(cfg: Settings) -> None:
    shared = get_shared_clients()
    if shared is not None:
        shared.milvus.has_collection(cfg.milvus_collection)
        return
    client = make_milvus_client(cfg)
    try:
        client.has_collection(cfg.milvus_collection)
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


async def _check_deepseek(cfg: Settings) -> None:
    async with async_client_ctx(cfg, None, "deepseek", make_deepseek_client) as client:
        await client.models.list()


async def _check_dashscope(cfg: Settings) -> None:
    async with async_client_ctx(
        cfg, None, "dashscope", make_dashscope_client
    ) as client:
        response = await client.embeddings.create(
            model=cfg.embedding_model,
            input=["ping"],
            dimensions=cfg.embedding_dim,
        )
        if not getattr(response, "data", None):
            raise RuntimeError("empty embedding response")


async def check_health() -> dict[str, Any]:
    cfg = get_settings()
    specs: tuple[tuple[str, Any], ...] = (
        ("postgres", _check_postgres),
        ("milvus", _check_milvus),
        ("deepseek", _check_deepseek),
        ("dashscope", _check_dashscope),
    )

    async def run_check(name: str, func: Any) -> tuple[str, dict[str, Any]]:
        started = time.monotonic()
        try:
            await asyncio.wait_for(func(cfg), timeout=HEALTH_CHECK_TIMEOUT_SEC)
        except Exception as exc:  # noqa: BLE001 - 单项失败记入 checks
            return name, {
                "ok": False,
                "latency_ms": int((time.monotonic() - started) * 1000),
                "error": _sanitize_health_error(exc),
            }
        return name, {
            "ok": True,
            "latency_ms": int((time.monotonic() - started) * 1000),
        }

    results = await asyncio.gather(*(run_check(name, func) for name, func in specs))
    checks = dict(results)
    status = "ok" if all(item["ok"] for item in checks.values()) else "degraded"
    return {"status": status, "checks": checks}


@app.get("/api/debug/last-turn")
async def get_last_turn() -> dict[str, Any]:
    snapshot = prompt.get_last_prompt()
    if snapshot is None:
        raise HTTPException(status_code=404, detail="no turn yet")
    return snapshot


@app.get("/api/health")
async def health() -> dict[str, Any]:
    try:
        return await check_health()
    except Exception as exc:  # noqa: BLE001 - health 自身永不 500
        logger.warning("health 检查异常：%s", type(exc).__name__)
        return {"status": "degraded", "checks": {}}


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
