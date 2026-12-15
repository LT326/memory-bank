"""外部依赖探针（方案 §6.2 / §5.7 / §5.6）。

验收命令（工作目录 backend）：
  uv run python scripts/smoke_test.py --probe deepseek
  uv run python scripts/smoke_test.py --probe embedding
  uv run python scripts/smoke_test.py --probe pg
任一断言失败 → 退出码 1，实际输出记入 `docs/spike-results.md` 对应节。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time as time_module
from datetime import UTC, date, datetime, time, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx2
import openai
from psycopg import AsyncConnection
from psycopg.errors import CheckViolation, UniqueViolation
from psycopg.pq import TransactionStatus
from psycopg_pool import AsyncConnectionPool

from app import predicates, prompt
from app.clients import make_dashscope_client, make_deepseek_client, make_milvus_client
from app.config import get_settings
from app.db import (
    acquire_worker_lock,
    close_pool,
    connection,
    get_pool,
    release_worker_lock,
    transaction,
)
from app.embedding import embed_texts
from app.event_loop import use_selector_event_loop
from app.memory import episodic, jobs, pipeline, profile, reflection, short_term
from app.predicates import render_fact
from app.text_norm import build_text_raw

WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")

# §6.2.4：JSON Output 要求 prompt 里出现 json 字样并给出格式样例
AUX_PROMPT = (
    "你在做检索式改写。只输出 json，不要解释。格式样例："
    '{"queries": ["检索式一", "检索式二"]}\n'
    "用户消息：我昨天说的那个电影好看吗"
)

# §6.2.4：content 只剩空格时必须重试，不能当成功
MAX_ATTEMPTS = 3

# 11 行样本：验证 10 行分片（10 + 1）
EMBED_SAMPLE_LINES = [
    "我昨天在京东买了一个机械键盘，手感很好",
    "我的订单号是 SKU-20261208-A7，麻烦帮我查一下物流",
    "我最近在玩 Balatro，真的很上头",
    "今天中午吃的牛肉面有点咸",
    "我妹妹在武汉读大学",
    "我对花生过敏，千万别放",
    "我最喜欢的电影是星际穿越",
    "下周三下午三点有季度评审会",
    "我养了一只叫团子的橘猫",
    "上周去了趟杭州，西湖人很多",
    "我习惯每天早上六点半起床",
]

# 探针专用 advisory lock key，避开业务键
PG_LOCK_KEY = 20261211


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
            "prompt_cache_miss_tokens": getattr(
                usage, "prompt_cache_miss_tokens", None
            ),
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


def chunk_texts(texts: list[str], size: int = 10) -> list[list[str]]:
    """按百炼单次上限分片（§6.2 百炼第 2 条：单次最多 10 行）。"""
    return [texts[start : start + size] for start in range(0, len(texts), size)]


async def embed(texts: list[str]) -> list[list[float]]:
    """向量化一批文本，维度显式跟随 `EMBEDDING_DIM`（风险 6：写入与查询必须同维度）。"""
    cfg = get_settings()
    client = make_dashscope_client(cfg)
    response = await client.embeddings.create(
        model=cfg.embedding_model,
        input=texts,
        dimensions=cfg.embedding_dim,
    )
    ordered = sorted(response.data, key=lambda item: item.index)
    if len(ordered) != len(texts):
        raise ValueError(f"返回 {len(ordered)} 条向量，输入 {len(texts)} 行")
    return [item.embedding for item in ordered]


async def probe_embedding() -> int:
    cfg = get_settings()
    failures: list[str] = []

    print("=== 单条 embedding ===")
    vectors = await embed([EMBED_SAMPLE_LINES[0]])
    dim = len(vectors[0])
    print(f"  dim={dim}")
    if dim != cfg.embedding_dim:
        failures.append(f"单条维度 {dim} != {cfg.embedding_dim}")

    print("\n=== 11 行按 10 行分片 ===")
    batches = chunk_texts(EMBED_SAMPLE_LINES, size=cfg.embedding_batch_size)
    print(f"  批数={len(batches)} 各批行数={[len(batch) for batch in batches]}")
    if [len(batch) for batch in batches] != [10, 1]:
        failures.append(f"分片结果 {[len(b) for b in batches]}，期望 [10, 1]")

    print("\n=== 逐批请求 ===")
    for index, batch in enumerate(batches, start=1):
        batch_vectors = await embed(batch)
        dims = {len(vector) for vector in batch_vectors}
        print(
            f"  批 {index}: 行数={len(batch)} 返回={len(batch_vectors)} dims={sorted(dims)}"
        )
        if len(batch_vectors) != len(batch):
            failures.append(
                f"批 {index} 返回 {len(batch_vectors)} 条，输入 {len(batch)} 行"
            )
        if dims != {cfg.embedding_dim}:
            failures.append(
                f"批 {index} 维度 {sorted(dims)}，期望全为 {cfg.embedding_dim}"
            )

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def _try_lock(conn: AsyncConnection, key: int) -> bool:
    async with conn.cursor() as cur:
        await cur.execute("SELECT pg_try_advisory_lock(%s)", (key,))
        row = await cur.fetchone()
    return bool(row and row[0])


async def _unlock_all(conn: AsyncConnection) -> None:
    async with conn.cursor() as cur:
        await cur.execute("SELECT pg_advisory_unlock_all()")


async def _drain_and_unlock(pool: AsyncConnectionPool, size: int) -> int:
    """借出池里全部连接并逐条 unlock_all，避免探针留下泄漏的 session 级锁。"""
    conns = [await pool.getconn() for _ in range(size)]
    for conn in conns:
        await _unlock_all(conn)
    for conn in conns:
        await pool.putconn(conn)
    return len(conns)


async def probe_pg() -> int:
    cfg = get_settings()
    pool = await get_pool()
    failures: list[str] = []

    print("=== 连接与版本 ===")
    conn = await pool.getconn()
    async with conn.cursor() as cur:
        await cur.execute("SELECT version()")
        row = await cur.fetchone()
    version = row[0] if row else ""
    await pool.putconn(conn)
    print(f"  version = {version}")
    if "PostgreSQL 16" not in version:
        failures.append(f"version 不含 PostgreSQL 16：{version}")

    print("\n=== worker 独占锁（db.py 生产路径） ===")
    worker_conn = await acquire_worker_lock(PG_LOCK_KEY)
    print("  acquire_worker_lock = 成功（pg_try_advisory_lock 返回 True）")
    other = await pool.getconn()
    other_locked = await _try_lock(other, PG_LOCK_KEY)
    await pool.putconn(other)
    print(f"  持锁期间另一条连接取锁 = {other_locked}（期望 False）")
    if other_locked:
        failures.append("worker 持锁期间另一条连接也拿到了锁")
    await release_worker_lock(worker_conn)
    print("  release_worker_lock = 已解锁并关闭连接")
    verify = await pool.getconn()
    reacquired = await _try_lock(verify, PG_LOCK_KEY)
    await _unlock_all(verify)
    await pool.putconn(verify)
    print(f"  释放后再次取锁 = {reacquired}（期望 True）")
    if not reacquired:
        failures.append("release_worker_lock 之后锁仍被占用")

    print("\n=== 反模式实测：持锁连接还池后再取锁 ===")
    holder = await pool.getconn()
    observer = await pool.getconn()
    first = await _try_lock(holder, PG_LOCK_KEY)
    print(f"  首次 pg_try_advisory_lock = {first}")
    if not first:
        failures.append("首次 pg_try_advisory_lock 未返回 True")
    reentrant = await _try_lock(holder, PG_LOCK_KEY)
    print(f"  同一条连接重复取锁 = {reentrant}（session 级锁可重入）")
    await pool.putconn(holder)
    again = await _try_lock(observer, PG_LOCK_KEY)
    print(f"  还池后另一条连接取锁 = {again}")
    await _unlock_all(observer)
    await pool.putconn(observer)
    drained = await _drain_and_unlock(pool, cfg.pg_pool_max)
    print(f"  cleanup：已对 {drained} 条池连接执行 pg_advisory_unlock_all")

    print("\n=== connection() 短连接 ===")
    async with connection() as route_conn, route_conn.cursor() as cur:
        await cur.execute("SELECT 1")
        first_select = (await cur.fetchone())[0]
    async with connection() as route_conn, route_conn.cursor() as cur:
        await cur.execute("SELECT 2")
        second_select = (await cur.fetchone())[0]
    print(
        f"  借出/归还各一次：SELECT 1 = {first_select}；归还后再次借用：SELECT 2 = {second_select}"
    )
    if first_select != 1 or second_select != 2:
        failures.append("connection() 借出/归还或归还后池可用性异常")

    print("\n=== transaction() 语义 ===")
    async with connection() as tx_conn:
        before = TransactionStatus(tx_conn.pgconn.transaction_status).name
        async with transaction(tx_conn) as scoped:
            inside = TransactionStatus(scoped.pgconn.transaction_status).name
            async with scoped.cursor() as cur:
                await cur.execute(
                    "INSERT INTO sessions (title) VALUES (%s)", ("tx commit",)
                )
        after = TransactionStatus(tx_conn.pgconn.transaction_status).name
        async with tx_conn.cursor() as cur:
            await cur.execute(
                "SELECT count(*) FROM sessions WHERE title = %s", ("tx commit",)
            )
            committed = (await cur.fetchone())[0]
        try:
            async with transaction(tx_conn) as scoped:
                async with scoped.cursor() as cur:
                    await cur.execute(
                        "INSERT INTO sessions (title) VALUES (%s)", ("tx rollback",)
                    )
                raise RuntimeError("force rollback")
        except RuntimeError:
            pass
        async with tx_conn.cursor() as cur:
            await cur.execute(
                "SELECT count(*) FROM sessions WHERE title = %s", ("tx rollback",)
            )
            rolled_back = (await cur.fetchone())[0]
            await cur.execute(
                "DELETE FROM sessions WHERE title IN ('tx commit', 'tx rollback')"
            )
    print(f"  事务前 / 事务中 / 事务后 status = {before} / {inside} / {after}")
    print(f"  提交后可见行数 = {committed}；异常回滚后可见行数 = {rolled_back}")
    if (before, inside, after) != ("IDLE", "INTRANS", "IDLE"):
        failures.append("transaction() 不是显式 BEGIN/COMMIT（疑似退化成 savepoint）")
    if committed != 1 or rolled_back != 0:
        failures.append("transaction() 的提交 / 回滚语义不对")

    print("\n=== worker 持锁时池仍可借出 max-1 条 ===")
    worker_conn = await acquire_worker_lock(PG_LOCK_KEY)
    borrowed = [await pool.getconn() for _ in range(cfg.pg_pool_max - 1)]
    print(
        f"  持锁 1 条 + 借出 {len(borrowed)} 条 = {len(borrowed) + 1}"
        f"（池 max {cfg.pg_pool_max}）"
    )
    if len(borrowed) != cfg.pg_pool_max - 1:
        failures.append("worker 持锁期间池借不出 max-1 条连接")
    for extra in borrowed:
        await pool.putconn(extra)
    await release_worker_lock(worker_conn)

    print("\n=== close_pool() ===")
    await close_pool()
    try:
        await get_pool()
        after_close = "未报错（异常）"
    except RuntimeError as exc:
        after_close = f"RuntimeError: {exc}"
    print(f"  close_pool 后 get_pool() -> {after_close}")
    if not after_close.startswith("RuntimeError"):
        failures.append("close_pool 之后 get_pool 未报明确错误")

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def _constraints(conn: AsyncConnection, table: str) -> dict[str, str]:
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE conrelid = %s::regclass ORDER BY conname",
            (f"public.{table}",),
        )
        return {name: definition for name, definition in await cur.fetchall()}


async def probe_schema() -> int:
    pool = await get_pool()
    failures: list[str] = []
    conn = await pool.getconn()
    session_id: int | None = None
    try:
        print("=== 角色与权限 ===")
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT current_user, r.rolsuper, r.rolcreatedb, r.rolcreaterole, "
                "has_schema_privilege(current_user, 'public', 'CREATE') "
                "FROM pg_roles r WHERE r.rolname = current_user"
            )
            role = await cur.fetchone()
        print(
            f"  current_user={role[0]} rolsuper={role[1]} rolcreatedb={role[2]} "
            f"rolcreaterole={role[3]} create_on_public={role[4]}"
        )
        if role[0] != "mb_app":
            failures.append(f"current_user = {role[0]}，期望 mb_app")
        if role[1] or role[2] or role[3]:
            failures.append("应用角色仍带 superuser / createdb / createrole 属性")
        if not role[4]:
            failures.append("mb_app 没有 public 的 CREATE 权限")

        print("\n=== 表与约束 ===")
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
            )
            tables = [row[0] for row in await cur.fetchall()]
            await cur.execute(
                "SELECT 1 FROM pg_sequences WHERE schemaname = 'public' "
                "AND sequencename = 'mb_entity_id'"
            )
            has_sequence = await cur.fetchone() is not None
            await cur.execute(
                "SELECT column_default FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name = 'chunks' AND column_name = 'id'"
            )
            default_row = await cur.fetchone()
            await cur.execute(
                "SELECT indexname FROM pg_indexes WHERE schemaname = 'public' "
                "AND indexname IN ('ix_messages_turn_id', 'ix_chunks_turn_id', "
                "'ix_summaries_session_range', 'ix_reflections_session_range', "
                "'uq_memory_jobs_turn_stage', 'uq_memory_jobs_range') ORDER BY indexname"
            )
            indexes = [row[0] for row in await cur.fetchall()]
            await cur.execute(
                "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' "
                "AND indexname IN ('uq_memory_jobs_turn_stage', 'uq_memory_jobs_range')"
            )
            job_indexes = {
                name: definition for name, definition in await cur.fetchall()
            }
            await cur.execute(
                "SELECT table_name, column_name, is_nullable, column_default "
                "FROM information_schema.columns WHERE table_schema = 'public' "
                "AND ((table_name IN ('summaries', 'reflections') "
                "      AND column_name IN ('session_id', 'range_start', 'range_end', 'stale', 'stale_reason')) "
                "     OR (table_name = 'memory_jobs' AND column_name = 'session_id')) "
                "ORDER BY table_name, column_name"
            )
            derived_columns = await cur.fetchall()
        print(f"  tables  = {tables}")
        print(f"  indexes = {indexes}")
        print(
            f"  mb_entity_id 序列存在 = {has_sequence}；chunks.id 默认值 = {default_row[0] if default_row else None}"
        )
        for row in derived_columns:
            print(f"  {row[0]}.{row[1]}: nullable={row[2]} default={row[3]}")
        for table in (
            "sessions",
            "turns",
            "messages",
            "chunks",
            "summaries",
            "reflections",
            "memory_jobs",
        ):
            if table not in tables:
                failures.append(f"缺表 {table}")
        if not has_sequence:
            failures.append("缺序列 mb_entity_id")
        if not default_row or "mb_entity_id" not in (default_row[0] or ""):
            failures.append("chunks.id 默认值不是 nextval('mb_entity_id')")
        if indexes != [
            "ix_chunks_turn_id",
            "ix_messages_turn_id",
            "ix_reflections_session_range",
            "ix_summaries_session_range",
            "uq_memory_jobs_range",
            "uq_memory_jobs_turn_stage",
        ]:
            failures.append(f"索引缺失或多余：{indexes}")
        for name, definition in job_indexes.items():
            print(f"  {name}: {definition}")
        turn_key = job_indexes.get("uq_memory_jobs_turn_stage", "")
        range_key = job_indexes.get("uq_memory_jobs_range", "")
        if "UNIQUE" not in turn_key or "(turn_id, stage)" not in turn_key:
            failures.append("uq_memory_jobs_turn_stage 不是 (turn_id, stage) 唯一索引")
        if "task_type = 'turn'" not in turn_key:
            failures.append("uq_memory_jobs_turn_stage 缺 WHERE task_type='turn'")
        if (
            "UNIQUE" not in range_key
            or "(task_type, session_id, range_start, range_end)" not in range_key
        ):
            failures.append(
                "uq_memory_jobs_range 不是 (task_type, session_id, range_start, range_end) 唯一索引"
            )
        if "task_type <> 'turn'" not in range_key:
            failures.append("uq_memory_jobs_range 缺 WHERE task_type<>'turn'")
        if not any(
            r[0] == "memory_jobs" and r[1] == "session_id" and r[2] == "NO"
            for r in derived_columns
        ):
            failures.append("memory_jobs.session_id 应为 NOT NULL")
        for table in ("summaries", "reflections"):
            for column in ("session_id", "range_start", "range_end", "stale"):
                if not any(
                    r[0] == table and r[1] == column and r[2] == "NO"
                    for r in derived_columns
                ):
                    failures.append(f"{table}.{column} 应为 NOT NULL")
            if not any(
                r[0] == table and r[1] == "stale" and (r[3] or "").startswith("false")
                for r in derived_columns
            ):
                failures.append(f"{table}.stale 默认值应为 false")
            if not any(
                r[0] == table and r[1] == "stale_reason" and r[2] == "YES"
                for r in derived_columns
            ):
                failures.append(f"{table}.stale_reason 应可空")

        turns_cons = await _constraints(conn, "turns")
        chunks_cons = await _constraints(conn, "chunks")
        messages_cons = await _constraints(conn, "messages")
        summaries_cons = await _constraints(conn, "summaries")
        reflections_cons = await _constraints(conn, "reflections")
        jobs_cons = await _constraints(conn, "memory_jobs")
        for name, definition in {
            **turns_cons,
            **chunks_cons,
            **messages_cons,
            **summaries_cons,
            **reflections_cons,
            **jobs_cons,
        }.items():
            print(f"  {name}: {definition}")

        if "uq_turns_session_turn_index" not in turns_cons:
            failures.append("turns 缺 UNIQUE (session_id, turn_index)")
        if "uq_chunks_turn_seq" not in chunks_cons:
            failures.append("chunks 缺 UNIQUE (turn_id, seq)")
        if not any("turn_index >= 1" in d for d in turns_cons.values()):
            failures.append("turns 缺 CHECK (turn_index >= 1)")
        for table, cons in (
            ("turns", turns_cons),
            ("messages", messages_cons),
            ("chunks", chunks_cons),
            ("summaries", summaries_cons),
            ("reflections", reflections_cons),
            ("memory_jobs", jobs_cons),
        ):
            if not any(d.startswith("FOREIGN KEY") for d in cons.values()):
                failures.append(f"{table} 缺外键")
        if not any(
            "FOREIGN KEY (session_id) REFERENCES sessions(id)" in d
            for d in jobs_cons.values()
        ):
            failures.append("memory_jobs.session_id 缺指向 sessions(id) 的外键")
        if not any(
            "task_type = 'turn'" in d and "stage IS NOT NULL" in d
            for d in jobs_cons.values()
        ):
            failures.append("memory_jobs 缺 task_type / stage 联动 CHECK")
        if not any("'fact_index'" in d for d in jobs_cons.values()):
            failures.append("memory_jobs 缺 stage 取值 CHECK")
        for table, cons in (
            ("summaries", summaries_cons),
            ("reflections", reflections_cons),
        ):
            if not any("UNIQUE (session_id, version)" in d for d in cons.values()):
                failures.append(f"{table} 缺 UNIQUE (session_id, version)")
            if not any(
                "1 <= range_start" in d and "range_start <= range_end" in d
                for d in cons.values()
            ):
                failures.append(f"{table} 缺 range CHECK")
            if not any(
                "FOREIGN KEY (stale_reason) REFERENCES facts(id)" in d
                for d in cons.values()
            ):
                failures.append(f"{table}.stale_reason 缺指向 facts(id) 的外键")

        print("\n=== 行为：唯一性与 CHECK ===")
        async with conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES (%s) RETURNING id",
                ("schema probe",),
            )
            session_id = (await cur.fetchone())[0]
            await cur.execute(
                "INSERT INTO turns (session_id, turn_index) VALUES (%s, 1) RETURNING id",
                (session_id,),
            )
            turn_id = (await cur.fetchone())[0]

            try:
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index) VALUES (%s, 1)",
                    (session_id,),
                )
                dup_turn = "未拒绝（异常）"
            except UniqueViolation:
                dup_turn = "UniqueViolation"

            try:
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index) VALUES (%s, 0)",
                    (session_id,),
                )
                check_turn = "未拒绝（异常）"
            except CheckViolation:
                check_turn = "CheckViolation"

            await cur.execute(
                "INSERT INTO chunks (turn_id, session_id, seq, text) VALUES (%s, %s, 0, %s) RETURNING id",
                (turn_id, session_id, "probe chunk"),
            )
            chunk_id = (await cur.fetchone())[0]
            try:
                await cur.execute(
                    "INSERT INTO chunks (turn_id, session_id, seq, text) VALUES (%s, %s, 0, %s)",
                    (turn_id, session_id, "dup"),
                )
                dup_chunk = "未拒绝（异常）"
            except UniqueViolation:
                dup_chunk = "UniqueViolation"

            await cur.execute(
                "INSERT INTO summaries (session_id, version, range_start, range_end, "
                "topic, open_items, tone) VALUES (%s, 1, 1, 4, %s, %s, %s) RETURNING id",
                (session_id, "topic", "none", "calm"),
            )
            summary_id = (await cur.fetchone())[0]
            try:
                await cur.execute(
                    "INSERT INTO summaries (session_id, version, range_start, range_end, "
                    "topic, open_items, tone) VALUES (%s, 1, 5, 8, %s, %s, %s)",
                    (session_id, "dup", "none", "calm"),
                )
                dup_summary = "未拒绝（异常）"
            except UniqueViolation:
                dup_summary = "UniqueViolation"
            try:
                await cur.execute(
                    "INSERT INTO summaries (session_id, version, range_start, range_end, "
                    "topic, open_items, tone) VALUES (%s, 2, 0, 8, %s, %s, %s)",
                    (session_id, "bad range", "none", "calm"),
                )
                check_range = "未拒绝（异常）"
            except CheckViolation:
                check_range = "CheckViolation"

            await cur.execute(
                "INSERT INTO reflections (session_id, version, range_start, range_end, content) "
                "VALUES (%s, 1, 1, 1, %s) RETURNING id",
                (session_id, "single turn reflection"),
            )
            reflection_id = (await cur.fetchone())[0]

            await cur.execute(
                "INSERT INTO memory_jobs (task_type, session_id, turn_id, stage, status) "
                "VALUES ('turn', %s, %s, 'embed', 'pending')",
                (session_id, turn_id),
            )
            try:
                await cur.execute(
                    "INSERT INTO memory_jobs (task_type, session_id, turn_id, stage, status) "
                    "VALUES ('turn', %s, %s, 'embed', 'pending')",
                    (session_id, turn_id),
                )
                dup_job_turn = "未拒绝（异常）"
            except UniqueViolation:
                dup_job_turn = "UniqueViolation"

            await cur.execute(
                "INSERT INTO memory_jobs (task_type, session_id, range_start, range_end, status) "
                "VALUES ('summarize', %s, 1, 4, 'pending')",
                (session_id,),
            )
            try:
                await cur.execute(
                    "INSERT INTO memory_jobs (task_type, session_id, range_start, range_end, status) "
                    "VALUES ('summarize', %s, 1, 4, 'pending')",
                    (session_id,),
                )
                dup_job_range = "未拒绝（异常）"
            except UniqueViolation:
                dup_job_range = "UniqueViolation"

            # 两套键互不误伤：两条 turn 行共享 (task_type, session_id, range_start, range_end)，
            # 第二个索引的 WHERE 把它们排除在外，所以都能插入
            try:
                await cur.execute(
                    "INSERT INTO memory_jobs (task_type, session_id, turn_id, stage, "
                    "range_start, range_end, status) VALUES ('turn', %s, %s, 'extract', 1, 4, 'pending')",
                    (session_id, turn_id),
                )
                await cur.execute(
                    "INSERT INTO memory_jobs (task_type, session_id, turn_id, stage, "
                    "range_start, range_end, status) VALUES ('turn', %s, %s, 'resolve', 1, 4, 'pending')",
                    (session_id, turn_id),
                )
                key_isolation = "两条 turn 行均插入成功（第二个索引不约束 turn 行）"
            except UniqueViolation:
                key_isolation = "被第二个索引误伤（异常）"

            try:
                await cur.execute(
                    "INSERT INTO memory_jobs (task_type, session_id, turn_id, stage, status) "
                    "VALUES ('turn', %s, %s, NULL, 'pending')",
                    (session_id, turn_id),
                )
                shape_turn = "未拒绝（异常）"
            except CheckViolation:
                shape_turn = "CheckViolation"

            try:
                await cur.execute(
                    "INSERT INTO memory_jobs (task_type, session_id, stage, range_start, range_end, status) "
                    "VALUES ('summarize', %s, 'embed', 1, 4, 'pending')",
                    (session_id,),
                )
                shape_range = "未拒绝（异常）"
            except CheckViolation:
                shape_range = "CheckViolation"

            try:
                await cur.execute(
                    "INSERT INTO memory_jobs (task_type, session_id, turn_id, stage, status) "
                    "VALUES ('turn', %s, %s, 'summarize', 'pending')",
                    (session_id, turn_id),
                )
                stage_enum = "未拒绝（异常）"
            except CheckViolation:
                stage_enum = "CheckViolation"

            try:
                await cur.execute(
                    "INSERT INTO memory_jobs (task_type, session_id, turn_id, stage, status) "
                    "VALUES ('turn', %s, %s, 'fact_index', 'bogus')",
                    (session_id, turn_id),
                )
                status_enum = "未拒绝（异常）"
            except CheckViolation:
                status_enum = "CheckViolation"

        print(f"  turns 二次插入同 (session_id, turn_index)  -> {dup_turn}")
        print(f"  turns 插入 turn_index=0                     -> {check_turn}")
        print(f"  chunks 二次插入同 (turn_id, seq)            -> {dup_chunk}")
        print(f"  chunks.id 来自共享序列                      -> {chunk_id}")
        print(f"  summaries 二次插入同 (session_id, version)  -> {dup_summary}")
        print(f"  summaries 插入 range_start=0                -> {check_range}")
        print(
            f"  summaries.id / reflections.id               -> {summary_id} / {reflection_id}"
        )
        print(f"  memory_jobs 二次插入同 (turn_id, stage)     -> {dup_job_turn}")
        print(
            f"  memory_jobs 二次插入同 (task_type, session_id, range) -> {dup_job_range}"
        )
        print(f"  memory_jobs 两套键互不误伤                  -> {key_isolation}")
        print(f"  memory_jobs turn 任务缺 stage               -> {shape_turn}")
        print(f"  memory_jobs 非 turn 任务带 stage            -> {shape_range}")
        print(f"  memory_jobs stage='summarize'               -> {stage_enum}")
        print(f"  memory_jobs status='bogus'                  -> {status_enum}")
        if dup_turn != "UniqueViolation":
            failures.append("turns 的 UNIQUE (session_id, turn_index) 未生效")
        if check_turn != "CheckViolation":
            failures.append("turns 的 CHECK (turn_index >= 1) 未生效")
        if dup_chunk != "UniqueViolation":
            failures.append("chunks 的 UNIQUE (turn_id, seq) 未生效")
        if dup_summary != "UniqueViolation":
            failures.append("summaries 的 UNIQUE (session_id, version) 未生效")
        if check_range != "CheckViolation":
            failures.append("summaries 的 range CHECK 未生效")
        if dup_job_turn != "UniqueViolation":
            failures.append("memory_jobs 的 turn 键 (turn_id, stage) 未生效")
        if dup_job_range != "UniqueViolation":
            failures.append(
                "memory_jobs 的非 turn 键 (task_type, session_id, range) 未生效"
            )
        if not key_isolation.startswith("两条 turn 行均插入成功"):
            failures.append("memory_jobs 两套键互相误伤")
        if shape_turn != "CheckViolation" or shape_range != "CheckViolation":
            failures.append("memory_jobs 的 task_type / stage 联动 CHECK 未生效")
        if stage_enum != "CheckViolation":
            failures.append(
                "memory_jobs 的 stage 取值 CHECK 未生效（summarize 不得进 stage 枚举）"
            )
        if status_enum != "CheckViolation":
            failures.append("memory_jobs 的 status 取值 CHECK 未生效（0006 迁移）")
    finally:
        if session_id is not None:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM sessions WHERE id = %s", (session_id,))
                await cur.execute(
                    "SELECT count(*) FROM sessions WHERE id = %s", (session_id,)
                )
                residue = (await cur.fetchone())[0]
            print(
                f"\n  cleanup：探针 session 已删除（残留 {residue} 行，"
                "级联清理 turns / chunks / summaries / reflections / memory_jobs）"
            )
        await pool.putconn(conn)

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_facts() -> int:
    pool = await get_pool()
    conn = await pool.getconn()
    failures: list[str] = []
    session_id: int | None = None
    probe_object = "probe-object"
    try:
        print("=== 部分唯一索引 ===")
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT indexdef FROM pg_indexes WHERE schemaname = 'public' "
                "AND indexname = 'uq_facts_active'"
            )
            row = await cur.fetchone()
        indexdef = row[0] if row else None
        print(f"  uq_facts_active = {indexdef}")
        if (
            not indexdef
            or "UNIQUE" not in indexdef
            or "status = 'active'" not in indexdef
        ):
            failures.append(
                "uq_facts_active 缺失，或不是带 WHERE status='active' 的唯一索引"
            )

        print("\n=== 重复确认（ON CONFLICT ... WHERE status='active'）===")
        async with conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES (%s) RETURNING id",
                ("facts probe",),
            )
            session_id = (await cur.fetchone())[0]
            await cur.execute(
                "INSERT INTO turns (session_id, turn_index) VALUES (%s, 1) RETURNING id",
                (session_id,),
            )
            turn_id = (await cur.fetchone())[0]

            await cur.execute(
                "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
                "evidence_quote, last_confirmed_at) "
                "VALUES ('user', 'probe_predicate', %s, 'active', %s, 'first quote', "
                "now() - interval '1 hour') "
                "RETURNING id, confirm_count, last_confirmed_at",
                (probe_object, turn_id),
            )
            first_id, first_count, first_confirmed = await cur.fetchone()

            await cur.execute(
                "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
                "evidence_quote) VALUES ('user', 'probe_predicate', %s, 'active', %s, 'again') "
                "ON CONFLICT (subject, predicate, object) WHERE status = 'active' "
                "DO UPDATE SET updated_at = now(), last_confirmed_at = now(), "
                "confirm_count = facts.confirm_count + 1 "
                "RETURNING id, confirm_count, last_confirmed_at",
                (probe_object, turn_id),
            )
            again_id, again_count, again_confirmed = await cur.fetchone()

            await cur.execute(
                "SELECT count(*) FROM facts WHERE subject = 'user' AND predicate = 'probe_predicate' "
                "AND object = %s",
                (probe_object,),
            )
            row_count = (await cur.fetchone())[0]

        print(
            f"  首次插入     id={first_id} confirm_count={first_count} last_confirmed_at={first_confirmed}"
        )
        print(
            f"  重复确认     id={again_id} confirm_count={again_count} last_confirmed_at={again_confirmed}"
        )
        print(f"  该三元组行数 = {row_count}（期望 1，upsert 未新增行）")
        if again_id != first_id:
            failures.append("重复确认插入了新行，不是 upsert")
        if again_count != first_count + 1:
            failures.append(f"confirm_count 未递增：{first_count} -> {again_count}")
        if again_confirmed <= first_confirmed:
            failures.append("last_confirmed_at 未刷新")
        if row_count != 1:
            failures.append(f"该三元组有 {row_count} 行，期望 1")

        print("\n=== 部分索引语义：非 active 不占用唯一槽位 ===")
        async with conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
                "evidence_quote, retracted_at) "
                "VALUES ('user', 'probe_predicate', %s, 'retracted', %s, 'retracted quote', now())",
                (probe_object, turn_id),
            )
            await cur.execute(
                "SELECT count(*) FROM facts WHERE object = %s", (probe_object,)
            )
            total = (await cur.fetchone())[0]
        print(f"  同三元组 retracted 行插入成功；该 object 总行数 = {total}（期望 2）")
        if total != 2:
            failures.append(f"retracted 行未与 active 行共存（总行数 {total}）")

        print("\n=== S6：ON CONFLICT 不带 WHERE ===")
        async with conn.cursor() as cur:
            try:
                await cur.execute(
                    "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
                    "evidence_quote) VALUES ('user', 'probe_predicate', %s, 'active', %s, 's6') "
                    "ON CONFLICT (subject, predicate, object) DO UPDATE SET updated_at = now()",
                    (probe_object, turn_id),
                )
                s6_result = "执行成功（未报错）"
            except Exception as exc:  # noqa: BLE001 - 记录实际报错是 S6 的产出
                s6_result = f"{type(exc).__name__}: {str(exc).strip()}"
        print(f"  实际结果 = {s6_result}")

        print("\n=== status 取值约束 ===")
        async with conn.cursor() as cur:
            try:
                await cur.execute(
                    "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
                    "evidence_quote) VALUES ('user', 'probe_predicate', %s, 'bogus', %s, 'x')",
                    (probe_object, turn_id),
                )
                status_check = "未拒绝（异常）"
            except CheckViolation:
                status_check = "CheckViolation"
        print(f"  插入 status='bogus' -> {status_check}")
        if status_check != "CheckViolation":
            failures.append("status 取值约束未生效")
    finally:
        async with conn.cursor() as cur:
            await cur.execute("DELETE FROM facts WHERE object = %s", (probe_object,))
            if session_id is not None:
                await cur.execute("DELETE FROM sessions WHERE id = %s", (session_id,))
            await cur.execute(
                "SELECT count(*) FROM facts WHERE object = %s", (probe_object,)
            )
            residue = (await cur.fetchone())[0]
        print(f"\n  cleanup：探针数据已删除（facts 残留 {residue} 行）")
        await pool.putconn(conn)

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_predicates() -> int:
    failures: list[str] = []
    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = _Capture(level=logging.WARNING)
    logger = logging.getLogger("app.predicates")
    logger.addHandler(handler)
    try:
        print("=== predicate 词表 ===")
        likes = predicates.get_predicate("likes")
        by_display = predicates.get_predicate("喜欢")
        print(f"  get_predicate('likes') = {likes}")
        print(f"  get_predicate('喜欢')  = {by_display}")
        if (
            likes is None
            or likes.display_name != "喜欢"
            or likes.cardinality != "multi"
        ):
            failures.append("likes 词条缺失或属性不对")
        if by_display is not likes:
            failures.append("display_name 不能反查回同一个词条")
        pinned = {
            p.name: p.priority for p in predicates.PREDICATES.values() if p.pinned
        }
        print(f"  pinned 词条与权重 = {pinned}")
        if pinned != {"name": 100, "birthday": 95, "allergy": 95}:
            failures.append(f"pinned 词条或权重与 §5.2 不符：{pinned}")

        print("\n=== 表外拦截 ===")
        records.clear()
        unknown_predicate = predicates.get_predicate("自造谓词")
        print(f"  get_predicate('自造谓词') = {unknown_predicate}；日志 = {records}")
        if unknown_predicate is not None:
            failures.append("表外 predicate 未返回 None")
        if not any("unknown_predicate" in message for message in records):
            failures.append("表外 predicate 未记 unknown_predicate 日志")

        records.clear()
        unknown_subject = predicates.canonical_subject("我的同事小红")
        print(
            f"  canonical_subject('我的同事小红') = {unknown_subject}；日志 = {records}"
        )
        if unknown_subject is not None:
            failures.append("表外 subject 未返回 None")
        if not any("unknown_subject" in message for message in records):
            failures.append("表外 subject 未记 unknown_subject 日志")

        print("\n=== subject alias → canonical ===")
        sisters = [
            predicates.canonical_subject(alias) for alias in ("妹妹", "我妹妹", "小妹")
        ]
        print(f"  妹妹 / 我妹妹 / 小妹 -> {sisters}")
        if sisters != ["user.sister"] * 3:
            failures.append(f"妹妹类 alias 未统一到 user.sister：{sisters}")
        friend = predicates.canonical_subject("我朋友小明")
        print(f"  我朋友小明 -> {friend}")
        if friend != "user.friend.小明":
            failures.append(f"朋友前缀规则不对：{friend}")
        if predicates.canonical_subject("朋友") is not None:
            failures.append("朋友前缀后名字为空时不应认")

        print("\n=== object 归一化 ===")
        variants = ["  Banana ", "ＢＡＮＡＮＡ", "banana"]
        normalized = [predicates.normalize_object(value) for value in variants]
        print(f"  {variants} -> {normalized}")
        if len(set(normalized)) != 1:
            failures.append(f"空白 / 全角 / 大小写差异未归一：{normalized}")
        if predicates.normalize_object("　香蕉　") != "香蕉":
            failures.append("全角空格未 trim")

        original_aliases = dict(predicates.OBJECT_ALIASES)
        try:
            predicates.OBJECT_ALIASES["banana"] = "香蕉"
            aliased = predicates.normalize_object("Banana")
        finally:
            predicates.OBJECT_ALIASES.clear()
            predicates.OBJECT_ALIASES.update(original_aliases)
        print(f"  显式别名表命中（临时注入 banana→香蕉）-> {aliased}")
        if aliased != "香蕉":
            failures.append("显式别名表未生效")

        print("\n=== fact 渲染文本 ===")
        rendered = predicates.render_fact("user", "likes", "香蕉")
        print(f"  render_fact('user', 'likes', '香蕉') = {rendered!r}")
        if rendered != "用户 喜欢 香蕉":
            failures.append(f"渲染文本不对：{rendered!r}")
        try:
            predicates.render_fact("user", "自造谓词", "香蕉")
            unknown_render = "未抛错（异常）"
        except ValueError:
            unknown_render = "ValueError"
        print(f"  表外 predicate 渲染 -> {unknown_render}")
        if unknown_render != "ValueError":
            failures.append("表外 predicate 渲染未抛错")
    finally:
        logger.removeHandler(handler)

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


def _probe_recall(dense_cosine: float | None) -> episodic.Recall:
    """门槛规则用的构造候选——不靠凑排序分歧去触发"无 dense 命中"分支。"""
    return episodic.Recall(
        pk=0,
        kind="chunk",
        text="probe",
        session_id=0,
        turn_id=0,
        created_at=0,
        dense_cosine=dense_cosine,
    )


async def probe_episodic() -> int:
    cfg = get_settings()
    failures: list[str] = []
    client = make_milvus_client(cfg)
    session_id: int | None = None
    milvus_pks: list[int] = []
    now_dt = datetime.now()
    today = now_dt.date()
    # 两条落在昨天、两条落在今天：时间窗直接用 parse_time_window 的解析结果，验证"解析 → 消费"契约
    chunk_times = [
        datetime.combine(today - timedelta(days=1), time(10, 0)),
        datetime.combine(today - timedelta(days=1), time(20, 0)),
        datetime.combine(today, time(9, 0)),
        datetime.combine(today, time(11, 0)),
    ]
    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = _Capture(level=logging.INFO)
    episodic_logger = logging.getLogger("app.memory.episodic")
    previous_level = episodic_logger.level
    episodic_logger.setLevel(logging.INFO)
    episodic_logger.addHandler(handler)

    turn_texts = [
        "我昨天在京东买了一个机械键盘，手感很好",
        "今天中午吃的牛肉面有点咸",
        "我最喜欢的水果是香蕉",
        "我最近在玩 Balatro，真的很上头",
    ]
    queries = ["我昨天买的机械键盘手感怎么样", "我最喜欢什么水果"]

    try:
        print("=== 索引 metric 守卫（风险 18）===")
        dense_index = client.list_indexes(cfg.milvus_collection, field_name="dense")[0]
        metric = client.describe_index(cfg.milvus_collection, dense_index)[
            "metric_type"
        ]
        print(f"  dense 索引 metric_type = {metric}")
        if metric != "COSINE":
            failures.append(f"dense 索引 metric_type = {metric}，期望 COSINE")

        print("\n=== 准备样本（PG + Milvus）===")
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES (%s) RETURNING id",
                ("episodic probe",),
            )
            session_id = (await cur.fetchone())[0]
            turn_ids = []
            for index, text in enumerate(turn_texts, start=1):
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index) VALUES (%s, %s) RETURNING id",
                    (session_id, index),
                )
                turn_ids.append((await cur.fetchone())[0])
                await cur.execute(
                    "INSERT INTO chunks (turn_id, session_id, seq, text) "
                    "VALUES (%s, %s, 0, %s) RETURNING id",
                    (turn_ids[-1], session_id, text),
                )
                milvus_pks.append((await cur.fetchone())[0])

            await cur.execute(
                "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
                "evidence_quote) VALUES ('user', 'likes', '香蕉', 'active', %s, '我最喜欢的水果是香蕉') "
                "RETURNING id",
                (turn_ids[2],),
            )
            active_fact_id = (await cur.fetchone())[0]
            await cur.execute(
                "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
                "evidence_quote, retracted_at) "
                "VALUES ('user', 'likes', '苹果', 'retracted', %s, '我喜欢苹果', now()) RETURNING id",
                (turn_ids[0],),
            )
            retracted_fact_id = (await cur.fetchone())[0]
        milvus_pks.extend([active_fact_id, retracted_fact_id])

        chunk_vectors = await embed_texts(turn_texts)
        fact_texts = [
            render_fact("user", "likes", "香蕉"),
            render_fact("user", "likes", "苹果"),
        ]
        fact_vectors = await embed_texts(fact_texts)
        rows = []
        for index, text in enumerate(turn_texts):
            rows.append(
                {
                    "pk": milvus_pks[index],
                    "kind": "chunk",
                    "text": text,
                    "text_raw": build_text_raw(text),
                    "dense": chunk_vectors[index],
                    "session_id": session_id,
                    "turn_id": turn_ids[index],
                    "created_at": int(chunk_times[index].timestamp()),
                }
            )
        for index, text in enumerate(fact_texts):
            rows.append(
                {
                    "pk": milvus_pks[len(turn_texts) + index],
                    "kind": "fact",
                    "text": text,
                    "text_raw": build_text_raw(text),
                    "dense": fact_vectors[index],
                    "session_id": session_id,
                    "turn_id": turn_ids[2] if index == 0 else turn_ids[0],
                    "created_at": int(datetime.combine(today, time(12, 0)).timestamp()),
                }
            )
        for row in rows:
            if not 1_000_000_000 < row["created_at"] < 10_000_000_000:
                failures.append(
                    f"created_at {row['created_at']} 不在 epoch 秒范围（§C V38）"
                )
        client.upsert(cfg.milvus_collection, rows)
        print(f"  session={session_id} turns={turn_ids} milvus_pks={milvus_pks}")

        print("\n=== 多检索式 × 三路召回与按 kind 配额 ===")
        hits = await episodic.recall_paths(queries, cfg)
        for (query_index, path), path_hits in sorted(hits.items()):
            chunks = [h for h in path_hits if h.kind == "chunk"]
            facts = [h for h in path_hits if h.kind == "fact"]
            print(f"  q{query_index} {path:11} chunk={len(chunks)} fact={len(facts)}")
            if len(chunks) > max(cfg.retrieve_candidates, cfg.retrieve_chunk_min):
                failures.append(f"q{query_index} {path} chunk 超出配额")
            if len(facts) > cfg.retrieve_fact_candidates:
                failures.append(
                    f"q{query_index} {path} fact 超出配额 {cfg.retrieve_fact_candidates}"
                )

        print("\n=== 候选池（合并后保底，§C V4）===")
        pool_recalls = episodic.rrf_fuse(hits, cfg)
        pool_chunks = [r for r in pool_recalls if r.kind == "chunk"]
        pool_pks = {r.pk for r in pool_recalls}
        print(f"  候选池 {len(pool_recalls)} 条，其中 chunk {len(pool_chunks)} 条")
        if len(pool_chunks) < cfg.retrieve_chunk_min:
            failures.append(
                f"候选池 chunk {len(pool_chunks)} < {cfg.retrieve_chunk_min}"
            )
        if retracted_fact_id not in pool_pks:
            failures.append("retracted fact 没进候选池——'被丢弃'这条断言会是空的")

        print("\n=== 检索主流程（门槛留空）===")
        recalls = await episodic.retrieve(queries, cfg=cfg)
        for recall in recalls:
            print(
                f"  pk={recall.pk} kind={recall.kind} paths={','.join(recall.paths)} "
                f"dense={recall.dense_cosine} rrf={recall.rrf:.6f} final={recall.final:.6f} "
                f"annotation={recall.annotation}"
            )
        if len(recalls) > cfg.retrieve_top_k:
            failures.append(f"返回 {len(recalls)} 条，超过 top-k {cfg.retrieve_top_k}")
        if any(r.pk == retracted_fact_id for r in recalls):
            failures.append("retracted 的 fact-kind 记录未被丢弃")
        annotated = [r for r in recalls if r.annotation == episodic.CHUNK_ANNOTATION]
        print(f"  带否认标注的 chunk = {[r.pk for r in annotated]}")
        if not annotated:
            failures.append("覆盖被撤回事实的 chunk 没有否认标注")

        print("\n=== 时间有界加分（窗口来自 parse_time_window）===")
        window = episodic.parse_time_window("昨天", now_dt)
        # top-k 放大到覆盖全部样本，并清掉门槛（T6.3 填值后断言仍成立），命中集合才是结构保证
        wide_cfg = cfg.model_copy(
            update={"retrieve_top_k": len(milvus_pks), "retrieve_cosine_floor": None}
        )
        boosted = await episodic.retrieve(queries, time_range=window, cfg=wide_cfg)
        in_range = [r for r in boosted if r.in_time_range]
        print(
            f"  parse_time_window('昨天') = {window}；命中 {[r.pk for r in in_range]}"
        )
        for recall in in_range:
            expected = episodic.apply_time_boost(recall.rrf, True, cfg.time_boost_alpha)
            if abs(recall.final - expected) > 1e-12:
                failures.append("时间加分与 rrf × (1 + α) 不符")
        if {r.pk for r in in_range} != {milvus_pks[0], milvus_pks[1]}:
            failures.append("时间窗命中集合与样本时间戳不一致（解析 → 消费契约破裂）")

        print("\n=== dense 余弦下限（门槛填值）===")
        strict_cfg = cfg.model_copy(update={"retrieve_cosine_floor": 0.99})
        records.clear()
        strict = await episodic.retrieve(queries, cfg=strict_cfg)
        print(f"  门槛留空返回 {len(recalls)} 条；门槛 0.99 返回 {len(strict)} 条")
        if len(strict) >= len(recalls):
            failures.append("填入 dense 余弦下限后没有拦掉任何候选")
        if not any("kept_by_floor=False" in message for message in records):
            failures.append("门槛填值时日志里没有 kept_by_floor=False（第 7 步无证据）")

        print("\n=== 门槛规则（含无 dense 命中的分支，§C V40）===")
        floor_cases = {
            "无 dense 命中 + 门槛 0.99": episodic.passes_floor(
                _probe_recall(None), 0.99
            ),
            "dense 0.5 + 门槛 0.99": episodic.passes_floor(_probe_recall(0.5), 0.99),
            "dense 0.995 + 门槛 0.99": episodic.passes_floor(
                _probe_recall(0.995), 0.99
            ),
            "dense 0.5 + 门槛留空": episodic.passes_floor(_probe_recall(0.5), None),
        }
        for label, value in floor_cases.items():
            print(f"  {label} -> {value}")
        if floor_cases != {
            "无 dense 命中 + 门槛 0.99": True,
            "dense 0.5 + 门槛 0.99": False,
            "dense 0.995 + 门槛 0.99": True,
            "dense 0.5 + 门槛留空": True,
        }:
            failures.append("门槛规则与 §C V40 不符（无 dense 命中应放行）")

        print("\n=== 加固回写（§5.3 第 9 步）===")
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT recall_count, last_recalled_at FROM facts WHERE id = %s",
                (active_fact_id,),
            )
            recall_count, last_recalled_at = await cur.fetchone()
        print(
            f"  active fact recall_count={recall_count} last_recalled_at={last_recalled_at}"
        )
        if recall_count < 1 or last_recalled_at is None:
            failures.append("加固回写没生效（recall_count / last_recalled_at 未更新）")
    finally:
        episodic_logger.removeHandler(handler)
        episodic_logger.setLevel(previous_level)
        client.delete(cfg.milvus_collection, ids=milvus_pks)
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM facts WHERE id = ANY(%s)", (milvus_pks[len(turn_texts) :],)
            )
            if session_id is not None:
                await cur.execute("DELETE FROM sessions WHERE id = %s", (session_id,))
        print(f"\n  cleanup：Milvus {len(milvus_pks)} 条与 PG 探针数据已删除")

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_time_expr() -> int:
    failures: list[str] = []
    now = datetime(2026, 12, 11, 15, 30)  # 星期五

    def bounds(year: int, month: int, day: int) -> tuple[int, int]:
        return (
            int(datetime(year, month, day, 0, 0).timestamp()),
            int(datetime(year, month, day, 23, 59, 59).timestamp()),
        )

    print("=== 六类表达式（§5.3 第 2 步）===")
    cases = {
        "昨天": ("我昨天说的那个电影好看吗", bounds(2026, 12, 10)),
        "前天": ("前天买的东西", bounds(2026, 12, 9)),
        "本周": ("本周聊了什么", (bounds(2026, 12, 7)[0], bounds(2026, 12, 13)[1])),
        "上周": ("上周的会议", (bounds(2026, 11, 30)[0], bounds(2026, 12, 6)[1])),
        "上个月": ("上个月去过杭州", (bounds(2026, 11, 1)[0], bounds(2026, 11, 30)[1])),
        "具体日期": ("2026-12-08 那天的订单", bounds(2026, 12, 8)),
    }
    for label, (text, expected) in cases.items():
        window = episodic.parse_time_window(text, now)
        print(f"  {label:6} {text!r} -> {window}")
        if window != expected:
            failures.append(f"{label} 解析结果不对：{window} != {expected}")

    print("\n=== 解析不出 ===")
    for text in ("那个电影好看吗", "2月30日"):
        window = episodic.parse_time_window(text, now)
        print(f"  {text!r} -> {window}")
        if window is not None:
            failures.append(f"{text!r} 应返回 None")

    print("\n=== 回归用例（审计修复）===")
    regressions = {
        "大前天": None,
        "大上周": None,
        "大上个月": None,
        "上上周": None,
        "上上个月": None,
        "上周五": None,
        "本周五": None,
        "上周礼拜五": None,
        "上周星期六": None,
        "v2025年12月8日": None,
        "去年12月8日": None,
        "去年的12月8号": None,
        "去年 12月8日": None,
        "今年12月8日": None,
        "12月8日09": None,
        "2025年的12月8日": bounds(2025, 12, 8),
        "2025年 12月8日": bounds(2025, 12, 8),
        "订单 SKU-2026-12-08 到哪了": None,
        "订单 2026-12-08-0012": None,
        "12026-12-08": None,
        "9999-12-31": None,
        "0001-01-01": None,
        "1234-11-22": None,
        "2026-13-45": None,
        "版本 2026-13-45 与 2026-12-08": bounds(2026, 12, 8),
        "上周说的 2026-12-08 的事": bounds(2026, 12, 8),
        "上周的会议": (bounds(2026, 11, 30)[0], bounds(2026, 12, 6)[1]),
    }
    for text, expected in regressions.items():
        try:
            window = episodic.parse_time_window(text, now)
        except Exception as exc:  # noqa: BLE001 - 解析器不允许抛异常
            window = f"抛异常 {type(exc).__name__}"
        print(f"  {text!r} -> {window}")
        if window != expected:
            failures.append(f"{text!r} 应为 {expected}，实际 {window}")

    print("\n=== 闭区间与消费契约 ===")
    start, end = episodic.parse_time_window("昨天", now)
    next_day_start = bounds(2026, 12, 11)[0]
    inside = bounds(2026, 12, 10)[1]
    outside = next_day_start
    print(f"  start={start} end={end}（次日零点 {next_day_start}）")
    if end != next_day_start - 1:
        failures.append("区间不是闭区间到 23:59:59")
    if not start <= inside <= end or start <= outside <= end:
        failures.append("区间边界与 retrieve 的 in_range 比较不一致")
    print(f"  边界内 {inside} 命中；边界外 {outside} 不命中")

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_rewrite() -> int:
    cfg = get_settings()
    failures: list[str] = []
    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = _Capture(level=logging.INFO)
    episodic_logger = logging.getLogger("app.memory.episodic")
    previous_level = episodic_logger.level
    episodic_logger.setLevel(logging.INFO)
    episodic_logger.addHandler(handler)

    recent_turns = [
        "用户：我最近在重看星际穿越",
        "助手：好选择，那部片子节奏很稳。",
        "用户：里面的配乐我很喜欢",
        "助手：汉斯·季默的那段确实出彩。",
        "用户：对了，我昨天还聊了另一部",
        "助手：嗯，你说的是哪一部？",
    ]

    class _FakeMessage:
        def __init__(self, content: str) -> None:
            self.content = content

    class _FakeChoice:
        def __init__(self, content: str, finish_reason: str = "stop") -> None:
            self.message = _FakeMessage(content)
            self.finish_reason = finish_reason

    class _FakeResponse:
        def __init__(self, content: str, finish_reason: str = "stop") -> None:
            self.choices = [_FakeChoice(content, finish_reason)]
            self.usage = SimpleNamespace(completion_tokens_details=None)

    class _FakeEmptyResponse:
        def __init__(self) -> None:
            self.choices: list[Any] = []
            self.usage = SimpleNamespace(completion_tokens_details=None)

    class _ScriptedCompletions:
        def __init__(self, responses: list[Any]) -> None:
            self.responses = list(responses)
            self.calls = 0
            self.kwargs: list[dict] = []

        async def create(self, **kwargs: Any) -> Any:
            self.kwargs.append(kwargs)
            index = min(self.calls, len(self.responses) - 1)
            self.calls += 1
            item = self.responses[index]
            if isinstance(item, Exception):
                raise item
            return item

    class _FakeChat:
        def __init__(self, responses: list[Any]) -> None:
            self.completions = _ScriptedCompletions(responses)

    class _FakeClient:
        def __init__(self, responses: list[Any]) -> None:
            self.chat = _FakeChat(responses)

    async def run_scripted(responses: list[Any]) -> tuple[_FakeClient, list[str]]:
        fake = _FakeClient(responses)
        original = episodic.make_deepseek_client
        episodic.make_deepseek_client = lambda cfg: fake
        try:
            result = await episodic.rewrite_queries("测试", [])
        finally:
            episodic.make_deepseek_client = original
        return fake, result

    try:
        print("=== 查询改写（非思考 JSON）===")
        queries = await episodic.rewrite_queries(
            "我昨天说的那个电影好看吗", recent_turns
        )
        print(f"  queries = {queries}")
        if not 1 <= len(queries) <= episodic.MAX_REWRITE_QUERIES:
            failures.append(
                f"检索式数量 {len(queries)} 不在 1~{episodic.MAX_REWRITE_QUERIES}"
            )
        if not any("finish_reason=stop" in message for message in records):
            failures.append("日志里没有 finish_reason=stop")
        if not any(
            "reasoning_tokens=None" in message or "reasoning_tokens=0" in message
            for message in records
        ):
            failures.append("reasoning_tokens 不是缺省或 0（漏关思考）")

        print("\n=== 空 content 兜底重试 ===")
        fake, retried = await run_scripted(
            [_FakeResponse("   "), _FakeResponse('{"queries": ["重试后的检索式"]}')]
        )
        print(f"  调用 {fake.chat.completions.calls} 次 -> {retried}")
        if fake.chat.completions.calls != 2 or retried != ["重试后的检索式"]:
            failures.append("空 content 没有触发重试")

        print("\n=== partial 不使用（finish_reason=length）===")
        fake, partial = await run_scripted(
            [_FakeResponse('{"queries": ["不该用"]}', finish_reason="length")]
        )
        print(f"  调用 {fake.chat.completions.calls} 次 -> {partial}")
        if fake.chat.completions.calls != 1 or partial != []:
            failures.append("partial 没有被丢弃，或被重试")

        print("\n=== 调用异常兜底（辅助失败不能打断主链路）===")
        fake, failed = await run_scripted([TimeoutError("boom")])
        print(f"  调用 {fake.chat.completions.calls} 次 -> {failed}")
        if fake.chat.completions.calls != 1 or failed != []:
            failures.append("API 异常没有兜底成空列表")

        print("\n=== choices 为空走重试 ===")
        fake, recovered = await run_scripted(
            [_FakeEmptyResponse(), _FakeResponse('{"queries": ["恢复"]}')]
        )
        print(f"  调用 {fake.chat.completions.calls} 次 -> {recovered}")
        if fake.chat.completions.calls != 2 or recovered != ["恢复"]:
            failures.append("choices 为空没有走重试")

        print("\n=== schema 不符耗尽重试 ===")
        fake, exhausted = await run_scripted([_FakeResponse('{"queries": "abc"}')] * 3)
        print(f"  调用 {fake.chat.completions.calls} 次 -> {exhausted}")
        if (
            fake.chat.completions.calls != episodic.MAX_REWRITE_ATTEMPTS
            or exhausted != []
        ):
            failures.append("schema 不符没有耗尽重试后返回空列表")

        print("\n=== 调用参数（§6.2 第 1、3、4 条）===")
        fake, _ = await run_scripted([_FakeResponse('{"queries": ["a"]}')])
        kwargs = fake.chat.completions.kwargs[0]
        checks = {
            "temperature=0": kwargs.get("temperature") == 0,
            "max_tokens 显式设": isinstance(kwargs.get("max_tokens"), int),
            "response_format=json_object": kwargs.get("response_format")
            == {"type": "json_object"},
            "思考关闭": kwargs.get("extra_body") == {"thinking": {"type": "disabled"}},
        }
        for label, ok in checks.items():
            print(f"  {label} -> {ok}")
        if not all(checks.values()):
            failures.append("调用参数不符合 §6.2")

        print("\n=== 标识符归一化矩阵（§C V18：文档写法 × 查询写法 × 两路 sparse）===")
        client = make_milvus_client(cfg)
        docs = {
            "带分隔符": "我的订单号是 SKU-20261208-A7，麻烦帮我查一下物流",
            "无分隔符": "我的订单号是 SKU20261208A7，麻烦帮我查一下物流",
        }
        query_forms = {"带分隔符": "SKU-20261208-A7", "无分隔符": "SKU20261208A7"}
        doc_pks: dict[str, int] = {}
        rows = []
        vectors = await embed_texts(list(docs.values()))
        for index, (label, text) in enumerate(docs.items()):
            pk = 9_000_000_301 + index
            doc_pks[label] = pk
            rows.append(
                {
                    "pk": pk,
                    "kind": "chunk",
                    "text": text,
                    "text_raw": build_text_raw(text),
                    "dense": vectors[index],
                    "session_id": 1,
                    "turn_id": index + 1,
                    "created_at": int(datetime.now().timestamp()),
                }
            )
        client.upsert(cfg.milvus_collection, rows)
        # 期望矩阵钉死成契约快照（实测值）：标识符归 sparse_raw，chinese 路不负责标识符
        expected_matrix = {
            ("带分隔符", "带分隔符"): (True, True),
            ("带分隔符", "无分隔符"): (False, True),
            ("无分隔符", "带分隔符"): (True, True),
            ("无分隔符", "无分隔符"): (True, True),
        }
        try:
            for doc_label, doc_pk in doc_pks.items():
                for query_label, query in query_forms.items():
                    hits = await episodic.recall_paths([query], cfg)
                    in_sparse = doc_pk in {hit.pk for hit in hits[(0, "sparse")]}
                    in_raw = doc_pk in {hit.pk for hit in hits[(0, "sparse_raw")]}
                    print(
                        f"  文档{doc_label} × 查询{query_label}："
                        f"sparse={'命中' if in_sparse else '未中'} "
                        f"sparse_raw={'命中' if in_raw else '未中'}"
                    )
                    expected = expected_matrix[(doc_label, query_label)]
                    if (in_sparse, in_raw) != expected:
                        failures.append(
                            f"文档{doc_label} × 查询{query_label} 命中矩阵 "
                            f"{(in_sparse, in_raw)} != 期望 {expected}"
                        )
        finally:
            client.delete(cfg.milvus_collection, ids=list(doc_pks.values()))
    finally:
        episodic_logger.removeHandler(handler)
        episodic_logger.setLevel(previous_level)

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_extract() -> int:
    failures: list[str] = []
    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = _Capture(level=logging.INFO)
    watched = [
        logging.getLogger("app.memory.profile"),
        logging.getLogger("app.predicates"),
    ]
    previous_levels = {item: item.level for item in watched}
    for item in watched:
        item.setLevel(logging.INFO)
        item.addHandler(handler)

    class _FakeMessage:
        def __init__(self, content: str) -> None:
            self.content = content

    class _FakeChoice:
        def __init__(self, content: str, finish_reason: str = "stop") -> None:
            self.message = _FakeMessage(content)
            self.finish_reason = finish_reason

    class _FakeResponse:
        def __init__(self, content: str, finish_reason: str = "stop") -> None:
            self.choices = [_FakeChoice(content, finish_reason)]
            self.usage = SimpleNamespace(completion_tokens_details=None)

    class _FakeEmptyResponse:
        def __init__(self) -> None:
            self.choices: list[Any] = []
            self.usage = SimpleNamespace(completion_tokens_details=None)

    class _ScriptedCompletions:
        def __init__(self, responses: list[Any]) -> None:
            self.responses = list(responses)
            self.calls = 0
            self.kwargs: list[dict] = []

        async def create(self, **kwargs: Any) -> Any:
            self.kwargs.append(kwargs)
            index = min(self.calls, len(self.responses) - 1)
            self.calls += 1
            item = self.responses[index]
            if isinstance(item, Exception):
                raise item
            return item

    class _FakeChat:
        def __init__(self, responses: list[Any]) -> None:
            self.completions = _ScriptedCompletions(responses)

    class _FakeClient:
        def __init__(self, responses: list[Any]) -> None:
            self.chat = _FakeChat(responses)

    async def run_scripted(
        responses: list[Any],
        turn_text: str = "我喜欢香蕉",
        turn_id: int = 101,
    ) -> tuple[_FakeClient, list[profile.FactCandidate]]:
        fake = _FakeClient(responses)
        original = profile.make_deepseek_client
        profile.make_deepseek_client = lambda cfg: fake
        try:
            result = await profile.extract_facts(turn_text, turn_id)
        finally:
            profile.make_deepseek_client = original
        return fake, result

    valid_payload = json.dumps(
        {
            "facts": [
                {
                    "subject": "我",
                    "predicate": "likes",
                    "object": "香蕉",
                    "evidence_quote": "我最喜欢的水果是香蕉",
                }
            ]
        },
        ensure_ascii=False,
    )

    try:
        print("=== 词表内三元组：校验与归一化 ===")
        valid = profile.validate_candidate(
            profile.FactCandidate(
                subject="我",
                predicate="喜欢",
                object="  Banana ",
                evidence_turn_id=7,
                evidence_quote=" 我最喜欢香蕉 ",
            )
        )
        print(f"  validate_candidate(我, 喜欢, '  Banana ') -> {valid}")
        if (
            valid is None
            or (valid.subject, valid.predicate, valid.object)
            != ("user", "likes", "banana")
            or valid.evidence_quote != "我最喜欢香蕉"
        ):
            failures.append("词表内三元组未被正确归一化保留")
        friend = profile.validate_candidate(
            profile.FactCandidate(
                subject="user.friend.小明",
                predicate="likes",
                object="篮球",
                evidence_turn_id=7,
                evidence_quote="我朋友小明喜欢打篮球",
            )
        )
        print(f"  canonical friend subject -> {friend}")
        if friend is None or friend.subject != "user.friend.小明":
            failures.append("canonical 写法 user.friend.<name> 未被幂等接受")

        print("\n=== 表外 predicate / subject 拦截（风险 14）===")
        records.clear()
        bad_predicate = profile.validate_candidate(
            profile.FactCandidate("user", "自造谓词", "香蕉", 7, "我喜欢香蕉")
        )
        print(
            f"  表外 predicate -> {bad_predicate}；"
            f"日志 = {[m for m in records if 'unknown_predicate' in m]}"
        )
        if bad_predicate is not None or not any(
            "unknown_predicate" in message for message in records
        ):
            failures.append("表外 predicate 未被拦下或未记 unknown_predicate 日志")
        records.clear()
        bad_subject = profile.validate_candidate(
            profile.FactCandidate("我的同事小红", "likes", "香蕉", 7, "小红喜欢香蕉")
        )
        print(
            f"  表外 subject   -> {bad_subject}；"
            f"日志 = {[m for m in records if 'unknown_subject' in m]}"
        )
        if bad_subject is not None or not any(
            "unknown_subject" in message for message in records
        ):
            failures.append("表外 subject 未被拦下或未记 unknown_subject 日志")

        print("\n=== 缺证据字段的候选被丢弃 ===")
        records.clear()
        missing_turn = profile.validate_candidate(
            profile.FactCandidate("user", "likes", "香蕉", None, "我喜欢香蕉")
        )
        missing_quote = profile.validate_candidate(
            profile.FactCandidate("user", "likes", "香蕉", 7, "   ")
        )
        print(f"  缺 evidence_turn_id -> {missing_turn}")
        print(f"  缺 evidence_quote   -> {missing_quote}")
        print(f"  日志 = {[m for m in records if 'drop_candidate' in m]}")
        if missing_turn is not None or missing_quote is not None:
            failures.append("缺证据字段的候选没有被丢弃")
        if not any("drop_candidate" in message for message in records):
            failures.append("丢弃缺证据候选时没有记 drop_candidate 日志")

        print("\n=== 抽取流水线：混合候选经校验过滤 ===")
        records.clear()
        mixed_payload = json.dumps(
            {
                "facts": [
                    {
                        "subject": "我",
                        "predicate": "喜欢",
                        "object": "  Banana ",
                        "evidence_quote": " 我最喜欢水果是香蕉 ",
                    },
                    {
                        "subject": "user",
                        "predicate": "自造谓词",
                        "object": "x",
                        "evidence_quote": "自造事实",
                    },
                    {
                        "subject": "我的同事小红",
                        "predicate": "likes",
                        "object": "x",
                        "evidence_quote": "小红喜欢x",
                    },
                    {
                        "subject": "我",
                        "predicate": "likes",
                        "object": "苹果",
                        "evidence_quote": "   ",
                    },
                ]
            },
            ensure_ascii=False,
        )
        fake, extracted = await run_scripted(
            [_FakeResponse(mixed_payload)], turn_id=321
        )
        for candidate in extracted:
            print(f"  保留 -> {candidate}")
        print(
            f"  拦截日志 unknown_predicate={any('unknown_predicate' in m for m in records)} "
            f"unknown_subject={any('unknown_subject' in m for m in records)} "
            f"drop_candidate={any('drop_candidate' in m for m in records)}"
        )
        if fake.chat.completions.calls != 1:
            failures.append("混合候选一次合法响应不应重试")
        if len(extracted) != 1 or (
            extracted[0].subject,
            extracted[0].predicate,
            extracted[0].object,
            extracted[0].evidence_turn_id,
            extracted[0].evidence_quote,
        ) != ("user", "likes", "banana", 321, "我最喜欢水果是香蕉"):
            failures.append(f"混合候选过滤结果不对：{extracted}")
        if not (
            any("unknown_predicate" in m for m in records)
            and any("unknown_subject" in m for m in records)
            and any("drop_candidate" in m for m in records)
        ):
            failures.append("混合候选过滤缺少预期日志")

        print("\n=== 空候选集合法（不重试） ===")
        fake, empty = await run_scripted([_FakeResponse('{"facts": []}')])
        print(f"  调用 {fake.chat.completions.calls} 次 -> {empty}")
        if fake.chat.completions.calls != 1 or empty != []:
            failures.append('{"facts": []} 应返回空列表且不重试')

        print("\n=== 空 content 兜底重试 ===")
        fake, retried = await run_scripted(
            [_FakeResponse("   "), _FakeResponse(valid_payload)]
        )
        print(f"  调用 {fake.chat.completions.calls} 次 -> {retried}")
        if fake.chat.completions.calls != 2 or len(retried) != 1:
            failures.append("空 content 没有触发重试")

        print("\n=== partial 不使用（finish_reason=length）===")
        fake, partial = await run_scripted(
            [_FakeResponse(valid_payload, finish_reason="length")]
        )
        print(f"  调用 {fake.chat.completions.calls} 次 -> {partial}")
        if fake.chat.completions.calls != 1 or partial != []:
            failures.append("partial 没有被丢弃，或被重试")

        print("\n=== 调用异常兜底 ===")
        fake, failed = await run_scripted([TimeoutError("boom")])
        print(f"  调用 {fake.chat.completions.calls} 次 -> {failed}")
        if fake.chat.completions.calls != 1 or failed != []:
            failures.append("API 异常没有兜底成空列表")

        print("\n=== choices 为空走重试 ===")
        fake, recovered = await run_scripted(
            [_FakeEmptyResponse(), _FakeResponse(valid_payload)]
        )
        print(f"  调用 {fake.chat.completions.calls} 次 -> {recovered}")
        if fake.chat.completions.calls != 2 or len(recovered) != 1:
            failures.append("choices 为空没有走重试")

        print("\n=== schema 不符耗尽重试 ===")
        fake, exhausted = await run_scripted([_FakeResponse('{"facts": "abc"}')] * 3)
        print(f"  调用 {fake.chat.completions.calls} 次 -> {exhausted}")
        if (
            fake.chat.completions.calls != profile.MAX_EXTRACT_ATTEMPTS
            or exhausted != []
        ):
            failures.append("schema 不符没有耗尽重试后返回空列表")

        print("\n=== 非法 turn_id 不发起调用 ===")
        fake, bad_turn = await run_scripted([_FakeResponse(valid_payload)], turn_id=0)
        print(f"  调用 {fake.chat.completions.calls} 次 -> {bad_turn}")
        if fake.chat.completions.calls != 0 or bad_turn != []:
            failures.append("非法 turn_id 仍发起了抽取调用")

        print("\n=== 调用参数（§6.2 第 1、3、4 条）===")
        fake, _ = await run_scripted([_FakeResponse(valid_payload)])
        kwargs = fake.chat.completions.kwargs[0]
        checks = {
            "temperature=0": kwargs.get("temperature") == 0,
            "max_tokens 显式设": isinstance(kwargs.get("max_tokens"), int),
            "response_format=json_object": kwargs.get("response_format")
            == {"type": "json_object"},
            "思考关闭": kwargs.get("extra_body") == {"thinking": {"type": "disabled"}},
            "prompt 含 json 与样例": "json" in kwargs["messages"][0]["content"]
            and "格式样例" in kwargs["messages"][0]["content"],
        }
        for label, ok in checks.items():
            print(f"  {label} -> {ok}")
        if not all(checks.values()):
            failures.append("调用参数不符合 §6.2")

        print("\n=== 真实抽取（DeepSeek 非思考 JSON，不写库）===")
        records.clear()
        turn_text = (
            "我叫阿哲，在武汉做后端工程师，最喜欢的水果是香蕉，对花生过敏。"
            "我妹妹在武汉读大学，我朋友小明喜欢打篮球。"
        )
        live = await profile.extract_facts(turn_text, 424242)
        for candidate in live:
            print(
                f"  {candidate.subject} | {candidate.predicate} | {candidate.object} | "
                f"turn={candidate.evidence_turn_id} | quote={candidate.evidence_quote!r}"
            )
        if not live:
            failures.append("真实抽取没有返回任何候选事实")
        for candidate in live:
            if candidate.predicate not in predicates.PREDICATES:
                failures.append(
                    f"真实抽取返回了词表外 predicate：{candidate.predicate}"
                )
            if (
                candidate.subject not in predicates.SUBJECTS
                and not candidate.subject.startswith(predicates.FRIEND_SUBJECT_PREFIX)
            ):
                failures.append(f"真实抽取返回了表外 subject：{candidate.subject}")
            if (
                candidate.evidence_turn_id != 424242
                or not candidate.evidence_quote
                or candidate.object != predicates.normalize_object(candidate.object)
            ):
                failures.append(f"真实抽取候选未满足证据/归一化约束：{candidate}")
        if not any("finish_reason=stop" in message for message in records):
            failures.append("日志里没有 finish_reason=stop")
        if not any(
            "reasoning_tokens=None" in message or "reasoning_tokens=0" in message
            for message in records
        ):
            failures.append("reasoning_tokens 不是缺省或 0（漏关思考）")
    finally:
        for item in watched:
            item.removeHandler(handler)
            item.setLevel(previous_levels[item])

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_resolve() -> int:
    failures: list[str] = []
    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = _Capture(level=logging.INFO)
    profile_logger = logging.getLogger("app.memory.profile")
    previous_level = profile_logger.level
    profile_logger.setLevel(logging.INFO)
    profile_logger.addHandler(handler)

    class _FakeMessage:
        def __init__(self, content: str) -> None:
            self.content = content

    class _FakeChoice:
        def __init__(self, content: str, finish_reason: str = "stop") -> None:
            self.message = _FakeMessage(content)
            self.finish_reason = finish_reason

    class _FakeResponse:
        def __init__(self, content: str, finish_reason: str = "stop") -> None:
            self.choices = [_FakeChoice(content, finish_reason)]
            self.usage = SimpleNamespace(completion_tokens_details=None)

    class _FakeEmptyResponse:
        def __init__(self) -> None:
            self.choices: list[Any] = []
            self.usage = SimpleNamespace(completion_tokens_details=None)

    class _ScriptedCompletions:
        def __init__(self, responses: list[Any]) -> None:
            self.responses = list(responses)
            self.calls = 0
            self.kwargs: list[dict] = []

        async def create(self, **kwargs: Any) -> Any:
            self.kwargs.append(kwargs)
            index = min(self.calls, len(self.responses) - 1)
            self.calls += 1
            item = self.responses[index]
            if isinstance(item, Exception):
                raise item
            return item

    class _FakeChat:
        def __init__(self, responses: list[Any]) -> None:
            self.completions = _ScriptedCompletions(responses)

    class _FakeClient:
        def __init__(self, responses: list[Any]) -> None:
            self.chat = _FakeChat(responses)

    async def rows_for(
        conn: AsyncConnection, predicate: str, obj: str
    ) -> list[tuple[Any, ...]]:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT id, status, supersedes_id, confirm_count, last_confirmed_at, "
                "retracted_at FROM facts WHERE subject = 'user' AND predicate = %s "
                "AND object = %s ORDER BY id",
                (predicate, obj),
            )
            return list(await cur.fetchall())

    def cand(subject: str, predicate: str, obj: str, quote: str, turn_id: int):
        return profile.FactCandidate(subject, predicate, obj, turn_id, quote)

    async def run_scripted_resolve(
        responses: list[Any],
        candidates: list[profile.FactCandidate],
    ) -> tuple[_FakeClient, profile.ResolveResult]:
        fake = _FakeClient(responses)
        original = profile.make_deepseek_client
        profile.make_deepseek_client = lambda cfg: fake
        try:
            async with connection() as conn:
                result = await profile.resolve(candidates, conn)
        finally:
            profile.make_deepseek_client = original
        return fake, result

    session_id: int | None = None
    turn_id = 0
    banana = "探针-香蕉"
    orange = "探针-橘子"
    apple = "探针-苹果"

    try:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES (%s) RETURNING id",
                ("resolve probe",),
            )
            session_id = (await cur.fetchone())[0]
            await cur.execute(
                "INSERT INTO turns (session_id, turn_index) VALUES (%s, 1) RETURNING id",
                (session_id,),
            )
            turn_id = (await cur.fetchone())[0]
        print(f"=== 准备样本 session={session_id} turn={turn_id} ===")

        async with connection() as conn:
            print("\n=== multi → ADD：我也喜欢橘子，不覆盖香蕉 ===")
            seed = await profile.resolve(
                [cand("user", "likes", banana, "我喜欢香蕉", turn_id)], conn
            )
            second = await profile.resolve(
                [cand("我", "喜欢", orange, "我也喜欢橘子", turn_id)], conn
            )
            banana_rows = await rows_for(conn, "likes", banana)
            orange_rows = await rows_for(conn, "likes", orange)
            print(
                f"  香蕉写入 actions={[(a.action, a.fact_id) for a in seed.actions]} "
                f"active={[r[0] for r in banana_rows if r[1] == 'active']}"
            )
            print(
                f"  橘子写入 actions={[(a.action, a.reason) for a in second.actions]} "
                f"active={[r[0] for r in orange_rows if r[1] == 'active']}"
            )
            if not (
                banana_rows
                and orange_rows
                and banana_rows[0][1] == "active"
                and orange_rows[0][1] == "active"
            ):
                failures.append("multi 追加后香蕉与橘子未同时 active")
            if any(a.action != "ADD" for a in second.actions):
                failures.append("multi 默认应为 ADD")
            banana_id = int(banana_rows[0][0])
            orange_id = int(orange_rows[0][0])

            print("\n=== 重复确认：upsert 刷新 confirm_count / last_confirmed_at ===")
            before_confirmed = banana_rows[0][4]
            before_count = int(banana_rows[0][3])
            await asyncio.sleep(0.05)
            confirmed = await profile.resolve(
                [cand("user", "likes", banana, "我又想起我喜欢香蕉", turn_id)], conn
            )
            after_rows = await rows_for(conn, "likes", banana)
            after_count = int(after_rows[0][3])
            after_confirmed = after_rows[0][4]
            print(
                f"  rows={len(after_rows)} confirm_count={before_count}->{after_count} "
                f"last_confirmed_at 刷新={after_confirmed > before_confirmed} "
                f"action={[(a.action, a.reason) for a in confirmed.actions]}"
            )
            if len(after_rows) != 1 or after_rows[0][0] != banana_id:
                failures.append("重复确认新增了行，不是 upsert")
            if (
                after_count != before_count + 1
                or not after_confirmed > before_confirmed
            ):
                failures.append("重复确认未刷新 confirm_count / last_confirmed_at")

            print("\n=== single → UPDATE：superseded + supersedes_id 版本链 ===")
            city_old = "探针-武汉"
            city_new = "探针-上海"
            city_seed = await profile.resolve(
                [cand("user", "city", city_old, "我住在武汉", turn_id)], conn
            )
            city_update = await profile.resolve(
                [cand("user", "city", city_new, "我搬到上海了", turn_id)], conn
            )
            old_rows = await rows_for(conn, "city", city_old)
            new_rows = await rows_for(conn, "city", city_new)
            print(
                f"  首次 actions={[(a.action, a.fact_id) for a in city_seed.actions]}；"
                f"冲突 actions={[(a.action, a.fact_id, a.superseded_id) for a in city_update.actions]}"
            )
            print(
                f"  旧 {old_rows[0][0]} status={old_rows[0][1]}；"
                f"新 {new_rows[0][0]} status={new_rows[0][1]} supersedes_id={new_rows[0][2]}"
            )
            if (
                old_rows[0][1] != "superseded"
                or new_rows[0][1] != "active"
                or new_rows[0][2] != old_rows[0][0]
                or city_update.updated_ids != [new_rows[0][0]]
            ):
                failures.append("single 冲突未产生 superseded + supersedes_id 版本链")

            print("\n=== 高精度否定 → DELETE 软删除 ===")
            apple_seed = await profile.resolve(
                [cand("user", "likes", apple, "我喜欢苹果", turn_id)], conn
            )
            apple_id = int((await rows_for(conn, "likes", apple))[0][0])
            deleted = await profile.resolve(
                [cand("user", "likes", apple, "我不吃苹果了", turn_id)], conn
            )
            apple_rows = await rows_for(conn, "likes", apple)
            print(
                f"  种子 active id={apple_seed.added_ids}；"
                f"否定后 status={apple_rows[0][1]} retracted_at={apple_rows[0][5]} "
                f"actions={[(a.action, a.fact_id) for a in deleted.actions]}"
            )
            if (
                apple_rows[0][1] != "retracted"
                or apple_rows[0][5] is None
                or deleted.deleted_ids != [apple_id]
            ):
                failures.append("高精度否定未把苹果置 retracted 且 retracted_at 非空")

            print(
                "\n=== 事务边界：resolve 写入随外层事务回滚（可并入 stage=done 同事务）==="
            )
            pear = "探针-梨"

            class _Rollback(Exception):
                pass

            try:
                async with connection() as rollback_conn:
                    try:
                        async with transaction(rollback_conn):
                            await profile.resolve(
                                [cand("user", "likes", pear, "我喜欢梨", turn_id)],
                                rollback_conn,
                            )
                            raise _Rollback
                    except _Rollback:
                        pass
                    pear_rows = await rows_for(rollback_conn, "likes", pear)
            except Exception as exc:  # noqa: BLE001 - 记录真实失败
                failures.append(f"事务回滚检查异常：{type(exc).__name__}: {exc}")
                pear_rows = []
            print(f"  外层事务回滚后梨的残留行数 = {len(pear_rows)}")
            if pear_rows:
                failures.append("resolve 自行提交了写入，未遵守外层事务")

            print("\n=== 复杂表达按轮批量 LLM 裁决（mock，一次调用处理全部候选）===")
            grapefruit = "探针-柚子"
            complex_candidates = [
                cand(
                    "user",
                    "likes",
                    orange,
                    "我不是不喜欢橘子，只是最近吃得少",
                    turn_id,
                ),
                cand(
                    "user",
                    "likes",
                    banana,
                    "我以前喜欢香蕉，但现在不吃香蕉了",
                    turn_id,
                ),
                cand(
                    "user",
                    "likes",
                    grapefruit,
                    "以前喜欢橘子，现在改喜欢柚子了",
                    turn_id,
                ),
            ]
            scripted = json.dumps(
                {
                    "decisions": [
                        {
                            "index": 0,
                            "action": "NOOP",
                            "target_id": None,
                            "reason": "少吃",
                        },
                        {
                            "index": 1,
                            "action": "DELETE",
                            "target_id": banana_id,
                            "reason": "现在不吃",
                        },
                        {
                            "index": 2,
                            "action": "UPDATE",
                            "target_id": orange_id,
                            "reason": "改喜欢柚子",
                        },
                    ]
                },
                ensure_ascii=False,
            )
            records.clear()
            fake, batch_result = await run_scripted_resolve(
                [_FakeResponse(scripted)], complex_candidates
            )
            print(
                f"  调用次数={fake.chat.completions.calls} "
                f"actions={[(a.action, a.source, a.fact_id, a.superseded_id) for a in batch_result.actions]}"
            )
            if fake.chat.completions.calls != 1:
                failures.append(
                    f"复杂候选未按轮批量：期望 1 次调用，实际 {fake.chat.completions.calls}"
                )
            kwargs = fake.chat.completions.kwargs[0]
            param_checks = {
                "temperature=0": kwargs.get("temperature") == 0,
                "max_tokens 显式设": isinstance(kwargs.get("max_tokens"), int),
                "response_format=json_object": kwargs.get("response_format")
                == {"type": "json_object"},
                "思考关闭": kwargs.get("extra_body")
                == {"thinking": {"type": "disabled"}},
                "prompt 含 json 与全部候选": "json" in kwargs["messages"][0]["content"]
                and all(
                    f"[{index}]" in kwargs["messages"][0]["content"]
                    for index in range(len(complex_candidates))
                ),
            }
            for label, ok in param_checks.items():
                print(f"  {label} -> {ok}")
            if not all(param_checks.values()):
                failures.append("复杂裁决调用参数不符合 §6.2 / 批量要求")
            async with connection() as verify_conn:
                banana_after = await rows_for(verify_conn, "likes", banana)
                orange_after = await rows_for(verify_conn, "likes", orange)
                grapefruit_after = await rows_for(verify_conn, "likes", grapefruit)
            print(
                f"  LLM DELETE 香蕉={banana_after[0][1]}；"
                f"LLM UPDATE 橘子={orange_after[0][1]} -> 柚子="
                f"{grapefruit_after[0][1]} supersedes_id={grapefruit_after[0][2]}"
            )
            if (
                orange_after[0][1] != "superseded"
                or banana_after[0][1] != "retracted"
                or grapefruit_after[0][1] != "active"
                or grapefruit_after[0][2] != orange_id
            ):
                failures.append("批量 LLM 裁决的 DELETE / UPDATE 未正确落库")

            print("\n=== 空 content 重试 + 非法 target_id 降级 NOOP ===")
            apricot = "探针-杏"
            valid_decision = json.dumps(
                {"decisions": [{"index": 0, "action": "ADD", "target_id": None}]}
            )
            fake, retried = await run_scripted_resolve(
                [_FakeResponse("   "), _FakeResponse(valid_decision)],
                [cand("user", "likes", apricot, "我不太喜欢杏", turn_id)],
            )
            print(
                f"  空 content 重试调用 {fake.chat.completions.calls} 次 -> "
                f"{[(a.action, a.fact_id) for a in retried.actions]}"
            )
            if fake.chat.completions.calls != 2 or not retried.added_ids:
                failures.append("空 content 未重试成功")
            bad_target = json.dumps(
                {
                    "decisions": [
                        {
                            "index": 0,
                            "action": "DELETE",
                            "target_id": 999_999_999,
                            "reason": "bad",
                        }
                    ]
                }
            )
            fake, downgraded = await run_scripted_resolve(
                [_FakeResponse(bad_target)],
                [cand("user", "likes", "探针-不存在", "我不太喜欢不存在", turn_id)],
            )
            print(
                f"  非法 target_id -> "
                f"{[(a.action, a.fact_id, a.reason) for a in downgraded.actions]}"
            )
            if [a.action for a in downgraded.actions] != ["NOOP"]:
                failures.append("非法 target_id 未降级 NOOP")

            print("\n=== LLM 裁决失败：抛 ResolveError 并回滚 ===")
            peach = "探针-桃子"
            original_client = profile.make_deepseek_client
            fake = _FakeClient([TimeoutError("boom")])
            profile.make_deepseek_client = lambda cfg: fake
            try:
                async with connection() as failure_conn:
                    try:
                        await profile.resolve(
                            [cand("user", "likes", peach, "我不太喜欢桃子", turn_id)],
                            failure_conn,
                        )
                        raised = "未抛错（异常）"
                    except profile.ResolveError:
                        raised = "ResolveError"
                    peach_rows = await rows_for(failure_conn, "likes", peach)
            finally:
                profile.make_deepseek_client = original_client
            print(f"  异常结果={raised}；桃子残留行数={len(peach_rows)}")
            if raised != "ResolveError" or peach_rows:
                failures.append("LLM 裁决失败未抛 ResolveError 或未回滚")

            print("\n=== 真实批量裁决（DeepSeek 非思考 JSON）===")
            records.clear()
            mint = "探针-薄荷"
            mango = "探针-芒果"
            live_candidates = [
                cand("user", "likes", mint, "我不太喜欢薄荷", turn_id),
                cand("user", "likes", mango, "以前喜欢芒果，现在不喜欢了", turn_id),
            ]
            async with connection() as live_conn:
                live_result = await profile.resolve(live_candidates, live_conn)
            for action, live_candidate in zip(
                live_result.actions, live_candidates, strict=False
            ):
                print(
                    f"  action={action.action} source={action.source} "
                    f"fact_id={action.fact_id} object={live_candidate.object} "
                    f"reason={action.reason}"
                )
            if len(live_result.actions) != len(live_candidates):
                failures.append(
                    f"真实裁决返回 {len(live_result.actions)} 个动作，"
                    f"期望 {len(live_candidates)}"
                )
            if not any("finish_reason=stop" in message for message in records):
                failures.append("日志里没有 finish_reason=stop")
            if not any(
                "reasoning_tokens=None" in message or "reasoning_tokens=0" in message
                for message in records
            ):
                failures.append("reasoning_tokens 不是缺省或 0（漏关思考）")
    finally:
        profile_logger.removeHandler(handler)
        profile_logger.setLevel(previous_level)
        if session_id is not None:
            async with connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "UPDATE facts SET supersedes_id = NULL WHERE evidence_turn_id = %s",
                    (turn_id,),
                )
                await cur.execute(
                    "DELETE FROM facts WHERE evidence_turn_id = %s", (turn_id,)
                )
                await cur.execute("DELETE FROM sessions WHERE id = %s", (session_id,))
                await cur.execute(
                    "SELECT count(*) FROM facts WHERE evidence_turn_id = %s", (turn_id,)
                )
                residue = (await cur.fetchone())[0]
            print(f"\n  cleanup：探针 facts 残留 {residue} 行，session 已删除")

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_fact_index() -> int:
    cfg = get_settings()
    failures: list[str] = []
    client = make_milvus_client(cfg)
    session_id: int | None = None
    turn_id = 0
    expected_created_at = 0
    probe_fact_ids: list[int] = []
    prefix = "探针fi-"
    prefix_pattern = f"{prefix}%"
    probe_title = "fact_index probe"

    def query_rows(ids: list[int]) -> list[dict]:
        if not ids:
            return []
        return list(
            client.query(
                collection_name=cfg.milvus_collection,
                filter=f"pk in {ids}",
                output_fields=[
                    "pk",
                    "kind",
                    "text",
                    "text_raw",
                    "session_id",
                    "turn_id",
                    "created_at",
                ],
                consistency_level="Strong",
            )
        )

    def cand(subject: str, predicate: str, obj: str, quote: str):
        return profile.FactCandidate(subject, predicate, obj, turn_id, quote)

    def row_matches(row: dict, fact_id: int, predicate: str, obj: str) -> bool:
        want = render_fact("user", predicate, obj)
        return (
            row.get("kind") == "fact"
            and int(row["pk"]) == fact_id
            and row.get("text") == want
            and row.get("text_raw") == build_text_raw(want)
            and int(row["session_id"]) == session_id
            and int(row["turn_id"]) == turn_id
            and int(row["created_at"]) == expected_created_at
        )

    try:
        print("=== 清理上次失败残留的 fact_index 探针数据 ===")
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM facts WHERE object LIKE %s", (prefix_pattern,)
            )
            stale_fact_ids = {int(row[0]) for row in await cur.fetchall()}
            await cur.execute(
                "SELECT id FROM sessions WHERE title = %s", (probe_title,)
            )
            stale_session_ids = [int(row[0]) for row in await cur.fetchall()]
            if stale_session_ids:
                await cur.execute(
                    "SELECT id FROM facts WHERE evidence_turn_id IN "
                    "(SELECT id FROM turns WHERE session_id = ANY(%s))",
                    (stale_session_ids,),
                )
                stale_fact_ids.update(int(row[0]) for row in await cur.fetchall())
            if stale_fact_ids:
                stale_ids = sorted(stale_fact_ids)
                client.delete(cfg.milvus_collection, ids=stale_ids)
                await cur.execute(
                    "UPDATE facts SET supersedes_id = NULL "
                    "WHERE id = ANY(%s) OR supersedes_id = ANY(%s)",
                    (stale_ids, stale_ids),
                )
                await cur.execute("DELETE FROM facts WHERE id = ANY(%s)", (stale_ids,))
                probe_fact_ids.extend(stale_ids)
            if stale_session_ids:
                await cur.execute(
                    "DELETE FROM sessions WHERE id = ANY(%s)", (stale_session_ids,)
                )
        print(
            f"  上次残留：facts={len(stale_fact_ids)} "
            f"sessions={len(stale_session_ids)} 已清理"
        )

        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES (%s) RETURNING id",
                (probe_title,),
            )
            session_id = (await cur.fetchone())[0]
            await cur.execute(
                "INSERT INTO turns (session_id, turn_index, created_at) "
                "VALUES (%s, 1, TIMESTAMPTZ '2026-12-15 10:00:00.123456+00') "
                "RETURNING id, created_at",
                (session_id,),
            )
            turn_id, turn_created_at = await cur.fetchone()
            expected_created_at = int(turn_created_at.timestamp())
        print(
            f"=== 准备样本 session={session_id} turn={turn_id} "
            f"expected_created_at={expected_created_at} ==="
        )

        banana = f"{prefix}香蕉"
        apple = f"{prefix}苹果"
        async with connection() as conn:
            banana_res = await profile.resolve(
                [cand("user", "likes", banana, "我喜欢香蕉")], conn
            )
            apple_res = await profile.resolve(
                [cand("user", "likes", apple, "我喜欢苹果")], conn
            )
        banana_id = banana_res.added_ids[0]
        apple_id = apple_res.added_ids[0]
        probe_fact_ids.extend([banana_id, apple_id])

        print("\n=== active facts → render_fact + embed + Milvus upsert ===")
        indexed = await profile.index_facts([banana_id, apple_id])
        rows = query_rows([banana_id, apple_id])
        by_pk = {int(row["pk"]): row for row in rows}
        print(
            f"  index_facts 返回={indexed} Milvus 行数={len(rows)} pks={sorted(by_pk)}"
        )
        for fid, obj in ((banana_id, banana), (apple_id, apple)):
            row = by_pk.get(fid)
            print(
                f"  pk={fid} kind={row['kind'] if row else None} "
                f"text={row['text'] if row else None!r} "
                f"created_at={row['created_at'] if row else None}"
            )
            if row is None or not row_matches(row, fid, "likes", obj):
                failures.append(f"active fact {fid} 未按契约出现在 Milvus")
        if indexed != 2:
            failures.append(f"index_facts 返回 {indexed}，期望 2")

        print("\n=== 重复 index：upsert 不产生重复实体 ===")
        repeated = await profile.index_facts([banana_id, apple_id])
        rows_after = query_rows([banana_id, apple_id])
        pk_counts = [int(row["pk"]) for row in rows_after]
        print(
            f"  重复 index_facts 返回={repeated} 行数={len(rows_after)} "
            f"pk 列表={sorted(pk_counts)}"
        )
        if (
            repeated != 2
            or len(rows_after) != 2
            or set(pk_counts)
            != {
                banana_id,
                apple_id,
            }
        ):
            failures.append("重复 index 产生了重复实体或返回计数错误")

        print("\n=== retracted fact → delete by pk（幂等）===")
        async with connection() as conn:
            retract_res = await profile.resolve(
                [cand("user", "likes", apple, "我不吃苹果了")], conn
            )
        if retract_res.deleted_ids != [apple_id]:
            failures.append("否定消解未把苹果置 retracted")
        removed = await profile.index_facts([apple_id])
        apple_rows = query_rows([apple_id])
        removed_again = await profile.index_facts([apple_id])
        apple_rows_again = query_rows([apple_id])
        print(
            f"  首次 delete 返回={removed} 剩余={len(apple_rows)}；"
            f"重复 delete 返回={removed_again} 剩余={len(apple_rows_again)}"
        )
        if removed != 0 or apple_rows or removed_again != 0 or apple_rows_again:
            failures.append("retracted fact 未被 delete by pk 幂等移除")

        print("\n=== superseded fact → delete by pk；新 active → upsert ===")
        city_old = f"{prefix}成都"
        city_new = f"{prefix}重庆"
        async with connection() as conn:
            old_res = await profile.resolve(
                [cand("user", "city", city_old, "我住在成都")], conn
            )
        old_id = old_res.added_ids[0]
        probe_fact_ids.append(old_id)
        old_indexed = await profile.index_facts([old_id])
        old_before = query_rows([old_id])
        async with connection() as conn:
            new_res = await profile.resolve(
                [cand("user", "city", city_new, "我搬到重庆了")], conn
            )
        new_id = new_res.updated_ids[0]
        probe_fact_ids.append(new_id)
        superseded = await profile.index_facts([old_id, new_id])
        old_after = query_rows([old_id])
        new_after = query_rows([new_id])
        new_ok = bool(new_after) and row_matches(new_after[0], new_id, "city", city_new)
        print(
            f"  旧 index 返回={old_indexed} 旧条存在={bool(old_before)}；"
            f"supersede 后返回={superseded} 旧条剩余={len(old_after)} "
            f"新条存在={bool(new_after)} 新条文本={new_after[0]['text'] if new_after else None!r}"
        )
        if (
            old_indexed != 1
            or not old_before
            or superseded != 1
            or old_after
            or not new_ok
        ):
            failures.append("superseded 旧条未删除或新 active 条未正确 upsert")
    finally:
        cleanup_fact_ids: set[int] = set(probe_fact_ids)
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM facts WHERE evidence_turn_id = %s OR object LIKE %s",
                (turn_id, prefix_pattern),
            )
            cleanup_fact_ids.update(int(row[0]) for row in await cur.fetchall())
            if cleanup_fact_ids:
                cleanup_ids = sorted(cleanup_fact_ids)
                await cur.execute(
                    "UPDATE facts SET supersedes_id = NULL "
                    "WHERE id = ANY(%s) OR supersedes_id = ANY(%s)",
                    (cleanup_ids, cleanup_ids),
                )
                await cur.execute(
                    "DELETE FROM facts WHERE id = ANY(%s)", (cleanup_ids,)
                )
            await cur.execute(
                "DELETE FROM sessions WHERE id = %s OR title = %s",
                (session_id if session_id is not None else -1, probe_title),
            )
            await cur.execute(
                "SELECT count(*) FROM facts WHERE evidence_turn_id = %s "
                "OR object LIKE %s",
                (turn_id, prefix_pattern),
            )
            residue = (await cur.fetchone())[0]
        if cleanup_fact_ids:
            client.delete(cfg.milvus_collection, ids=sorted(cleanup_fact_ids))
        milvus_residue = (
            query_rows(sorted(cleanup_fact_ids)) if cleanup_fact_ids else []
        )
        print(
            f"\n  cleanup：PG 探针 facts 残留 {residue} 行，"
            f"Milvus 探针 fact 残留 {len(milvus_residue)} 条，session 已删除"
        )
        if residue or milvus_residue:
            failures.append(
                f"探针清理不完整：PG={residue} Milvus={len(milvus_residue)}"
            )

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_short_term() -> int:
    cfg = get_settings()
    failures: list[str] = []
    records: list[str] = []
    session_ids: list[int] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = _Capture(level=logging.INFO)
    short_term_logger = logging.getLogger("app.memory.short_term")
    previous_level = short_term_logger.level
    short_term_logger.setLevel(logging.INFO)
    short_term_logger.addHandler(handler)

    class _FakeMessage:
        def __init__(self, content: str) -> None:
            self.content = content

    class _FakeChoice:
        def __init__(self, content: str, finish_reason: str = "stop") -> None:
            self.message = _FakeMessage(content)
            self.finish_reason = finish_reason

    class _FakeResponse:
        def __init__(
            self,
            content: str,
            finish_reason: str = "stop",
            completion_tokens: int = 80,
        ) -> None:
            self.choices = [_FakeChoice(content, finish_reason)]
            self.usage = SimpleNamespace(
                completion_tokens_details=None,
                completion_tokens=completion_tokens,
            )

    class _ScriptedCompletions:
        def __init__(self, responses: list[Any]) -> None:
            self.responses = list(responses)
            self.calls = 0
            self.kwargs: list[dict] = []

        async def create(self, **kwargs: Any) -> Any:
            self.kwargs.append(kwargs)
            index = min(self.calls, len(self.responses) - 1)
            self.calls += 1
            item = self.responses[index]
            if isinstance(item, Exception):
                raise item
            return item

    class _FakeChat:
        def __init__(self, responses: list[Any]) -> None:
            self.completions = _ScriptedCompletions(responses)

    class _FakeClient:
        def __init__(self, responses: list[Any]) -> None:
            self.chat = _FakeChat(responses)

    async def scripted(
        session_id: int,
        responses: list[Any],
    ):
        fake = _FakeClient(responses)
        original = short_term.make_deepseek_client
        short_term.make_deepseek_client = lambda cfg: fake
        try:
            result = await short_term.maybe_summarize(session_id)
        finally:
            short_term.make_deepseek_client = original
        return fake, result

    def payload(tag: str) -> str:
        return json.dumps(
            {
                "topic": f"模拟话题{tag}",
                "open_items": f"未决{tag}",
                "tone": f"情绪{tag}",
            },
            ensure_ascii=False,
        )

    def user_text(index: int) -> str:
        return f"ST_USER_{index} 我们讨论话题{index}"

    def assistant_text(index: int) -> str:
        return f"ST_ASSISTANT_{index} 已记录内容{index}"

    async def add_turns(session_id: int, start: int, count: int) -> None:
        async with connection() as conn, conn.cursor() as cur:
            for index in range(start, start + count):
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index) "
                    "VALUES (%s, %s) RETURNING id",
                    (session_id, index),
                )
                tid = (await cur.fetchone())[0]
                await cur.execute(
                    "INSERT INTO messages (turn_id, role, content) "
                    "VALUES (%s, 'user', %s), (%s, 'assistant', %s)",
                    (tid, user_text(index), tid, assistant_text(index)),
                )

    async def create_session(title: str, turns: int) -> int:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES (%s) RETURNING id",
                (title,),
            )
            sid = int((await cur.fetchone())[0])
        session_ids.append(sid)
        await add_turns(sid, 1, turns)
        return sid

    async def summary_rows(session_id: int) -> list[tuple]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT version, range_start, range_end, topic, open_items, tone, "
                "stale FROM summaries WHERE session_id = %s ORDER BY version",
                (session_id,),
            )
            return list(await cur.fetchall())

    try:
        session_id = await create_session("short_term probe", 11)
        print(f"=== 样本 session={session_id} 初始 11 轮 ===")

        print("\n=== 攒够 4 轮溢出才触发摘要 ===")
        fake, early = await scripted(session_id, [TimeoutError("不应调用")])
        print(
            f"  11 轮（溢出 3 轮）：result={early} "
            f"调用次数={fake.chat.completions.calls}"
        )
        if early is not None or fake.chat.completions.calls != 0:
            failures.append("溢出未攒够 4 轮时不应调用 LLM")

        await add_turns(session_id, 12, 1)
        records.clear()
        live = await short_term.maybe_summarize(session_id)
        print(
            f"  12 轮（溢出 4 轮）真实摘要：version={live.version if live else None} "
            f"range={live.range_start if live else None}-{live.range_end if live else None} "
            f"topic={live.topic if live else None!r} "
            f"open_items={live.open_items if live else None!r} "
            f"tone={live.tone if live else None!r}"
        )
        if (
            live is None
            or live.version != 1
            or (live.range_start, live.range_end) != (1, 4)
            or not (live.topic and live.open_items and live.tone)
        ):
            failures.append("首次摘要未生成或 version/range/三段字段不符")
        attempt_logs = [msg for msg in records if "summarize attempt=" in msg]
        token_matches = [
            int(match.group(1))
            for msg in attempt_logs
            if "completion_tokens=" in msg
            and (match := re.search(r"completion_tokens=(\d+)", msg))
        ]
        print(
            f"  真实调用日志：finish_reason=stop={any('finish_reason=stop' in m for m in attempt_logs)} "
            f"reasoning_tokens 缺省/0="
            f"{any('reasoning_tokens=None' in m or 'reasoning_tokens=0' in m for m in attempt_logs)} "
            f"completion_tokens={token_matches}"
        )
        if not any("finish_reason=stop" in msg for msg in attempt_logs):
            failures.append("真实摘要日志里没有 finish_reason=stop")
        if not any(
            "reasoning_tokens=None" in msg or "reasoning_tokens=0" in msg
            for msg in attempt_logs
        ):
            failures.append("真实摘要 reasoning_tokens 不是缺省或 0（漏关思考）")
        if not token_matches or any(
            tokens > cfg.summary_max_tokens for tokens in token_matches
        ):
            failures.append(
                f"真实摘要 completion_tokens 超过 {cfg.summary_max_tokens} 或缺失"
            )
        rows = await summary_rows(session_id)
        print(f"  summaries 行数={len(rows)} 首行={rows[0][:3] if rows else None}")
        if len(rows) != 1 or rows[0][:3] != (1, 1, 4) or rows[0][6]:
            failures.append("summaries 首行 version/range/stale 不符")

        print("\n=== 相同轮数重复调用不重摘 ===")
        fake, again = await scripted(session_id, [TimeoutError("不应调用")])
        print(f"  再调用 result={again} 调用次数={fake.chat.completions.calls}")
        if again is not None or fake.chat.completions.calls != 0:
            failures.append("相同溢出进度重复调用又生成了摘要")

        print("\n=== 滚动摘要：增量合并上一版 + 输入含新压缩轮次原文 ===")
        await add_turns(session_id, 13, 3)
        fake, early_again = await scripted(session_id, [TimeoutError("不应调用")])
        print(
            f"  15 轮（新增溢出 3 轮）：result={early_again} "
            f"调用次数={fake.chat.completions.calls}"
        )
        if early_again is not None or fake.chat.completions.calls != 0:
            failures.append("新增溢出不足 4 轮时不应触发摘要")

        await add_turns(session_id, 16, 1)
        records.clear()
        fake_v2, v2 = await scripted(session_id, [_FakeResponse(payload("v2"))])
        kwargs_v2 = fake_v2.chat.completions.kwargs[0]
        prompt_v2 = kwargs_v2["messages"][0]["content"]
        print(
            f"  16 轮 模拟摘要 v2：version={v2.version if v2 else None} "
            f"range={v2.range_start if v2 else None}-{v2.range_end if v2 else None} "
            f"调用次数={fake_v2.chat.completions.calls}"
        )
        prompt_ok_v2 = (
            user_text(5) in prompt_v2
            and assistant_text(8) in prompt_v2
            and user_text(4) not in prompt_v2
            and live.topic in prompt_v2
            and live.open_items in prompt_v2
            and live.tone in prompt_v2
        )
        print(
            f"  prompt 含第 5~8 轮原文={user_text(5) in prompt_v2 and assistant_text(8) in prompt_v2} "
            f"含上一版摘要={live.topic in prompt_v2} "
            f"不含窗口内第 4 轮原文={user_text(4) not in prompt_v2}"
        )
        if (
            v2 is None
            or v2.version != 2
            or (v2.range_start, v2.range_end) != (1, 8)
            or not prompt_ok_v2
        ):
            failures.append("增量滚动摘要 prompt/range/version 不符")
        param_checks = {
            "temperature=0": kwargs_v2.get("temperature") == 0,
            "max_tokens=SUMMARY_MAX_TOKENS": kwargs_v2.get("max_tokens")
            == cfg.summary_max_tokens,
            "response_format=json_object": kwargs_v2.get("response_format")
            == {"type": "json_object"},
            "思考关闭": kwargs_v2.get("extra_body")
            == {"thinking": {"type": "disabled"}},
            "prompt 含 json 与不重述 facts": "json" in prompt_v2
            and "不重述长期档案 facts" in prompt_v2,
        }
        for label, ok in param_checks.items():
            print(f"  {label} -> {ok}")
        if not all(param_checks.values()):
            failures.append("摘要调用参数不符合 §6.2 / 限长要求")
        if not any("full_refresh=False" in msg for msg in records):
            failures.append("日志里缺少 full_refresh=False")

        for turn_start, tag, expected_end in ((17, "v3", 12), (21, "v4", 16)):
            await add_turns(session_id, turn_start, 4)
            _, result = await scripted(session_id, [_FakeResponse(payload(tag))])
            if (
                result is None
                or result.version != expected_end // 4
                or (result.range_start, result.range_end) != (1, expected_end)
            ):
                failures.append(f"{tag} 摘要 version/range 不符")

        await add_turns(session_id, 25, 4)
        records.clear()
        fake_v5, v5 = await scripted(session_id, [_FakeResponse(payload("v5"))])
        prompt_v5 = fake_v5.chat.completions.kwargs[0]["messages"][0]["content"]
        print(
            f"  第 5 次摘要：version={v5.version if v5 else None} "
            f"range={v5.range_start if v5 else None}-{v5.range_end if v5 else None} "
            f"全量重摘日志={any('full_refresh=True' in m for m in records)}"
        )
        full_ok = (
            user_text(1) in prompt_v5
            and assistant_text(20) in prompt_v5
            and "模拟话题v4" not in prompt_v5
            and "未决v4" not in prompt_v5
            and "情绪v4" not in prompt_v5
        )
        print(
            f"  v5 prompt 含第 1~20 轮原文={user_text(1) in prompt_v5 and assistant_text(20) in prompt_v5} "
            f"不含上一版摘要={'模拟话题v4' not in prompt_v5}"
        )
        if (
            v5 is None
            or v5.version != 5
            or (v5.range_start, v5.range_end) != (1, 20)
            or not full_ok
            or not any("full_refresh=True" in msg for msg in records)
        ):
            failures.append("第 5 次未按全量重摘（原文 1~20、不带上一版摘要）")

        rows = await summary_rows(session_id)
        expected_ranges = [
            (1, 1, 4),
            (2, 1, 8),
            (3, 1, 12),
            (4, 1, 16),
            (5, 1, 20),
        ]
        actual_ranges = [tuple(row[:3]) for row in rows]
        print(f"  summaries 全部行 version/range={actual_ranges}")
        if actual_ranges != expected_ranges or any(row[6] for row in rows):
            failures.append("summaries 版本链或 range 不正确 / stale 非 false")

        print("\n=== 上一版 stale → 强制全量重摘（不滚动旧摘要）===")
        stale_session = await create_session("short_term stale probe", 16)
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO summaries (session_id, version, range_start, "
                "range_end, topic, open_items, tone, stale) "
                "VALUES (%s, 1, 1, 4, '旧stale话题', '旧stale未决', "
                "'旧stale情绪', true)",
                (stale_session,),
            )
        records.clear()
        fake_stale, stale_result = await scripted(
            stale_session, [_FakeResponse(payload("stale-v2"))]
        )
        stale_prompt = fake_stale.chat.completions.kwargs[0]["messages"][0]["content"]
        stale_logged = any("full_refresh=True" in msg for msg in records)
        stale_ok = (
            stale_result is not None
            and stale_result.version == 2
            and (stale_result.range_start, stale_result.range_end) == (1, 8)
            and user_text(1) in stale_prompt
            and assistant_text(8) in stale_prompt
            and "旧stale话题" not in stale_prompt
            and "旧stale未决" not in stale_prompt
            and "旧stale情绪" not in stale_prompt
            and stale_logged
        )
        print(
            f"  version={stale_result.version if stale_result else None} "
            f"range={stale_result.range_start if stale_result else None}-"
            f"{stale_result.range_end if stale_result else None} "
            f"用原文重摘={user_text(1) in stale_prompt} "
            f"丢弃旧 stale 摘要={'旧stale话题' not in stale_prompt} "
            f"full_refresh=True={stale_logged}"
        )
        if not stale_ok:
            failures.append("上一版 stale 时未强制全量重摘（会滚入已撤回事实）")

        print("\n=== 窗口：最近 8 轮完整原文（16 条）===")
        window = await short_term.build_window(session_id)
        turn_indices = [message.turn_index for message in window]
        role_counts = {
            role: sum(1 for message in window if message.role == role)
            for role in ("user", "assistant")
        }
        print(
            f"  消息数={len(window)} 轮次={sorted(set(turn_indices))} "
            f"角色计数={role_counts}"
        )
        if (
            len(window) != 16
            or sorted(set(turn_indices)) != list(range(21, 29))
            or role_counts != {"user": 8, "assistant": 8}
            or window[0].content != user_text(21)
            or window[-1].content != assistant_text(28)
        ):
            failures.append("窗口不是最近 8 轮（16 条）完整原文或顺序不对")

        print("\n=== 与调用方同事务（外层回滚时摘要写入一并回滚）===")
        rollback_session = await create_session("short_term rollback probe", 12)

        class _Rollback(Exception):
            pass

        draft = None
        fake_tx = None
        try:
            fake_tx = _FakeClient([_FakeResponse(payload("TX"))])
            original_client = short_term.make_deepseek_client
            short_term.make_deepseek_client = lambda cfg: fake_tx
            try:
                draft = await short_term.prepare_summary(rollback_session)
            finally:
                short_term.make_deepseek_client = original_client
            async with connection() as rb_conn:
                try:
                    async with transaction(rb_conn):
                        if draft is not None:
                            await short_term.persist_summary(rb_conn, draft)
                        raise _Rollback
                except _Rollback:
                    pass
                tx_rows = await summary_rows(rollback_session)
        except Exception as exc:  # noqa: BLE001 - 记录真实失败
            failures.append(f"同事务回滚检查异常：{type(exc).__name__}: {exc}")
            tx_rows = []
        print(
            f"  事务外生成调用了 LLM={bool(fake_tx and fake_tx.chat.completions.calls == 1)}"
            f" draft={draft is not None}；回滚后 summaries 残留={len(tx_rows)}"
        )
        if (
            tx_rows
            or draft is None
            or not fake_tx
            or fake_tx.chat.completions.calls != 1
        ):
            failures.append("persist_summary(conn=...) 未遵守外层事务回滚")
    finally:
        short_term_logger.removeHandler(handler)
        short_term_logger.setLevel(previous_level)
        if session_ids:
            async with connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM sessions WHERE id = ANY(%s)", (session_ids,)
                )
                await cur.execute(
                    "SELECT count(*) FROM summaries WHERE session_id = ANY(%s)",
                    (session_ids,),
                )
                summary_residue = (await cur.fetchone())[0]
                await cur.execute(
                    "SELECT count(*) FROM turns WHERE session_id = ANY(%s)",
                    (session_ids,),
                )
                turn_residue = (await cur.fetchone())[0]
            print(
                f"\n  cleanup：摘要残留 {summary_residue} 行、turn 残留 {turn_residue} 行，"
                f"sessions 已删除"
            )
            if summary_residue or turn_residue:
                failures.append(
                    f"探针清理不完整：summaries={summary_residue} turns={turn_residue}"
                )

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_reflection() -> int:
    failures: list[str] = []
    records: list[str] = []
    session_ids: list[int] = []
    fact_ids: set[int] = set()
    prefix = "探针rf-"
    prefix_pattern = f"{prefix}%"
    probe_titles = (
        "reflection probe",
        "reflection stale probe",
        "reflection rollback probe",
        "reflection facts probe",
    )

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = _Capture(level=logging.INFO)
    reflection_logger = logging.getLogger("app.memory.reflection")
    previous_level = reflection_logger.level
    reflection_logger.setLevel(logging.INFO)
    reflection_logger.addHandler(handler)

    class _FakeMessage:
        def __init__(self, content: str) -> None:
            self.content = content

    class _FakeChoice:
        def __init__(self, content: str, finish_reason: str = "stop") -> None:
            self.message = _FakeMessage(content)
            self.finish_reason = finish_reason

    class _FakeResponse:
        def __init__(
            self,
            content: str,
            finish_reason: str = "stop",
            completion_tokens: int = 80,
        ) -> None:
            self.choices = [_FakeChoice(content, finish_reason)]
            self.usage = SimpleNamespace(
                completion_tokens_details=None,
                completion_tokens=completion_tokens,
            )

    class _ScriptedCompletions:
        def __init__(self, responses: list[Any]) -> None:
            self.responses = list(responses)
            self.calls = 0
            self.kwargs: list[dict] = []

        async def create(self, **kwargs: Any) -> Any:
            self.kwargs.append(kwargs)
            index = min(self.calls, len(self.responses) - 1)
            self.calls += 1
            item = self.responses[index]
            if isinstance(item, Exception):
                raise item
            return item

    class _FakeChat:
        def __init__(self, responses: list[Any]) -> None:
            self.completions = _ScriptedCompletions(responses)

    class _FakeClient:
        def __init__(self, responses: list[Any]) -> None:
            self.chat = _FakeChat(responses)

    async def scripted(session_id: int, responses: list[Any]):
        fake = _FakeClient(responses)
        original = reflection.make_deepseek_client
        reflection.make_deepseek_client = lambda cfg: fake
        try:
            result = await reflection.maybe_reflect(session_id)
        finally:
            reflection.make_deepseek_client = original
        return fake, result

    def payload(tag: str) -> str:
        return json.dumps({"content": f"模拟画像{tag}"}, ensure_ascii=False)

    def user_text(index: int) -> str:
        return f"RF_USER_{index} 记录讨论{index}"

    def assistant_text(index: int) -> str:
        return f"RF_ASSISTANT_{index} 已回应{index}"

    async def add_turns(session_id: int, start: int, count: int) -> None:
        async with connection() as conn, conn.cursor() as cur:
            for index in range(start, start + count):
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index) "
                    "VALUES (%s, %s) RETURNING id",
                    (session_id, index),
                )
                tid = (await cur.fetchone())[0]
                await cur.execute(
                    "INSERT INTO messages (turn_id, role, content) "
                    "VALUES (%s, 'user', %s), (%s, 'assistant', %s)",
                    (tid, user_text(index), tid, assistant_text(index)),
                )

    async def create_session(title: str, turns: int) -> int:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES (%s) RETURNING id",
                (title,),
            )
            sid = int((await cur.fetchone())[0])
        session_ids.append(sid)
        await add_turns(sid, 1, turns)
        return sid

    async def reflection_rows(session_id: int) -> list[tuple]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT version, range_start, range_end, content, stale "
                "FROM reflections WHERE session_id = %s ORDER BY version",
                (session_id,),
            )
            return list(await cur.fetchall())

    try:
        print("=== 清理上次残留的 reflection 探针数据 ===")
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM facts WHERE object LIKE %s", (prefix_pattern,)
            )
            old_fact_ids = [int(row[0]) for row in await cur.fetchall()]
            await cur.execute(
                "SELECT id FROM sessions WHERE title = ANY(%s)", (list(probe_titles),)
            )
            old_session_ids = [int(row[0]) for row in await cur.fetchall()]
            if old_fact_ids:
                await cur.execute(
                    "UPDATE facts SET supersedes_id = NULL "
                    "WHERE id = ANY(%s) OR supersedes_id = ANY(%s)",
                    (old_fact_ids, old_fact_ids),
                )
                await cur.execute(
                    "DELETE FROM facts WHERE id = ANY(%s)", (old_fact_ids,)
                )
            if old_session_ids:
                await cur.execute(
                    "DELETE FROM sessions WHERE id = ANY(%s)", (old_session_ids,)
                )
        print(
            f"  上次残留：facts={len(old_fact_ids)} sessions={len(old_session_ids)} 已清理"
        )

        print("\n=== 准备 active / retracted 档案事实 ===")
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES (%s) RETURNING id",
                ("reflection facts probe",),
            )
            facts_session = int((await cur.fetchone())[0])
        session_ids.append(facts_session)
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO turns (session_id, turn_index, created_at) "
                "VALUES (%s, 1, TIMESTAMPTZ '2026-12-15 10:00:00+00') RETURNING id",
                (facts_session,),
            )
            facts_turn_id = int((await cur.fetchone())[0])
        active_obj = f"{prefix}香蕉"
        retracted_obj = f"{prefix}苹果"
        async with connection() as conn:
            active_res = await profile.resolve(
                [
                    profile.FactCandidate(
                        "user", "likes", active_obj, facts_turn_id, "我喜欢探针香蕉"
                    )
                ],
                conn,
            )
            seed_res = await profile.resolve(
                [
                    profile.FactCandidate(
                        "user", "likes", retracted_obj, facts_turn_id, "我喜欢探针苹果"
                    )
                ],
                conn,
            )
            retract_res = await profile.resolve(
                [
                    profile.FactCandidate(
                        "user",
                        "likes",
                        retracted_obj,
                        facts_turn_id,
                        "我不吃探针苹果了",
                    )
                ],
                conn,
            )
        fact_ids.update(active_res.added_ids)
        fact_ids.update(seed_res.added_ids)
        fact_ids.update(retract_res.deleted_ids)
        active_fact = render_fact("user", "likes", active_obj)
        retracted_fact = render_fact("user", "likes", retracted_obj)
        print(f"  active fact={active_fact!r}；retracted fact={retracted_fact!r}")
        if not (active_res.added_ids and retract_res.deleted_ids):
            failures.append("准备 active / retracted 档案事实失败")

        print("\n=== 第 10 轮触发真实反思画像 ===")
        session_id = await create_session("reflection probe", 9)
        fake, early = await scripted(session_id, [TimeoutError("不应调用")])
        print(f"  9 轮：result={early} 调用次数={fake.chat.completions.calls}")
        if early is not None or fake.chat.completions.calls != 0:
            failures.append("未到第 10 轮不应触发反思")

        await add_turns(session_id, 10, 1)
        records.clear()
        live_kwargs: list[dict] = []
        original_factory = reflection.make_deepseek_client

        class _RecordingCompletions:
            def __init__(self, inner: Any) -> None:
                self.inner = inner

            async def create(self, **kwargs: Any) -> Any:
                live_kwargs.append(kwargs)
                return await self.inner.create(**kwargs)

        class _RecordingChat:
            def __init__(self, completions: Any) -> None:
                self.completions = _RecordingCompletions(completions)

        class _RecordingClient:
            def __init__(self, inner: Any) -> None:
                self.chat = _RecordingChat(inner.chat.completions)

        reflection.make_deepseek_client = lambda cfg: _RecordingClient(
            original_factory(cfg)
        )
        try:
            live = await reflection.maybe_reflect(session_id)
        finally:
            reflection.make_deepseek_client = original_factory
        live_prompt = live_kwargs[0]["messages"][0]["content"] if live_kwargs else ""
        live_content = live.content if live is not None else ""
        print(
            f"  10 轮真实反思：version={live.version if live else None} "
            f"range={live.range_start if live else None}-{live.range_end if live else None} "
            f"content={live.content if live else None!r}"
        )
        print(
            f"  真实 prompt 含 active 快照={active_fact in live_prompt} "
            f"不含 retracted 事实={retracted_obj not in live_prompt} "
            f"含禁止重述约束={'禁止重述档案 facts' in live_prompt}"
        )
        attempt_logs = [msg for msg in records if "reflection attempt=" in msg]
        print(
            f"  真实调用日志：finish_reason=stop={any('finish_reason=stop' in m for m in attempt_logs)} "
            f"reasoning_tokens 缺省/0="
            f"{any('reasoning_tokens=None' in m or 'reasoning_tokens=0' in m for m in attempt_logs)}"
        )
        if (
            live is None
            or live.version != 1
            or (live.range_start, live.range_end) != (1, 10)
            or not live.content
        ):
            failures.append("第 10 轮未生成合法反思画像或 range/version 不符")
        if not any("finish_reason=stop" in msg for msg in attempt_logs):
            failures.append("真实反思日志里没有 finish_reason=stop")
        if not any(
            "reasoning_tokens=None" in msg or "reasoning_tokens=0" in msg
            for msg in attempt_logs
        ):
            failures.append("真实反思 reasoning_tokens 不是缺省或 0（漏关思考）")
        if live is not None and "探针rf-苹果" in live.content:
            failures.append("真实画像重述了已 retracted 的事实")
        if (
            not live_prompt
            or active_fact not in live_prompt
            or retracted_obj in live_prompt
            or "禁止重述档案 facts" not in live_prompt
        ):
            failures.append(
                "真实反思 prompt 未带 active 快照/禁止重述约束或泄露了 retracted 事实"
            )
        rows = await reflection_rows(session_id)
        if len(rows) != 1 or rows[0][:3] != (1, 1, 10) or rows[0][4]:
            failures.append("reflections 首行 version/range/stale 不符")

        print("\n=== 相同轮数重复调用不重算 ===")
        fake, again = await scripted(session_id, [TimeoutError("不应调用")])
        print(f"  再调用 result={again} 调用次数={fake.chat.completions.calls}")
        if again is not None or fake.chat.completions.calls != 0:
            failures.append("相同轮数重复调用又生成了反思")

        print("\n=== 增量更新：上一版画像 + 最近 10 轮 + active 快照 ===")
        await add_turns(session_id, 11, 9)
        fake, not_due = await scripted(session_id, [TimeoutError("不应调用")])
        print(f"  19 轮：result={not_due} 调用次数={fake.chat.completions.calls}")
        if not_due is not None or fake.chat.completions.calls != 0:
            failures.append("非 10 的倍数轮次不应触发反思")

        await add_turns(session_id, 20, 1)
        records.clear()
        fake_v2, v2 = await scripted(session_id, [_FakeResponse(payload("v2"))])
        prompt_v2 = fake_v2.chat.completions.kwargs[0]["messages"][0]["content"]
        prompt_ok_v2 = (
            bool(live_content)
            and live_content in prompt_v2
            and user_text(11) in prompt_v2
            and assistant_text(20) in prompt_v2
            and user_text(10) not in prompt_v2
            and active_fact in prompt_v2
            and retracted_obj not in prompt_v2
        )
        print(
            f"  20 轮模拟反思 v2：version={v2.version if v2 else None} "
            f"range={v2.range_start if v2 else None}-{v2.range_end if v2 else None} "
            f"含上一版画像={bool(live_content) and live_content in prompt_v2} "
            f"含最近原文={user_text(11) in prompt_v2 and assistant_text(20) in prompt_v2} "
            f"不含窗口外第10轮={user_text(10) not in prompt_v2} "
            f"含 active 快照={active_fact in prompt_v2} "
            f"不含 retracted 事实={retracted_obj not in prompt_v2}"
        )
        if (
            v2 is None
            or v2.version != 2
            or (v2.range_start, v2.range_end) != (1, 20)
            or not prompt_ok_v2
        ):
            failures.append("第 20 轮反思 version/range 或 prompt 输入不符")
        kwargs_v2 = fake_v2.chat.completions.kwargs[0]
        param_checks = {
            "temperature=0": kwargs_v2.get("temperature") == 0,
            "max_tokens 显式设": isinstance(kwargs_v2.get("max_tokens"), int),
            "response_format=json_object": kwargs_v2.get("response_format")
            == {"type": "json_object"},
            "思考关闭": kwargs_v2.get("extra_body")
            == {"thinking": {"type": "disabled"}},
            "prompt 含 json 与禁止重述": "json" in prompt_v2
            and "禁止重述档案 facts" in prompt_v2,
        }
        for label, ok in param_checks.items():
            print(f"  {label} -> {ok}")
        if not all(param_checks.values()):
            failures.append("反思调用参数不符合 §6.2 要求")
        if not any("full_recompute=False" in msg for msg in records):
            failures.append("日志里缺少 full_recompute=False")

        for start_turn, tag, end_turn in (
            (21, "v3", 30),
            (31, "v4", 40),
        ):
            await add_turns(session_id, start_turn, 10)
            _, result = await scripted(session_id, [_FakeResponse(payload(tag))])
            if (
                result is None
                or result.version != end_turn // 10
                or (result.range_start, result.range_end) != (1, end_turn)
            ):
                failures.append(f"{tag} 反思 version/range 不符")

        print("\n=== 第 5 次反思从原文全量重算 ===")
        await add_turns(session_id, 41, 10)
        records.clear()
        fake_v5, v5 = await scripted(session_id, [_FakeResponse(payload("v5"))])
        prompt_v5 = fake_v5.chat.completions.kwargs[0]["messages"][0]["content"]
        full_ok = (
            user_text(1) in prompt_v5
            and assistant_text(50) in prompt_v5
            and "模拟画像v4" not in prompt_v5
        )
        print(
            f"  第 5 次：version={v5.version if v5 else None} "
            f"range={v5.range_start if v5 else None}-{v5.range_end if v5 else None} "
            f"全量重算日志={any('full_recompute=True' in m for m in records)} "
            f"含第1轮原文={user_text(1) in prompt_v5} "
            f"不含上一版={('模拟画像v4' not in prompt_v5)}"
        )
        if (
            v5 is None
            or v5.version != 5
            or (v5.range_start, v5.range_end) != (1, 50)
            or not full_ok
            or not any("full_recompute=True" in msg for msg in records)
        ):
            failures.append("第 5 次未按原文全量重算（版本/range/prompt 不符）")

        rows = await reflection_rows(session_id)
        actual_ranges = [tuple(row[:3]) for row in rows]
        expected_versions = [
            (1, 1, 10),
            (2, 1, 20),
            (3, 1, 30),
            (4, 1, 40),
            (5, 1, 50),
        ]
        latest_content = rows[-1][3] if rows else None
        print(f"  reflections 历史行={actual_ranges} 最新版内容={latest_content!r}")
        if (
            actual_ranges != expected_versions
            or any(row[4] for row in rows)
            or latest_content != (v5.content if v5 is not None else None)
        ):
            failures.append("reflections 历史版本/最新版/range 不正确")

        print("\n=== 上一版 stale → 强制原文全量重算 ===")
        stale_session = await create_session("reflection stale probe", 20)
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO reflections (session_id, version, range_start, "
                "range_end, content, stale) "
                "VALUES (%s, 1, 1, 10, '旧stale画像内容', true)",
                (stale_session,),
            )
        records.clear()
        fake_stale, stale_result = await scripted(
            stale_session, [_FakeResponse(payload("sv2"))]
        )
        stale_prompt = fake_stale.chat.completions.kwargs[0]["messages"][0]["content"]
        stale_ok = (
            stale_result is not None
            and stale_result.version == 2
            and (stale_result.range_start, stale_result.range_end) == (1, 20)
            and user_text(1) in stale_prompt
            and assistant_text(20) in stale_prompt
            and "旧stale画像内容" not in stale_prompt
            and any("full_recompute=True" in msg for msg in records)
        )
        print(
            f"  version={stale_result.version if stale_result else None} "
            f"range={stale_result.range_start if stale_result else None}-"
            f"{stale_result.range_end if stale_result else None} "
            f"含第1轮原文={user_text(1) in stale_prompt} "
            f"丢弃旧 stale 画像={'旧stale画像内容' not in stale_prompt}"
        )
        if not stale_ok:
            failures.append("上一版 stale 时未强制原文全量重算")

        print("\n=== stale 最新版同轮数可重算（不等到下一个 10 倍数边界）===")
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "UPDATE reflections SET stale = true "
                "WHERE session_id = %s AND version = 2",
                (stale_session,),
            )
        records.clear()
        fake_stale_same, stale_same = await scripted(
            stale_session, [_FakeResponse(payload("sv3"))]
        )
        stale_same_prompt = fake_stale_same.chat.completions.kwargs[0]["messages"][0][
            "content"
        ]
        stale_same_ok = (
            stale_same is not None
            and stale_same.version == 3
            and (stale_same.range_start, stale_same.range_end) == (1, 20)
            and user_text(1) in stale_same_prompt
            and assistant_text(20) in stale_same_prompt
            and "模拟画像sv2" not in stale_same_prompt
            and any("full_recompute=True" in msg for msg in records)
        )
        print(
            f"  version={stale_same.version if stale_same else None} "
            f"range={stale_same.range_start if stale_same else None}-"
            f"{stale_same.range_end if stale_same else None} "
            f"含第1轮原文={user_text(1) in stale_same_prompt} "
            f"丢弃旧 stale 画像={'模拟画像sv2' not in stale_same_prompt}"
        )
        if not stale_same_ok:
            failures.append("stale 最新版在相同轮数下未触发重算入口")

        print("\n=== 与调用方同事务（外层回滚时画像写入一并回滚）===")
        rollback_session = await create_session("reflection rollback probe", 10)

        class _Rollback(Exception):
            pass

        draft = None
        fake_tx = None
        try:
            fake_tx = _FakeClient([_FakeResponse(payload("TX"))])
            original_client = reflection.make_deepseek_client
            reflection.make_deepseek_client = lambda cfg: fake_tx
            try:
                draft = await reflection.prepare_reflection(rollback_session)
            finally:
                reflection.make_deepseek_client = original_client
            async with connection() as rb_conn:
                try:
                    async with transaction(rb_conn):
                        if draft is not None:
                            await reflection.persist_reflection(rb_conn, draft)
                        raise _Rollback
                except _Rollback:
                    pass
                tx_rows = await reflection_rows(rollback_session)
        except Exception as exc:  # noqa: BLE001 - 记录真实失败
            failures.append(f"同事务回滚检查异常：{type(exc).__name__}: {exc}")
            tx_rows = []
        print(
            f"  事务外生成调用了 LLM={bool(fake_tx and fake_tx.chat.completions.calls == 1)}"
            f" draft={draft is not None}；回滚后 reflections 残留={len(tx_rows)}"
        )
        if (
            tx_rows
            or draft is None
            or not fake_tx
            or fake_tx.chat.completions.calls != 1
        ):
            failures.append("persist_reflection(conn=...) 未遵守外层事务回滚")
    finally:
        reflection_logger.removeHandler(handler)
        reflection_logger.setLevel(previous_level)
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM facts WHERE object LIKE %s", (prefix_pattern,)
            )
            cleanup_fact_ids = sorted(
                fact_ids | {int(row[0]) for row in await cur.fetchall()}
            )
            if cleanup_fact_ids:
                await cur.execute(
                    "UPDATE facts SET supersedes_id = NULL "
                    "WHERE id = ANY(%s) OR supersedes_id = ANY(%s)",
                    (cleanup_fact_ids, cleanup_fact_ids),
                )
                await cur.execute(
                    "DELETE FROM facts WHERE id = ANY(%s)", (cleanup_fact_ids,)
                )
            if session_ids:
                await cur.execute(
                    "DELETE FROM sessions WHERE id = ANY(%s)", (session_ids,)
                )
            await cur.execute(
                "SELECT count(*) FROM facts WHERE object LIKE %s", (prefix_pattern,)
            )
            fact_residue = (await cur.fetchone())[0]
            if session_ids:
                await cur.execute(
                    "SELECT count(*) FROM reflections WHERE session_id = ANY(%s)",
                    (session_ids,),
                )
                reflection_residue = (await cur.fetchone())[0]
            else:
                reflection_residue = 0
        print(
            f"\n  cleanup：facts 残留 {fact_residue} 行、reflections 残留 "
            f"{reflection_residue} 行，sessions 已删除"
        )
        if fact_residue or reflection_residue:
            failures.append(
                f"探针清理不完整：facts={fact_residue} reflections={reflection_residue}"
            )

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_pipeline() -> int:
    cfg = get_settings()
    failures: list[str] = []
    client = make_milvus_client(cfg)
    session_ids: list[int] = []
    probe_titles = ("pipeline probe", "pipeline stale probe")
    prefix = "探针pl-"
    prefix_pattern = f"{prefix}%"
    lock_conn: AsyncConnection | None = None

    def query_rows(ids: list[int]) -> list[dict]:
        if not ids:
            return []
        return list(
            client.query(
                collection_name=cfg.milvus_collection,
                filter=f"pk in {ids}",
                output_fields=[
                    "pk",
                    "kind",
                    "text",
                    "text_raw",
                    "session_id",
                    "turn_id",
                    "created_at",
                ],
                consistency_level="Strong",
            )
        )

    async def job_rows_for_turn(turn_id: int) -> list[tuple]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id, stage, status, attempts, error, heartbeat_at "
                "FROM memory_jobs WHERE task_type = 'turn' AND turn_id = %s "
                "ORDER BY id",
                (turn_id,),
            )
            return list(await cur.fetchall())

    async def create_turn(
        title: str,
        user_message: str,
        assistant_message: str,
        *,
        fixed_created_at: bool = False,
    ) -> tuple[int, int, int]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES (%s) RETURNING id",
                (title,),
            )
            sid = int((await cur.fetchone())[0])
            session_ids.append(sid)
            if fixed_created_at:
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index, created_at) "
                    "VALUES (%s, 1, TIMESTAMPTZ '2026-12-15 10:00:00.123456+00') "
                    "RETURNING id, created_at",
                    (sid,),
                )
            else:
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index) "
                    "VALUES (%s, 1) RETURNING id, created_at",
                    (sid,),
                )
            tid, created_at = await cur.fetchone()
            await cur.execute(
                "INSERT INTO messages (turn_id, role, content) "
                "VALUES (%s, 'user', %s), (%s, 'assistant', %s)",
                (tid, user_message, tid, assistant_message),
            )
        epoch = int(created_at.timestamp())
        return sid, int(tid), epoch

    try:
        print("=== 清理上次残留的 pipeline 探针数据 ===")
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM sessions WHERE title = ANY(%s)",
                (list(probe_titles),),
            )
            old_sessions = [int(row[0]) for row in await cur.fetchall()]
            old_chunk_ids: list[int] = []
            if old_sessions:
                await cur.execute(
                    "SELECT c.id FROM chunks c JOIN turns t ON t.id = c.turn_id "
                    "WHERE t.session_id = ANY(%s)",
                    (old_sessions,),
                )
                old_chunk_ids = [int(row[0]) for row in await cur.fetchall()]
            await cur.execute(
                "SELECT id FROM facts WHERE object LIKE %s", (prefix_pattern,)
            )
            old_fact_ids = [int(row[0]) for row in await cur.fetchall()]
        if old_chunk_ids or old_fact_ids:
            client.delete(cfg.milvus_collection, ids=old_chunk_ids + old_fact_ids)
        async with connection() as conn, conn.cursor() as cur:
            if old_fact_ids:
                await cur.execute(
                    "UPDATE facts SET supersedes_id = NULL "
                    "WHERE id = ANY(%s) OR supersedes_id = ANY(%s)",
                    (old_fact_ids, old_fact_ids),
                )
                await cur.execute(
                    "DELETE FROM facts WHERE id = ANY(%s)", (old_fact_ids,)
                )
            if old_sessions:
                await cur.execute(
                    "DELETE FROM sessions WHERE id = ANY(%s)", (old_sessions,)
                )
        print(
            f"  上次残留：sessions={len(old_sessions)} chunks={len(old_chunk_ids)} "
            f"facts={len(old_fact_ids)} 已清理"
        )

        fact_object = f"{prefix}香蕉"
        session_id, turn_id, expected_epoch = await create_turn(
            "pipeline probe",
            f"我喜欢{fact_object}",
            "好的，我记住了",
            fixed_created_at=True,
        )
        print(
            f"\n=== 样本 session={session_id} turn={turn_id} "
            f"expected_epoch={expected_epoch} ==="
        )

        print("\n=== 入队幂等：同一 (turn_id, stage) 不产生第二行 ===")
        await jobs.enqueue_turn_jobs(turn_id)
        await jobs.enqueue_turn_jobs(turn_id)
        rows = await job_rows_for_turn(turn_id)
        stages = [row[1] for row in rows]
        print(f"  jobs 行数={len(rows)} stages={stages}")
        if len(rows) != 4 or set(stages) != set(jobs.TURN_STAGES):
            failures.append("enqueue_turn_jobs 未产生恰好 4 个 stage 行")
        if any(row[2] != "pending" for row in rows):
            failures.append("首次入队后 stage 状态不是 pending")
        job_ids = {row[1]: int(row[0]) for row in rows}

        print("\n=== worker 独占锁：持锁期间第二个 worker 拿不到锁直接退出 ===")
        lock_conn = await acquire_worker_lock(jobs.WORKER_LOCK_KEY)
        await pipeline.run_worker(drain=True)
        rows_locked = await job_rows_for_turn(turn_id)
        print(
            f"  持锁调用 run_worker 后 pending 数="
            f"{sum(1 for row in rows_locked if row[2] == 'pending')}"
        )
        if any(row[2] != "pending" for row in rows_locked):
            failures.append("持锁期间第二个 worker 仍处理了任务")
        await release_worker_lock(lock_conn)
        lock_conn = None

        print("\n=== embed stage 失败 → failed，随后重放复用同一 chunks.id ===")
        embed_job = await jobs.get_job(job_ids["embed"])
        assert embed_job is not None
        real_embed = pipeline.embed_texts

        async def fail_embed(texts: list[str]) -> list[list[float]]:
            raise RuntimeError("embed boom")

        pipeline.embed_texts = fail_embed
        try:
            try:
                await pipeline.run_stage(embed_job)
                raised = "未抛错（异常）"
            except RuntimeError:
                raised = "RuntimeError"
        finally:
            pipeline.embed_texts = real_embed
        failed_job = await jobs.get_job(job_ids["embed"])
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id, seq, text FROM chunks WHERE turn_id = %s ORDER BY seq",
                (turn_id,),
            )
            chunk_rows = list(await cur.fetchall())
        print(
            f"  run_stage 结果={raised} job.status={failed_job.status if failed_job else None} "
            f"attempts={failed_job.attempts if failed_job else None} "
            f"chunks={len(chunk_rows)}"
        )
        if (
            raised != "RuntimeError"
            or failed_job is None
            or failed_job.status != "failed"
            or failed_job.attempts != 1
            or not failed_job.error
            or "embed boom" not in failed_job.error
            or len(chunk_rows) != 1
        ):
            failures.append("embed 失败后任务状态或已提交 chunks 行不为预期")
            chunk_id = -1
            chunk_text = ""
        else:
            chunk_id = int(chunk_rows[0][0])
            chunk_text = chunk_rows[0][2]

        await jobs.enqueue_turn_jobs(turn_id)
        rows_requeued = await job_rows_for_turn(turn_id)
        embed_row = next(row for row in rows_requeued if row[1] == "embed")
        print(f"  再次入队后 rows={len(rows_requeued)} embed.status={embed_row[2]}")
        if len(rows_requeued) != 4 or embed_row[2] != "pending":
            failures.append("失败 stage 重复入队未复位 pending 或出现了第二行")

        print("\n=== worker drain：四 stage 串行完成（extract 走脚本化 fake） ===")
        extraction = json.dumps(
            {
                "facts": [
                    {
                        "subject": "我",
                        "predicate": "likes",
                        "object": fact_object,
                        "evidence_quote": f"我喜欢{fact_object}",
                    }
                ]
            },
            ensure_ascii=False,
        )

        class _FakeMessage:
            def __init__(self, content: str) -> None:
                self.content = content

        class _FakeChoice:
            def __init__(self, content: str) -> None:
                self.message = _FakeMessage(content)
                self.finish_reason = "stop"

        class _FakeResponse:
            def __init__(self, content: str) -> None:
                self.choices = [_FakeChoice(content)]
                self.usage = SimpleNamespace(
                    completion_tokens_details=None, completion_tokens=30
                )

        class _FakeCompletions:
            def __init__(self, content: str) -> None:
                self.content = content
                self.calls = 0

            async def create(self, **kwargs: Any) -> Any:
                self.calls += 1
                return _FakeResponse(self.content)

        class _FakeDeepSeek:
            def __init__(self, content: str) -> None:
                self.chat = SimpleNamespace(completions=_FakeCompletions(content))

        fake_ds = _FakeDeepSeek(extraction)
        original_factory = profile.make_deepseek_client
        profile.make_deepseek_client = lambda cfg: fake_ds
        try:
            await pipeline.run_worker(drain=True)
        finally:
            profile.make_deepseek_client = original_factory

        rows_done = await job_rows_for_turn(turn_id)
        print("  jobs=" + str([(row[1], row[2], row[3], row[4]) for row in rows_done]))
        if len(rows_done) != 4 or any(row[2] != "done" for row in rows_done):
            failures.append("worker drain 后四 stage 未全部 done")
        if fake_ds.chat.completions.calls != 1:
            failures.append(
                f"extract 调用次数 {fake_ds.chat.completions.calls}，期望 1"
            )

        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id, seq, text FROM chunks WHERE turn_id = %s ORDER BY seq",
                (turn_id,),
            )
            chunks_after = list(await cur.fetchall())
            await cur.execute(
                "SELECT id FROM facts WHERE status = 'active' AND subject = 'user' "
                "AND predicate = 'likes' AND object = %s",
                (fact_object,),
            )
            fact_row = await cur.fetchone()
        fact_id = int(fact_row[0]) if fact_row else -1
        print(
            f"  chunks 行数={len(chunks_after)} id={chunks_after[0][0] if chunks_after else None} "
            f"（失败前 id={chunk_id}） fact_id={fact_id}"
        )
        if len(chunks_after) != 1 or int(chunks_after[0][0]) != chunk_id or fact_id < 0:
            failures.append("重放后 chunk 出现重复/新 id，或 fact 未落库")

        if chunk_id > 0 and fact_id > 0:
            milvus_rows = {
                int(row["pk"]): row for row in query_rows([chunk_id, fact_id])
            }
            chunk_row = milvus_rows.get(chunk_id)
            fact_row_m = milvus_rows.get(fact_id)
            chunk_ok = (
                chunk_row is not None
                and chunk_row["kind"] == "chunk"
                and chunk_row["text"] == chunk_text
                and chunk_row["text_raw"] == build_text_raw(chunk_text)
                and int(chunk_row["session_id"]) == session_id
                and int(chunk_row["turn_id"]) == turn_id
                and int(chunk_row["created_at"]) == expected_epoch
            )
            expected_fact_text = render_fact("user", "likes", fact_object)
            fact_ok = (
                fact_row_m is not None
                and fact_row_m["kind"] == "fact"
                and fact_row_m["text"] == expected_fact_text
                and fact_row_m["text_raw"] == build_text_raw(expected_fact_text)
                and int(fact_row_m["created_at"]) == expected_epoch
            )
            print(
                f"  Milvus chunk={chunk_row['kind'] if chunk_row else None} "
                f"created_at={chunk_row['created_at'] if chunk_row else None}；"
                f"fact={fact_row_m['kind'] if fact_row_m else None} "
                f"text={fact_row_m['text'] if fact_row_m else None!r}"
            )
            if not chunk_ok:
                failures.append("Milvus chunk 行字段不符合契约")
            if not fact_ok:
                failures.append("Milvus fact 行字段不符合契约")
        else:
            failures.append("缺少 chunk_id / fact_id，无法核对 Milvus")

        print("\n=== 心跳停滞超时的 running 在 worker 启动时被重放 ===")
        stale_sid, stale_turn, _ = await create_turn(
            "pipeline stale probe",
            "这是心跳超时重放的测试对话",
            "收到",
        )
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO memory_jobs (task_type, session_id, turn_id, stage, "
                "status, attempts, error, heartbeat_at) "
                "VALUES ('turn', %s, %s, 'embed', 'running', 1, 'stale', "
                "now() - interval '1 hour') RETURNING id",
                (stale_sid, stale_turn),
            )
            stale_job_id = int((await cur.fetchone())[0])
        await pipeline.run_worker(drain=True)
        stale_job = await jobs.get_job(stale_job_id)
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT count(*) FROM chunks WHERE turn_id = %s", (stale_turn,)
            )
            stale_chunks = int((await cur.fetchone())[0])
        print(
            f"  stale job.status={stale_job.status if stale_job else None} "
            f"attempts={stale_job.attempts if stale_job else None} "
            f"error={stale_job.error if stale_job else None!r} chunks={stale_chunks}"
        )
        if (
            stale_job is None
            or stale_job.status != "done"
            or stale_job.attempts != 2
            or stale_chunks != 1
        ):
            failures.append("心跳超时 running 未被重放成功")

        print(
            "\n=== 上游 resolve 失败：下游 fact_index 不抢跑；重放后新 fact 进 Milvus ==="
        )
        _, replay_turn, _ = await create_turn(
            "pipeline probe",
            "我其实不是不喜欢探针pl-橘子",
            "好的",
        )
        await jobs.enqueue_turn_jobs(replay_turn)
        complex_obj = f"{prefix}橘子"
        original_extract = profile.extract_facts
        original_prepare = profile.prepare_resolve
        complex_candidate = profile.FactCandidate(
            "user",
            "likes",
            complex_obj,
            replay_turn,
            f"我不是不喜欢{complex_obj}",
        )

        async def fake_extract(
            turn_text: str, turn_id: int, *, raise_on_failure: bool = False
        ):
            del turn_text, raise_on_failure
            return [
                profile.FactCandidate(
                    "user",
                    "likes",
                    complex_obj,
                    turn_id,
                    f"我不是不喜欢{complex_obj}",
                )
            ]

        async def fail_prepare(candidates: list[profile.FactCandidate]):
            del candidates
            raise profile.ResolveError("resolve partial: length")

        profile.extract_facts = fake_extract
        profile.prepare_resolve = fail_prepare
        try:
            await pipeline.run_worker(drain=True)
        finally:
            profile.prepare_resolve = original_prepare
        replay_rows = await job_rows_for_turn(replay_turn)
        replay_status = {row[1]: row[2] for row in replay_rows}
        print(f"  resolve 失败后各 stage 状态={replay_status}")
        if (
            replay_status.get("embed") != "done"
            or replay_status.get("extract") != "done"
            or replay_status.get("resolve") != "partial"
            or replay_status.get("fact_index") != "pending"
        ):
            failures.append("resolve 失败后下游 fact_index 未被阻塞或状态不对")

        validated_complex = profile.validate_candidate(complex_candidate)
        assert validated_complex is not None
        prepared_ok = profile.PreparedResolve(
            items=((validated_complex, "complex"),),
            complex_candidates=(validated_complex,),
            decisions=(
                profile._LlmDecision(
                    index=0, action="ADD", target_id=None, reason="确认"
                ),
            ),
        )

        async def ok_prepare(candidates: list[profile.FactCandidate]):
            del candidates
            return prepared_ok

        profile.prepare_resolve = ok_prepare
        try:
            await jobs.enqueue_turn_jobs(replay_turn)
            rows_before_replay = await job_rows_for_turn(replay_turn)
            resolve_row = next(r for r in rows_before_replay if r[1] == "resolve")
            print(
                f"  重新入队：resolve={resolve_row[2]} "
                f"fact_index={next(r[2] for r in rows_before_replay if r[1] == 'fact_index')}"
            )
            if resolve_row[2] != "pending":
                failures.append("resolve partial 重复入队未复位 pending")
            await pipeline.run_worker(drain=True)
        finally:
            profile.prepare_resolve = original_prepare
            profile.extract_facts = original_extract

        replay_rows_done = await job_rows_for_turn(replay_turn)
        print(
            "  重放后 jobs="
            + str([(row[1], row[2], row[3]) for row in replay_rows_done])
        )
        if any(row[2] != "done" for row in replay_rows_done):
            failures.append("resolve 重放后 stage 未全部 done")
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM facts WHERE status = 'active' AND subject = 'user' "
                "AND predicate = 'likes' AND object = %s",
                (complex_obj,),
            )
            replay_fact = await cur.fetchone()
        replay_fact_id = int(replay_fact[0]) if replay_fact else -1
        replay_milvus = query_rows([replay_fact_id]) if replay_fact_id > 0 else []
        replay_milvus_ok = bool(replay_milvus) and (
            replay_milvus[0]["kind"] == "fact"
            and replay_milvus[0]["text"] == render_fact("user", "likes", complex_obj)
        )
        print(f"  重放后新 fact_id={replay_fact_id} Milvus 命中={replay_milvus_ok}")
        if replay_fact_id < 0 or not replay_milvus_ok:
            failures.append("resolve 重放成功但新 fact 未进入 Milvus（E1 顺序漏洞）")

        print("\n=== 跨轮任务键 (task_type, session_id, range) 幂等 ===")
        await jobs.enqueue_cross_turn_job("summarize", session_id, 1, 1)
        await jobs.enqueue_cross_turn_job("summarize", session_id, 1, 1)
        await jobs.enqueue_cross_turn_job("reflect", session_id, 1, 1)
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT task_type, count(*) FROM memory_jobs "
                "WHERE session_id = %s AND task_type <> 'turn' "
                "GROUP BY task_type ORDER BY task_type",
                (session_id,),
            )
            cross_counts = list(await cur.fetchall())
        print(f"  cross-turn 行数={cross_counts}")
        if cross_counts != [("reflect", 1), ("summarize", 1)]:
            failures.append("跨轮任务入队幂等键未生效或产生了重复行")
        await pipeline.run_worker(drain=True)
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT task_type, status FROM memory_jobs "
                "WHERE session_id = %s AND task_type <> 'turn' "
                "ORDER BY task_type",
                (session_id,),
            )
            cross_statuses = list(await cur.fetchall())
        print(f"  跨轮任务 worker 执行后状态={cross_statuses}")
        if cross_statuses != [("reflect", "done"), ("summarize", "done")]:
            failures.append("跨轮 summarize/reflect job 未被 worker 正常执行完成")
    finally:
        if lock_conn is not None:
            await release_worker_lock(lock_conn)
        async with connection() as conn, conn.cursor() as cur:
            chunk_ids: list[int] = []
            if session_ids:
                await cur.execute(
                    "SELECT c.id FROM chunks c JOIN turns t ON t.id = c.turn_id "
                    "WHERE t.session_id = ANY(%s)",
                    (session_ids,),
                )
                chunk_ids = [int(row[0]) for row in await cur.fetchall()]
            await cur.execute(
                "SELECT id FROM facts WHERE object LIKE %s", (prefix_pattern,)
            )
            cleanup_fact_ids = sorted({int(row[0]) for row in await cur.fetchall()})
        all_milvus_ids = sorted(set(chunk_ids) | set(cleanup_fact_ids))
        if all_milvus_ids:
            client.delete(cfg.milvus_collection, ids=all_milvus_ids)
        async with connection() as conn, conn.cursor() as cur:
            if cleanup_fact_ids:
                await cur.execute(
                    "UPDATE facts SET supersedes_id = NULL "
                    "WHERE id = ANY(%s) OR supersedes_id = ANY(%s)",
                    (cleanup_fact_ids, cleanup_fact_ids),
                )
                await cur.execute(
                    "DELETE FROM facts WHERE id = ANY(%s)", (cleanup_fact_ids,)
                )
            if session_ids:
                await cur.execute(
                    "DELETE FROM sessions WHERE id = ANY(%s)", (session_ids,)
                )
            await cur.execute(
                "SELECT count(*) FROM facts WHERE object LIKE %s", (prefix_pattern,)
            )
            fact_residue = int((await cur.fetchone())[0])
            if session_ids:
                await cur.execute(
                    "SELECT count(*) FROM memory_jobs WHERE session_id = ANY(%s)",
                    (session_ids,),
                )
                job_residue = int((await cur.fetchone())[0])
            else:
                job_residue = 0
        milvus_residue = query_rows(all_milvus_ids) if all_milvus_ids else []
        print(
            f"\n  cleanup：facts 残留 {fact_residue} 行、jobs 残留 {job_residue} 行、"
            f"Milvus 残留 {len(milvus_residue)} 条，sessions 已删除"
        )
        if fact_residue or job_residue or milvus_residue:
            failures.append(
                f"探针清理不完整：facts={fact_residue} jobs={job_residue} "
                f"milvus={len(milvus_residue)}"
            )

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_stale() -> int:
    failures: list[str] = []
    session_ids: list[int] = []
    probe_titles = ("stale probe A", "stale probe B", "stale probe C")
    prefix = "探针st-"
    prefix_pattern = f"{prefix}%"

    async def create_session_turns(
        title: str, turn_count: int
    ) -> tuple[int, dict[int, int]]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES (%s) RETURNING id",
                (title,),
            )
            sid = int((await cur.fetchone())[0])
            session_ids.append(sid)
            mapping: dict[int, int] = {}
            for index in range(1, turn_count + 1):
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index) "
                    "VALUES (%s, %s) RETURNING id",
                    (sid, index),
                )
                tid = int((await cur.fetchone())[0])
                mapping[index] = tid
                await cur.execute(
                    "INSERT INTO messages (turn_id, role, content) "
                    "VALUES (%s, 'user', %s), (%s, 'assistant', %s)",
                    (
                        tid,
                        f"ST_{title}_{index}_user",
                        tid,
                        f"ST_{title}_{index}_assistant",
                    ),
                )
        return sid, mapping

    async def insert_views(session_id: int) -> None:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO summaries (session_id, version, range_start, "
                "range_end, topic, open_items, tone) "
                "VALUES (%s, 1, 1, 10, '初始话题', '无', '平稳')",
                (session_id,),
            )
            await cur.execute(
                "INSERT INTO reflections (session_id, version, range_start, "
                "range_end, content) VALUES (%s, 1, 1, 10, '初始画像')",
                (session_id,),
            )

    async def view_rows(table: str, session_id: int) -> list[tuple]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                f"SELECT version, range_start, range_end, stale, stale_reason "
                f"FROM {table} WHERE session_id = %s ORDER BY version",
                (session_id,),
            )
            return list(await cur.fetchall())

    async def session_jobs(session_id: int) -> list[tuple]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT task_type, status, range_start, range_end, trigger_turn_id "
                "FROM memory_jobs WHERE session_id = %s AND task_type <> 'turn' "
                "ORDER BY task_type",
                (session_id,),
            )
            return list(await cur.fetchall())

    try:
        print("=== 清理上次残留的 stale 探针数据 ===")
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM facts WHERE object LIKE %s", (prefix_pattern,)
            )
            old_fact_ids = [int(row[0]) for row in await cur.fetchall()]
            await cur.execute(
                "SELECT id FROM sessions WHERE title = ANY(%s)",
                (list(probe_titles),),
            )
            old_session_ids = [int(row[0]) for row in await cur.fetchall()]
            if old_session_ids:
                await cur.execute(
                    "UPDATE summaries SET stale_reason = NULL "
                    "WHERE session_id = ANY(%s) OR stale_reason = ANY(%s)",
                    (old_session_ids, old_fact_ids or [-1]),
                )
                await cur.execute(
                    "UPDATE reflections SET stale_reason = NULL "
                    "WHERE session_id = ANY(%s) OR stale_reason = ANY(%s)",
                    (old_session_ids, old_fact_ids or [-1]),
                )
            if old_fact_ids:
                await cur.execute(
                    "UPDATE summaries SET stale_reason = NULL "
                    "WHERE stale_reason = ANY(%s)",
                    (old_fact_ids,),
                )
                await cur.execute(
                    "UPDATE reflections SET stale_reason = NULL "
                    "WHERE stale_reason = ANY(%s)",
                    (old_fact_ids,),
                )
                await cur.execute(
                    "UPDATE facts SET supersedes_id = NULL "
                    "WHERE id = ANY(%s) OR supersedes_id = ANY(%s)",
                    (old_fact_ids, old_fact_ids),
                )
                await cur.execute(
                    "DELETE FROM facts WHERE id = ANY(%s)", (old_fact_ids,)
                )
            if old_session_ids:
                await cur.execute(
                    "DELETE FROM sessions WHERE id = ANY(%s)", (old_session_ids,)
                )
        print(
            f"  上次残留：facts={len(old_fact_ids)} sessions={len(old_session_ids)} 已清理"
        )

        session_a, turns_a = await create_session_turns("stale probe A", 12)
        session_b, _ = await create_session_turns("stale probe B", 10)
        session_c, turns_c = await create_session_turns("stale probe C", 10)
        for sid in (session_a, session_b, session_c):
            await insert_views(sid)
        print(
            f"=== 准备样本 A={session_a}(12轮) B={session_b}(10轮) C={session_c}(10轮) ==="
        )

        print("\n=== retract 事实 → 同 session 覆盖区间视图标 stale 并幂等入队 ===")
        retract_obj = f"{prefix}苹果"
        async with connection() as conn:
            seed = await profile.resolve(
                [
                    profile.FactCandidate(
                        "user",
                        "likes",
                        retract_obj,
                        turns_a[6],
                        f"我喜欢{retract_obj}",
                    )
                ],
                conn,
            )
        fact_id = seed.added_ids[0]
        async with connection() as conn:
            retract_result = await profile.resolve(
                [
                    profile.FactCandidate(
                        "user",
                        "likes",
                        retract_obj,
                        turns_a[6],
                        f"我不吃{retract_obj}了",
                    )
                ],
                conn,
            )
        print(f"  fact_id={fact_id} retract.deleted_ids={retract_result.deleted_ids}")
        a_summaries = await view_rows("summaries", session_a)
        a_reflections = await view_rows("reflections", session_a)
        b_summaries = await view_rows("summaries", session_b)
        b_reflections = await view_rows("reflections", session_b)
        print(
            f"  A summary={a_summaries[0][3:]} reflection={a_reflections[0][3:]}；"
            f"B summary stale={b_summaries[0][3]} reflection stale={b_reflections[0][3]}"
        )
        if (
            not a_summaries
            or not a_reflections
            or not a_summaries[0][3]
            or a_summaries[0][4] != fact_id
            or not a_reflections[0][3]
            or a_reflections[0][4] != fact_id
        ):
            failures.append(
                "retract 后 A 的 summary/reflection 未标 stale 或 stale_reason 不对"
            )
        if b_summaries[0][3] or b_reflections[0][3]:
            failures.append("跨 session 同 turn_index 的视图被误标 stale")

        a_jobs = await session_jobs(session_a)
        print(f"  A 重算任务={a_jobs}")
        tasks_a = {row[0]: row for row in a_jobs}
        if set(tasks_a) != {"summarize", "reflect"} or any(
            row[1] != "pending" or row[2:] != (1, 10, turns_a[6]) for row in a_jobs
        ):
            failures.append("stale 传播未按 V24 range 幂等入队 summarize/reflect")
        for task in ("summarize", "reflect"):
            before = [row for row in a_jobs if row[0] == task]
            await jobs.enqueue_recompute(session_a, task, 1, 10)
            after = await session_jobs(session_a)
            same = [row for row in after if row[0] == task]
            if len(before) != 1 or len(same) != 1:
                failures.append(f"enqueue_recompute({task}) 产生了第二行")
        affected = await jobs.propagate_stale(fact_id)
        a_jobs_again = await session_jobs(session_a)
        print(f"  重复 propagate_stale 返回={affected} 任务行数={len(a_jobs_again)}")
        if affected < 2 or len(a_jobs_again) != 2:
            failures.append("重复 propagate_stale 幂等性不符")

        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "UPDATE memory_jobs SET status = 'done', error = NULL "
                "WHERE session_id = %s AND task_type = 'summarize'",
                (session_a,),
            )
        await jobs.enqueue_recompute(session_a, "summarize", 1, 10)
        re_jobs = {row[0]: row[1] for row in await session_jobs(session_a)}
        print(f"  done 旧任务再次 enqueue_recompute 后状态={re_jobs}")
        if re_jobs.get("summarize") != "pending" or len(re_jobs) != 2:
            failures.append("enqueue_recompute 未把已 done 的旧重算任务复位 pending")

        print("\n=== supersede 事实 → 旧 fact 触发 stale ===")
        city_old = f"{prefix}成都"
        city_new = f"{prefix}重庆"
        async with connection() as conn:
            old_res = await profile.resolve(
                [
                    profile.FactCandidate(
                        "user", "city", city_old, turns_c[4], "我住在探针成都"
                    )
                ],
                conn,
            )
            new_res = await profile.resolve(
                [
                    profile.FactCandidate(
                        "user", "city", city_new, turns_c[4], "我搬到探针重庆了"
                    )
                ],
                conn,
            )
        old_city_id = old_res.added_ids[0]
        c_summaries = await view_rows("summaries", session_c)
        c_reflections = await view_rows("reflections", session_c)
        print(
            f"  supersede old_fact={old_city_id} new={new_res.updated_ids}；"
            f"C summary={c_summaries[0][3:]} reflection={c_reflections[0][3:]}"
        )
        if (
            not c_summaries[0][3]
            or c_summaries[0][4] != old_city_id
            or not c_reflections[0][3]
            or c_reflections[0][4] != old_city_id
        ):
            failures.append("supersede 旧 fact 未传播 stale 到 C 的视图")

        print("\n=== 三层共用标注文案 ===")
        print(
            f"  STALE_ANNOTATION == CHUNK_ANNOTATION: "
            f"{jobs.STALE_ANNOTATION == episodic.CHUNK_ANNOTATION}；"
            f"文案={jobs.STALE_ANNOTATION!r}"
        )
        if (
            jobs.STALE_ANNOTATION != episodic.CHUNK_ANNOTATION
            or "以当前档案为准" not in jobs.STALE_ANNOTATION
        ):
            failures.append("三层 stale 标注文案未共用同一常量")

        print("\n=== worker 重算完成后 stale 归零 ===")
        fake_content = json.dumps(
            {
                "topic": "重算话题",
                "open_items": "无",
                "tone": "平稳",
                "content": "重算画像",
            },
            ensure_ascii=False,
        )

        class _FakeMessage:
            def __init__(self, content: str) -> None:
                self.content = content

        class _FakeChoice:
            def __init__(self, content: str) -> None:
                self.message = _FakeMessage(content)
                self.finish_reason = "stop"

        class _FakeResponse:
            def __init__(self, content: str) -> None:
                self.choices = [_FakeChoice(content)]
                self.usage = SimpleNamespace(
                    completion_tokens_details=None, completion_tokens=60
                )

        class _FakeCompletions:
            def __init__(self, content: str) -> None:
                self.content = content
                self.calls = 0

            async def create(self, **kwargs: Any) -> Any:
                self.calls += 1
                return _FakeResponse(self.content)

        class _FakeDeepSeek:
            def __init__(self, content: str) -> None:
                self.chat = SimpleNamespace(completions=_FakeCompletions(content))

        fake_ds = _FakeDeepSeek(fake_content)
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT count(*) FROM memory_jobs WHERE status = 'pending' "
                "AND NOT (session_id = ANY(%s))",
                (session_ids,),
            )
            foreign_pending = int((await cur.fetchone())[0])
        print(f"  队列中非探针 pending 任务数={foreign_pending}")
        if foreign_pending:
            failures.append(
                f"存在 {foreign_pending} 条非探针 pending 任务，拒绝 drain 以免污染"
            )
        original_summary_factory = short_term.make_deepseek_client
        original_reflection_factory = reflection.make_deepseek_client
        short_term.make_deepseek_client = lambda cfg: fake_ds
        reflection.make_deepseek_client = lambda cfg: fake_ds
        try:
            if foreign_pending == 0:
                await pipeline.run_worker(drain=True)
        finally:
            short_term.make_deepseek_client = original_summary_factory
            reflection.make_deepseek_client = original_reflection_factory

        stale_counts: dict[str, int] = {}
        for table in ("summaries", "reflections"):
            async with connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    f"SELECT count(*) FROM {table} WHERE session_id = ANY(%s) "
                    "AND stale = true",
                    (session_ids,),
                )
                stale_counts[table] = int((await cur.fetchone())[0])
        a_summaries_after = await view_rows("summaries", session_a)
        a_reflections_after = await view_rows("reflections", session_a)
        c_summaries_after = await view_rows("summaries", session_c)
        c_reflections_after = await view_rows("reflections", session_c)
        b_summaries_after = await view_rows("summaries", session_b)
        jobs_a_after = await session_jobs(session_a)
        print(
            f"  stale 残留={stale_counts} fake LLM 调用={fake_ds.chat.completions.calls}"
        )
        print(f"  A summaries={a_summaries_after} A reflections={a_reflections_after}")
        print(
            f"  C summaries={c_summaries_after} C reflections={c_reflections_after}；"
            f"B summaries={b_summaries_after}"
        )
        print(f"  A 重算后任务状态={jobs_a_after}")
        if any(stale_counts.values()):
            failures.append(f"重算完成后仍有 stale 残留：{stale_counts}")
        if (
            len(a_summaries_after) < 2
            or a_summaries_after[-1][0] < 2
            or a_summaries_after[-1][3]
            or not all(not row[3] and row[4] is None for row in a_summaries_after)
        ):
            failures.append("A summary 重算新版本或旧 stale 清零不符")
        if (
            len(a_reflections_after) < 2
            or a_reflections_after[-1][0] < 2
            or not all(not row[3] and row[4] is None for row in a_reflections_after)
        ):
            failures.append("A reflection 重算新版本或旧 stale 清零不符")
        if len(c_summaries_after) < 2 or len(c_reflections_after) < 2:
            failures.append("C（supersede 场景）未被 worker 重算")
        if any(row[1] != "done" for row in jobs_a_after):
            failures.append("A 重算任务未执行到 done")
        if fake_ds.chat.completions.calls < 4:
            failures.append(
                f"重算 LLM 调用次数 {fake_ds.chat.completions.calls}，期望至少 4"
            )
    finally:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM facts WHERE object LIKE %s", (prefix_pattern,)
            )
            cleanup_fact_ids = [int(row[0]) for row in await cur.fetchall()]
            if session_ids:
                await cur.execute(
                    "UPDATE summaries SET stale_reason = NULL "
                    "WHERE session_id = ANY(%s) OR stale_reason = ANY(%s)",
                    (session_ids, cleanup_fact_ids or [-1]),
                )
                await cur.execute(
                    "UPDATE reflections SET stale_reason = NULL "
                    "WHERE session_id = ANY(%s) OR stale_reason = ANY(%s)",
                    (session_ids, cleanup_fact_ids or [-1]),
                )
            if cleanup_fact_ids:
                await cur.execute(
                    "UPDATE facts SET supersedes_id = NULL "
                    "WHERE id = ANY(%s) OR supersedes_id = ANY(%s)",
                    (cleanup_fact_ids, cleanup_fact_ids),
                )
                await cur.execute(
                    "DELETE FROM facts WHERE id = ANY(%s)", (cleanup_fact_ids,)
                )
            if session_ids:
                await cur.execute(
                    "DELETE FROM sessions WHERE id = ANY(%s)", (session_ids,)
                )
            await cur.execute(
                "SELECT count(*) FROM facts WHERE object LIKE %s", (prefix_pattern,)
            )
            fact_residue = int((await cur.fetchone())[0])
            if session_ids:
                await cur.execute(
                    "SELECT count(*) FROM memory_jobs WHERE session_id = ANY(%s)",
                    (session_ids,),
                )
                job_residue = int((await cur.fetchone())[0])
                await cur.execute(
                    "SELECT count(*) FROM summaries WHERE session_id = ANY(%s)",
                    (session_ids,),
                )
                summary_residue = int((await cur.fetchone())[0])
                await cur.execute(
                    "SELECT count(*) FROM reflections WHERE session_id = ANY(%s)",
                    (session_ids,),
                )
                reflection_residue = int((await cur.fetchone())[0])
            else:
                job_residue = summary_residue = reflection_residue = 0
        print(
            f"\n  cleanup：facts 残留 {fact_residue} 行、jobs 残留 {job_residue} 行、"
            f"summaries 残留 {summary_residue} 行、reflections 残留 {reflection_residue} 行"
        )
        if fact_residue or job_residue or summary_residue or reflection_residue:
            failures.append("stale 探针清理不完整")

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def _chat_probe_cleanup(cfg: Any, session_ids: list[int]) -> dict[str, int]:
    """清理聊天探针创建的 session 及其派生数据（facts / chunks / Milvus）。"""
    residue = {
        "sessions": 0,
        "turns": 0,
        "chunks": 0,
        "facts": 0,
        "jobs": 0,
    }
    if not session_ids:
        return residue
    milvus = make_milvus_client(cfg)
    chunk_ids: list[int] = []
    fact_ids: list[int] = []
    try:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM turns WHERE session_id = ANY(%s)", (session_ids,)
            )
            turn_ids = [int(row[0]) for row in await cur.fetchall()]
            await cur.execute(
                "SELECT c.id FROM chunks c JOIN turns t ON t.id = c.turn_id "
                "WHERE t.session_id = ANY(%s)",
                (session_ids,),
            )
            chunk_ids = [int(row[0]) for row in await cur.fetchall()]
            if turn_ids:
                await cur.execute(
                    "SELECT id FROM facts WHERE evidence_turn_id = ANY(%s)",
                    (turn_ids,),
                )
                fact_ids = [int(row[0]) for row in await cur.fetchall()]
            if fact_ids:
                await cur.execute(
                    "UPDATE summaries SET stale_reason = NULL "
                    "WHERE stale_reason = ANY(%s)",
                    (fact_ids,),
                )
                await cur.execute(
                    "UPDATE reflections SET stale_reason = NULL "
                    "WHERE stale_reason = ANY(%s)",
                    (fact_ids,),
                )
                await cur.execute(
                    "UPDATE facts SET supersedes_id = NULL "
                    "WHERE id = ANY(%s) OR supersedes_id = ANY(%s)",
                    (fact_ids, fact_ids),
                )
                await cur.execute("DELETE FROM facts WHERE id = ANY(%s)", (fact_ids,))
            await cur.execute("DELETE FROM sessions WHERE id = ANY(%s)", (session_ids,))
        ids = sorted(set(chunk_ids) | set(fact_ids))
        if ids:
            milvus.delete(cfg.milvus_collection, ids=ids)
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT count(*) FROM sessions WHERE id = ANY(%s)", (session_ids,)
            )
            residue["sessions"] = int((await cur.fetchone())[0])
            await cur.execute(
                "SELECT count(*) FROM turns WHERE session_id = ANY(%s)",
                (session_ids,),
            )
            residue["turns"] = int((await cur.fetchone())[0])
            await cur.execute(
                "SELECT count(*) FROM chunks WHERE session_id = ANY(%s)",
                (session_ids,),
            )
            residue["chunks"] = int((await cur.fetchone())[0])
            await cur.execute(
                "SELECT count(*) FROM memory_jobs WHERE session_id = ANY(%s)",
                (session_ids,),
            )
            residue["jobs"] = int((await cur.fetchone())[0])
            if fact_ids:
                await cur.execute(
                    "SELECT count(*) FROM facts WHERE id = ANY(%s)", (fact_ids,)
                )
                residue["facts"] = int((await cur.fetchone())[0])
    finally:
        close = getattr(milvus, "close", None)
        if callable(close):
            close()
    return residue


def _post_chat_sse(
    base_url: str, payload: dict[str, Any]
) -> tuple[int, dict[str, str], list[tuple[str, dict[str, Any]]]]:
    """同步发 POST /api/chat 并收集 SSE 事件（在探针里用 to_thread 调用）。"""
    events: list[tuple[str, dict[str, Any]]] = []
    with (
        httpx2.Client(timeout=300.0) as client,
        client.stream("POST", f"{base_url}/api/chat", json=payload) as response,
    ):
        status = response.status_code
        headers = {key.lower(): value for key, value in response.headers.items()}
        if status != 200:
            return status, headers, events
        current_event = ""
        for raw_line in response.iter_lines():
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            if line.startswith("event: "):
                current_event = line[len("event: ") :].strip()
            elif line.startswith("data: "):
                data = line[len("data: ") :]
                try:
                    parsed = json.loads(data)
                except ValueError:
                    parsed = {"_raw": data}
                events.append((current_event, parsed))
                current_event = ""
    return status, headers, events


async def probe_chat() -> int:
    """T4.1：/api/chat SSE、reasoning 折叠、落库、worker 处理、跨轮入队边界。"""
    cfg = get_settings()
    failures: list[str] = []
    probe_title_prefix = "chat probe"

    def check(condition: bool, message: str) -> None:
        if condition:
            print(f"  OK   {message}")
        else:
            failures.append(message)
            print(f"  FAIL {message}")

    async def find_probe_sessions() -> list[int]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM sessions WHERE title LIKE %s",
                (f"{probe_title_prefix}%",),
            )
            return [int(row[0]) for row in await cur.fetchall()]

    async def wait_jobs_done(
        session_id: int, turn_ids: list[int], timeout_sec: float = 240.0
    ) -> tuple[bool, list[tuple]]:
        deadline = time_module.time() + timeout_sec
        last_rows: list[tuple] = []
        while time_module.time() < deadline:
            async with connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT turn_id, stage, status, error FROM memory_jobs "
                    "WHERE task_type = 'turn' AND session_id = %s ORDER BY id",
                    (session_id,),
                )
                last_rows = list(await cur.fetchall())
            if len(last_rows) >= len(turn_ids) * 4 and all(
                row[2] == "done" for row in last_rows
            ):
                return True, last_rows
            if any(row[2] in ("failed", "partial") for row in last_rows):
                return False, last_rows
            await asyncio.sleep(1.0)
        return False, last_rows

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    backend_dir = Path(__file__).resolve().parents[1]
    log_path = Path(tempfile.gettempdir()) / f"mb_chat_probe_{os.getpid()}.log"
    env = os.environ.copy()
    env["APP_HOST"] = "127.0.0.1"
    env["APP_PORT"] = str(port)
    log_file = log_path.open("w", encoding="utf-8")
    proc: subprocess.Popen | None = None
    session_ids: list[int] = []

    try:
        print("=== 清理上次残留的 chat 探针数据 ===")
        old_ids = await find_probe_sessions()
        old_residue = await _chat_probe_cleanup(cfg, old_ids)
        print(f"  上次残留 sessions={len(old_ids)} 已清理：{old_residue}")

        proc = subprocess.Popen(  # noqa: ASYNC220 - Windows Selector 循环不支持 asyncio 子进程
            [sys.executable, "-m", "app.main"],
            cwd=str(backend_dir),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        base_url = f"http://127.0.0.1:{port}"
        ready = False
        deadline = time_module.time() + 30.0
        while time_module.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                response = httpx2.get(f"{base_url}/openapi.json", timeout=1.0)
            except (httpx2.HTTPError, OSError):
                await asyncio.sleep(0.3)
                continue
            if response.status_code == 200:
                ready = True
                break
            await asyncio.sleep(0.3)
        check(ready, "服务启动并在 30s 内就绪")
        if not ready:
            log_file.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            print("  server log tail:\n" + tail)
            return 1

        print("\n=== turn1：关思考流式 ===")
        status, headers, events = await asyncio.to_thread(
            _post_chat_sse,
            base_url,
            {
                "message": "你好，我叫小明，请记住我对猫毛过敏。",
                "deep_thinking": False,
            },
        )
        check(status == 200, f"turn1 HTTP 200（实际 {status}）")
        check(
            "text/event-stream" in headers.get("content-type", ""),
            "Content-Type 为 text/event-stream",
        )
        names1 = [name for name, _ in events]
        print(f"  events: {names1}")
        check(bool(events) and events[0][0] == "session", "首事件为 session")
        check("reasoning" not in names1, "关思考时无 reasoning 事件")
        content1 = "".join(
            payload["delta"] for name, payload in events if name == "content"
        )
        check(bool(content1.strip()), "收到 content 增量")
        check(
            bool(events) and events[-1][0] == "done",
            "末事件为 done",
        )
        session_payload = events[0][1] if events else {}
        done1 = events[-1][1] if events else {}
        session_id = int(session_payload.get("session_id", 0))
        turn1_id = int(session_payload.get("turn_id", 0))
        if session_id:
            session_ids.append(session_id)
        check(session_payload.get("turn_index") == 1, "turn1 turn_index=1")
        check(done1.get("finish_reason") == "stop", "turn1 finish_reason=stop")
        recall_event = next((p for n, p in events if n == "recall"), None)
        check(
            recall_event is not None
            and set(recall_event) == {"queries", "time_range", "items"},
            "recall 事件字段齐全",
        )

        print("\n=== turn2：开思考 + 历史窗口 ===")
        status2, _, events2 = await asyncio.to_thread(
            _post_chat_sse,
            base_url,
            {
                "session_id": session_id,
                "message": "我刚才说我叫什么？我对什么过敏？",
                "deep_thinking": True,
            },
        )
        check(status2 == 200, f"turn2 HTTP 200（实际 {status2}）")
        names2 = [name for name, _ in events2]
        print(f"  events: {names2}")
        reasoning2 = "".join(
            payload["delta"] for name, payload in events2 if name == "reasoning"
        )
        content2 = "".join(
            payload["delta"] for name, payload in events2 if name == "content"
        )
        done2 = next((p for n, p in events2 if n == "done"), {})
        session2 = next((p for n, p in events2 if n == "session"), {})
        check(bool(reasoning2.strip()), "开思考时有 reasoning 内容")
        check(bool(content2.strip()), "turn2 收到 content")
        check("小明" in content2, "turn2 回答含 小明")
        check("猫" in content2, "turn2 回答含 猫")
        check(session2.get("turn_index") == 2, "turn2 turn_index=2")
        check(done2.get("finish_reason") == "stop", "turn2 finish_reason=stop")
        turn2_id = int(session2.get("turn_id", 0))
        check(
            done2.get("reasoning_ms", 0) >= 0 and done2.get("elapsed_ms", 0) > 0,
            "done 含 reasoning_ms / elapsed_ms",
        )

        print("\n=== 落库断言 ===")
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id, turn_index FROM turns WHERE session_id = %s "
                "ORDER BY turn_index",
                (session_id,),
            )
            turns = [(int(r[0]), int(r[1])) for r in await cur.fetchall()]
        check(
            [idx for _, idx in turns] == [1, 2]
            and {tid for tid, _ in turns} == {turn1_id, turn2_id},
            "turns 两行且 turn_index=1,2",
        )
        rows_by_turn: dict[int, list[tuple]] = {}
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT m.turn_id, m.role, m.content, m.reasoning_content "
                "FROM messages m JOIN turns t ON t.id = m.turn_id "
                "WHERE t.session_id = %s ORDER BY m.turn_id, m.id",
                (session_id,),
            )
            for row in await cur.fetchall():
                rows_by_turn.setdefault(int(row[0]), []).append(tuple(row))
        roles1 = [row[1] for row in rows_by_turn.get(turn1_id, [])]
        roles2 = [row[1] for row in rows_by_turn.get(turn2_id, [])]
        check(roles1 == ["user", "assistant"], "turn1 恰 1 user + 1 assistant")
        check(roles2 == ["user", "assistant"], "turn2 恰 1 user + 1 assistant")
        if roles1 == ["user", "assistant"]:
            check(
                rows_by_turn[turn1_id][1][2] == content1,
                "turn1 assistant 内容 = 拼接 delta",
            )
            check(
                not rows_by_turn[turn1_id][1][3],
                "turn1 assistant reasoning_content 为空",
            )
        if roles2 == ["user", "assistant"]:
            check(
                rows_by_turn[turn2_id][1][2] == content2,
                "turn2 assistant 内容 = 拼接 delta",
            )
            check(
                bool(rows_by_turn[turn2_id][1][3]),
                "turn2 assistant 落库 reason_content",
            )

        print("\n=== worker 队列与跨轮入队 ===")
        ok, job_rows = await wait_jobs_done(session_id, [turn1_id, turn2_id])
        print(f"  turn jobs: {[(r[0], r[1], r[2]) for r in job_rows]}")
        check(ok, "两轮 8 个 turn job 全部 done")
        check(
            len(job_rows) == 8 and all(row[2] == "done" for row in job_rows),
            "每轮恰好 4 个 stage 且全部 done",
        )
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT count(*) FROM chunks WHERE session_id = %s", (session_id,)
            )
            chunk_count = int((await cur.fetchone())[0])
            await cur.execute(
                "SELECT count(*) FROM memory_jobs WHERE session_id = %s "
                "AND task_type <> 'turn'",
                (session_id,),
            )
            cross_count = int((await cur.fetchone())[0])
        check(chunk_count > 0, f"chunks 表非空（{chunk_count}）")
        check(cross_count == 0, "2 轮不触发 summarize/reflect job")
    finally:
        try:
            if session_ids:
                residue = await _chat_probe_cleanup(cfg, session_ids)
                print(f"\n  cleanup：{residue}")
                if any(residue.values()):
                    failures.append(f"chat 探针清理不完整: {residue}")
            else:
                print("\n  cleanup：无 session 需清理")
        finally:
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
            log_file.close()
            try:
                log_path.unlink(missing_ok=True)
            except OSError:
                pass

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_prompt() -> int:
    """T4.2：七段组装、pinned/priority 排序与封顶、stale 标注、V35 去重、latest_reminder。"""
    cfg = get_settings()
    failures: list[str] = []
    title = "prompt probe"

    def check(condition: bool, message: str) -> None:
        if condition:
            print(f"  OK   {message}")
        else:
            failures.append(message)
            print(f"  FAIL {message}")

    async def find_probe_sessions() -> list[int]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT id FROM sessions WHERE title = %s", (title,))
            return [int(row[0]) for row in await cur.fetchall()]

    old_ids = await find_probe_sessions()
    old_residue = await _chat_probe_cleanup(cfg, old_ids)
    print(f"=== 清理上次残留的 prompt 探针数据 ===\n  残留：{old_residue}")

    session_id = 0
    try:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES (%s) RETURNING id", (title,)
            )
            session_id = int((await cur.fetchone())[0])
            turn_ids: dict[int, int] = {}
            for index in range(1, 12):
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index) VALUES (%s, %s) "
                    "RETURNING id",
                    (session_id, index),
                )
                tid = int((await cur.fetchone())[0])
                turn_ids[index] = tid
                await cur.execute(
                    "INSERT INTO messages (turn_id, role, content) "
                    "VALUES (%s, 'user', %s), (%s, 'assistant', %s)",
                    (
                        tid,
                        f"第{index}轮用户",
                        tid,
                        f"第{index}轮助手",
                    ),
                )
            await cur.execute(
                "INSERT INTO turns (session_id, turn_index) VALUES (%s, 12) "
                "RETURNING id",
                (session_id,),
            )
            current_turn_id = int((await cur.fetchone())[0])
            turn_ids[12] = current_turn_id
            current_message = "我昨天说的那个电影好看吗"
            await cur.execute(
                "INSERT INTO messages (turn_id, role, content) VALUES (%s, 'user', %s)",
                (current_turn_id, current_message),
            )

            evidence_turn = turn_ids[1]
            base = datetime(2026, 1, 1, tzinfo=UTC)
            fact_rows: list[tuple] = [
                ("name", "小明", base, 0),
                ("allergy", "猫毛", base, 0),
                ("occupation", "工程师", base, 0),
                ("city", "武汉", base, 0),
            ]
            for index in range(1, 81):
                fact_rows.append(
                    (
                        "likes",
                        f"探针pr-爱好{index:03d}",
                        base + timedelta(minutes=index),
                        1 if index % 10 == 0 else 0,
                    )
                )
            for predicate, obj, confirmed, recall_count in fact_rows:
                await cur.execute(
                    "INSERT INTO facts (subject, predicate, object, status, "
                    "evidence_turn_id, evidence_quote, last_confirmed_at, "
                    "recall_count) VALUES ('user', %s, %s, 'active', %s, %s, %s, %s)",
                    (predicate, obj, evidence_turn, obj, confirmed, recall_count),
                )
            await cur.execute(
                "INSERT INTO summaries (session_id, version, range_start, "
                "range_end, topic, open_items, tone, stale) "
                "VALUES (%s, 1, 1, 5, '旧话题', '未决事', '平稳', true)",
                (session_id,),
            )
            await cur.execute(
                "INSERT INTO reflections (session_id, version, range_start, "
                "range_end, content, stale) "
                "VALUES (%s, 1, 1, 10, '旧画像正文', true)",
                (session_id,),
            )

        now = datetime(2026, 12, 9, 10, 0, tzinfo=timezone(timedelta(hours=8)))
        recalls = [
            episodic.Recall(
                pk=910001,
                kind="chunk",
                text="窗口内片段",
                session_id=session_id,
                turn_id=turn_ids[8],
                created_at=0,
            ),
            episodic.Recall(
                pk=910002,
                kind="chunk",
                text="旧轮片段",
                session_id=session_id,
                turn_id=turn_ids[1],
                created_at=0,
                annotation=episodic.CHUNK_ANNOTATION,
            ),
            episodic.Recall(
                pk=910003,
                kind="chunk",
                text="旧轮片段",
                session_id=session_id,
                turn_id=turn_ids[2],
                created_at=0,
            ),
            episodic.Recall(
                pk=910004,
                kind="fact",
                text="用户 喜欢 香蕉",
                session_id=session_id,
                turn_id=turn_ids[1],
                created_at=0,
            ),
        ]
        result = await prompt.build_prompt(
            session_id,
            current_turn_id,
            current_message,
            recalls=recalls,
            persona_text="测试人设：你叫小忆。",
            now=now,
        )
        system = result.messages[0]["content"]
        print(f"\n  sections keys: {list(result.sections)}")
        print(f"  latest_reminder: {result.date_reminder}")
        print(f"  dropped_recall_pks: {result.dropped_recall_pks}")
        print(f"  system chars: {len(system)}, messages: {len(result.messages)}")

        print("\n=== 分段与顺序 ===")
        check(system.startswith("测试人设：你叫小忆。"), "system 以人设开头")
        headers = [
            "【常驻档案】",
            "【其余档案】",
            "【反思画像】",
            "【滚动摘要】",
            "【召回片段】",
            prompt.CONFLICT_PRIORITY_TEXT,
        ]
        positions = [system.find(header) for header in headers]
        check(all(pos >= 0 for pos in positions), "七段标题与冲突优先级齐全")
        check(positions == sorted(positions), "分段顺序正确")
        check("档案 > 检索原文 > 摘要" in system, "冲突优先级原句存在")
        check(
            jobs.STALE_ANNOTATION in result.sections["reflection"]
            and jobs.STALE_ANNOTATION in result.sections["summary"],
            "stale reflection/summary 各带统一标注",
        )

        print("\n=== 档案排序与封顶 ===")
        pinned_section = result.sections["pinned_profile"]
        profile_section = result.sections["profile"]
        check(
            "用户 姓名 小明" in pinned_section and "用户 过敏 猫毛" in pinned_section,
            "pinned 事实进入常驻档案（中文渲染）",
        )
        check("用户 姓名 小明" not in profile_section, "pinned 事实不重复进其余档案")
        profile_lines = [
            line for line in profile_section.splitlines() if line.startswith("- ")
        ]
        pinned_lines = [
            line for line in pinned_section.splitlines() if line.startswith("- ")
        ]
        print(
            f"  pinned={len(pinned_lines)} profile={len(profile_lines)} "
            f"total={len(pinned_lines) + len(profile_lines)}"
        )
        check(
            len(pinned_lines) + len(profile_lines) == 80,
            "pinned + 其余合计封顶 80",
        )
        check(
            "探针pr-爱好001" not in system and "探针pr-爱好004" not in system,
            "低优先级尾巴（最旧四条）被截断",
        )
        check(
            "探针pr-爱好005" in profile_section and "探针pr-爱好080" in profile_section,
            "应保留的事实仍在",
        )
        check(
            profile_section.index("工程师") < profile_section.index("探针pr-爱好080"),
            "priority 高（职业 3）在喜欢（2）之前",
        )
        check(
            profile_section.index("探针pr-爱好080")
            < profile_section.index("探针pr-爱好005"),
            "同档 last_confirmed_at 新在前",
        )

        print("\n=== V35 去重与标注 ===")
        check(
            result.dropped_recall_pks == [910001, 910003],
            "窗口内 chunk 与重复文本被丢弃且记录 pk",
        )
        recalls_section = result.sections["recalls"]
        check("窗口内片段" not in recalls_section, "窗口内 chunk 不进入召回段")
        check(
            "旧轮片段" in recalls_section
            and episodic.CHUNK_ANNOTATION in recalls_section,
            "旧轮 chunk 保留且带否认标注",
        )
        check(
            recalls_section.count("旧轮片段") == 1,
            "重复文本只保留一条",
        )
        check("用户 喜欢 香蕉" in recalls_section, "fact-kind 召回保留")

        print("\n=== 消息顺序与 latest_reminder ===")
        roles = [message["role"] for message in result.messages]
        check(result.messages[0]["role"] == "system", "首条为 system")
        check(roles.count("latest_reminder") == 1, "全 prompt 只有一条 latest_reminder")
        check(
            result.messages[-2]
            == {
                "role": "latest_reminder",
                "content": "2026-12-09,星期三,武汉,Web,中文",
            },
            "latest_reminder 格式正确且紧挨本轮 user",
        )
        check(
            result.messages[-1] == {"role": "user", "content": current_message},
            "末条为本轮 user 消息",
        )
        history = result.messages[1:-2]
        check(
            len(history) == 14
            and history[0]["content"] == "第5轮用户"
            and history[-1]["content"] == "第11轮助手",
            "历史为窗口内本轮之前的 7 轮（14 条）且排除当前轮",
        )
        check(
            all(message["content"] != current_message for message in history),
            "当前轮 user 消息不重复出现在历史",
        )
    finally:
        if session_id:
            residue = await _chat_probe_cleanup(cfg, [session_id])
            print(f"\n  cleanup：{residue}")
            if any(residue.values()):
                failures.append(f"prompt 探针清理不完整: {residue}")

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


def _read_memory_events(
    url: str,
    events_out: list[tuple[str, dict[str, Any]]],
    ready_event: threading.Event,
    stop_event: threading.Event,
    errors: list[str],
    headers_out: dict[str, str],
) -> None:
    """SSE 订阅线程：收集 ready 之后的事件直到连接关闭/停止。"""
    try:
        with (
            httpx2.Client(timeout=60.0) as client,
            client.stream("GET", url) as response,
        ):
            headers_out.update(
                {key.lower(): value for key, value in response.headers.items()}
            )
            if response.status_code != 200:
                errors.append(f"SSE status={response.status_code}")
                return
            current_event = ""
            for raw_line in response.iter_lines():
                if stop_event.is_set():
                    break
                line = (
                    raw_line.decode("utf-8")
                    if isinstance(raw_line, bytes)
                    else raw_line
                )
                if line.startswith("event: "):
                    current_event = line[len("event: ") :].strip()
                elif line.startswith("data: "):
                    data = line[len("data: ") :]
                    try:
                        parsed = json.loads(data)
                    except ValueError:
                        parsed = {"_raw": data}
                    if current_event == "ready":
                        ready_event.set()
                    else:
                        events_out.append((current_event, parsed))
                    current_event = ""
    except (httpx2.HTTPError, OSError) as exc:
        if not stop_event.is_set():
            errors.append(f"SSE reader: {type(exc).__name__}")


async def probe_events() -> int:
    """T4.3：EventBus / SSE 端点 / pipeline 成功与失败发布 memory_updated。"""
    cfg = get_settings()
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if condition:
            print(f"  OK   {message}")
        else:
            failures.append(message)
            print(f"  FAIL {message}")

    async def find_probe_sessions() -> list[int]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM sessions WHERE title LIKE 'events probe%'"
            )
            return [int(row[0]) for row in await cur.fetchall()]

    async def seed_session(
        title: str,
        *,
        turns: int,
        message: str | None = None,
        summary_version: int | None = None,
    ) -> tuple[int, dict[int, int]]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES (%s) RETURNING id", (title,)
            )
            sid = int((await cur.fetchone())[0])
            mapping: dict[int, int] = {}
            for index in range(1, turns + 1):
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index) VALUES (%s, %s) "
                    "RETURNING id",
                    (sid, index),
                )
                tid = int((await cur.fetchone())[0])
                mapping[index] = tid
                if message is not None and index == 1:
                    await cur.execute(
                        "INSERT INTO messages (turn_id, role, content) "
                        "VALUES (%s, 'user', %s)",
                        (tid, message),
                    )
            if summary_version is not None:
                await cur.execute(
                    "INSERT INTO summaries (session_id, version, range_start, "
                    "range_end, topic, open_items, tone) "
                    "VALUES (%s, %s, 1, 1, '探针话题', '无', '平稳')",
                    (sid, summary_version),
                )
        return sid, mapping

    old_ids = await find_probe_sessions()
    old_residue = await _chat_probe_cleanup(cfg, old_ids)
    print(f"=== 清理上次残留的 events 探针数据 ===\n  残留：{old_residue}")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    backend_dir = Path(__file__).resolve().parents[1]
    log_path = Path(tempfile.gettempdir()) / f"mb_events_probe_{os.getpid()}.log"
    env = os.environ.copy()
    env["APP_HOST"] = "127.0.0.1"
    env["APP_PORT"] = str(port)
    # 只让子进程的辅助 DeepSeek 调用快速失败，用于稳定触发 failed 事件
    env["DEEPSEEK_API_KEY"] = "sk-probe-invalid-key"
    env["DEEPSEEK_MAX_RETRIES"] = "0"
    env["DEEPSEEK_TIMEOUT_SEC"] = "5"
    log_file = log_path.open("w", encoding="utf-8")
    proc: subprocess.Popen | None = None
    session_ids: list[int] = []
    stop_event = threading.Event()
    threads: list[threading.Thread] = []

    try:
        proc = subprocess.Popen(  # noqa: ASYNC220 - Windows Selector 循环不支持 asyncio 子进程
            [sys.executable, "-m", "app.main"],
            cwd=str(backend_dir),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        base_url = f"http://127.0.0.1:{port}"
        ready = False
        deadline = time_module.time() + 30.0
        while time_module.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                response = httpx2.get(f"{base_url}/openapi.json", timeout=1.0)
            except (httpx2.HTTPError, OSError):
                await asyncio.sleep(0.3)
                continue
            if response.status_code == 200:
                ready = True
                break
            await asyncio.sleep(0.3)
        check(ready, "服务启动并在 30s 内就绪")
        if not ready:
            log_file.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            print("  server log tail:\n" + tail)
            return 1

        sid_a, turns_a = await seed_session(
            "events probe A", turns=1, summary_version=3
        )
        sid_b, turns_b = await seed_session(
            "events probe B", turns=1, message="探针失败轮次消息"
        )
        sid_c, turns_c = await seed_session("events probe C", turns=1)
        sid_d, turns_d = await seed_session("events probe D", turns=12)
        session_ids.extend([sid_a, sid_b, sid_c, sid_d])
        turn_a1, turn_b1, turn_c1, turn_d12 = (
            turns_a[1],
            turns_b[1],
            turns_c[1],
            turns_d[12],
        )

        streams: list[list[tuple[str, dict[str, Any]]]] = [[], []]
        ready_events = [threading.Event(), threading.Event()]
        reader_errors: list[str] = []
        headers_list: list[dict[str, str]] = [{}, {}]
        for index in range(2):
            thread = threading.Thread(
                target=_read_memory_events,
                args=(
                    f"{base_url}/api/memory/events",
                    streams[index],
                    ready_events[index],
                    stop_event,
                    reader_errors,
                    headers_list[index],
                ),
                daemon=True,
            )
            thread.start()
            threads.append(thread)
        ready_results = []
        for event in ready_events:
            ready_results.append(await asyncio.to_thread(event.wait, 10.0))
        both_ready = all(ready_results)
        check(both_ready, "两个 SSE 订阅者都收到 ready")
        check(
            all(
                "text/event-stream" in headers.get("content-type", "")
                for headers in headers_list
            ),
            "SSE Content-Type 为 text/event-stream",
        )

        await jobs.enqueue_turn_jobs(turn_a1)
        await jobs.enqueue_turn_jobs(turn_b1)
        await jobs.enqueue_cross_turn_job(
            "summarize", sid_c, 1, 1, trigger_turn_id=turn_c1
        )
        await jobs.enqueue_cross_turn_job(
            "summarize", sid_d, 1, 4, trigger_turn_id=turn_d12
        )

        deadline = time_module.time() + 120.0
        while time_module.time() < deadline:
            if all(len(items) >= 4 for items in streams):
                break
            await asyncio.sleep(0.5)
        print(f"\n  stream0 events: {streams[0]}")
        print(f"  stream1 events: {streams[1]}")
        check(not reader_errors, f"SSE 读取无错误（{reader_errors}）")
        check(
            len(streams[0]) == 4 and len(streams[1]) == 4,
            "两个订阅者各收到 4 条 memory_updated",
        )

        expected_keys = {
            "turn_id",
            "status",
            "added",
            "updated",
            "retracted",
            "summary_version",
        }
        payloads = [payload for _, payload in streams[0]]
        check(
            all(name == "memory_updated" for name, _ in streams[0]),
            "事件名均为 memory_updated",
        )
        check(
            all(set(payload) == expected_keys for payload in payloads),
            "payload 键集合恰好 6 个",
        )
        by_key = {
            (payload["turn_id"], payload["status"]): payload for payload in payloads
        }
        check(
            by_key.get((turn_a1, "done"), {}).get("summary_version") == 3,
            "成功 turn 事件 status=done 且 summary_version=3",
        )
        check((turn_b1, "failed") in by_key, "失败 turn 事件 status=failed")
        check(
            by_key.get((turn_c1, "done"), {}).get("summary_version") is None,
            "成功 summarize 事件 status=done",
        )
        check((turn_d12, "failed") in by_key, "失败 summarize 事件 status=failed")
        check(
            all(
                payload["added"] == 0
                and payload["updated"] == 0
                and payload["retracted"] == 0
                for payload in payloads
            ),
            "无事实写入的探针事件计数均为 0",
        )
        sorted_first = sorted(
            json.dumps(payload, ensure_ascii=False, sort_keys=True)
            for _, payload in streams[0]
        )
        sorted_second = sorted(
            json.dumps(payload, ensure_ascii=False, sort_keys=True)
            for _, payload in streams[1]
        )
        check(sorted_first == sorted_second, "两个订阅者收到相同 payload")
    finally:
        stop_event.set()
        if session_ids:
            residue = await _chat_probe_cleanup(cfg, session_ids)
            print(f"\n  cleanup：{residue}")
            if any(residue.values()):
                failures.append(f"events 探针清理不完整: {residue}")
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        for thread in threads:
            thread.join(timeout=5)
        log_file.close()
        try:
            log_path.unlink(missing_ok=True)
        except OSError:
            pass

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_api_read() -> int:
    """T4.4：只读接口、手动软删除、重试入口、V51 竞态加固（真 PG/Milvus/百炼）。"""
    cfg = get_settings()
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if condition:
            print(f"  OK   {message}")
        else:
            failures.append(message)
            print(f"  FAIL {message}")

    async def find_probe_sessions() -> list[int]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM sessions WHERE title LIKE 'api_read probe%'"
            )
            return [int(row[0]) for row in await cur.fetchall()]

    old_ids = await find_probe_sessions()
    old_residue = await _chat_probe_cleanup(cfg, old_ids)
    print(f"=== 清理上次残留的 api_read 探针数据 ===\n  残留：{old_residue}")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    backend_dir = Path(__file__).resolve().parents[1]
    log_path = Path(tempfile.gettempdir()) / f"mb_api_read_probe_{os.getpid()}.log"
    env = os.environ.copy()
    env["APP_HOST"] = "127.0.0.1"
    env["APP_PORT"] = str(port)
    env["DEEPSEEK_API_KEY"] = "sk-probe-invalid-key"
    env["DEEPSEEK_MAX_RETRIES"] = "0"
    env["DEEPSEEK_TIMEOUT_SEC"] = "5"
    log_file = log_path.open("w", encoding="utf-8")
    proc: subprocess.Popen | None = None
    session_ids: list[int] = []
    milvus = make_milvus_client(cfg)

    def http(
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> tuple[int, Any]:
        with httpx2.Client(timeout=60.0) as client:
            response = client.request(
                method,
                f"http://127.0.0.1:{port}{path}",
                params=params,
                json=json_body,
            )
            try:
                body = response.json()
            except ValueError:
                body = response.text
            return response.status_code, body

    try:
        proc = subprocess.Popen(  # noqa: ASYNC220 - Windows Selector 循环不支持 asyncio 子进程
            [sys.executable, "-m", "app.main"],
            cwd=str(backend_dir),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        ready = False
        deadline = time_module.time() + 30.0
        while time_module.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                status_code, _ = http("GET", "/openapi.json")
            except (httpx2.HTTPError, OSError):
                await asyncio.sleep(0.3)
                continue
            if status_code == 200:
                ready = True
                break
            await asyncio.sleep(0.3)
        check(ready, "服务启动并在 30s 内就绪")
        if not ready:
            log_file.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            print("  server log tail:\n" + tail)
            return 1

        # ---------- 造数：S1 主会话 / R 重试会话 / V51 竞态会话 ----------
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES ('api_read probe A') RETURNING id"
            )
            sid = int((await cur.fetchone())[0])
            session_ids.append(sid)
            turns: dict[int, int] = {}
            for index in range(1, 10):
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index) VALUES (%s, %s) "
                    "RETURNING id",
                    (sid, index),
                )
                tid = int((await cur.fetchone())[0])
                turns[index] = tid
                await cur.execute(
                    "INSERT INTO messages (turn_id, role, content) "
                    "VALUES (%s, 'user', %s), (%s, 'assistant', %s)",
                    (
                        tid,
                        f"A_第{index}轮用户",
                        tid,
                        f"A_第{index}轮助手",
                    ),
                )
            await cur.execute(
                "SELECT FLOOR(EXTRACT(EPOCH FROM created_at))::BIGINT "
                "FROM turns WHERE id = %s",
                (turns[5],),
            )
            turn5_epoch = int((await cur.fetchone())[0])

            async def insert_fact(
                predicate: str,
                obj: str,
                turn_id: int,
                *,
                status_value: str = "active",
            ) -> int:
                if status_value == "retracted":
                    await cur.execute(
                        "INSERT INTO facts (subject, predicate, object, status, "
                        "retracted_at, evidence_turn_id, evidence_quote) "
                        "VALUES ('user', %s, %s, 'retracted', now(), %s, %s) "
                        "RETURNING id",
                        (predicate, obj, turn_id, f"证据:{obj}"),
                    )
                else:
                    await cur.execute(
                        "INSERT INTO facts (subject, predicate, object, status, "
                        "evidence_turn_id, evidence_quote) "
                        "VALUES ('user', %s, %s, %s, %s, %s) RETURNING id",
                        (predicate, obj, status_value, turn_id, f"证据:{obj}"),
                    )
                return int((await cur.fetchone())[0])

            await insert_fact("name", "探针ap-小明", turns[1])
            search_fact_id = await insert_fact("likes", "探针ap-搜索香蕉", turns[5])
            delete_fact_id = await insert_fact("likes", "探针ap-删除苹果", turns[5])
            await insert_fact(
                "likes", "探针ap-旧橘子", turns[1], status_value="superseded"
            )
            await insert_fact(
                "likes", "探针ap-旧梨", turns[1], status_value="retracted"
            )
            await cur.execute(
                "INSERT INTO summaries (session_id, version, range_start, range_end, "
                "topic, open_items, tone) VALUES "
                "(%s, 1, 1, 3, '旧摘要', '旧未决', '平静'), "
                "(%s, 2, 1, 5, '新摘要', '新未决', '轻松')",
                (sid, sid),
            )
            await cur.execute(
                "INSERT INTO reflections (session_id, version, range_start, "
                "range_end, content) VALUES "
                "(%s, 1, 1, 5, '旧画像'), (%s, 2, 1, 9, '新画像')",
                (sid, sid),
            )
            chunk_text = "探针ap-搜索香蕉 是用户喜欢的水果"
            await cur.execute(
                "INSERT INTO chunks (turn_id, session_id, seq, text) "
                "VALUES (%s, %s, 0, %s) RETURNING id",
                (turns[5], sid, chunk_text),
            )
            chunk_id = int((await cur.fetchone())[0])

        search_fact_text = predicates.render_fact("user", "likes", "探针ap-搜索香蕉")
        delete_fact_text = predicates.render_fact("user", "likes", "探针ap-删除苹果")
        vectors = await embed_texts([chunk_text, search_fact_text, delete_fact_text])
        milvus.upsert(
            cfg.milvus_collection,
            [
                {
                    "pk": chunk_id,
                    "kind": "chunk",
                    "text": chunk_text,
                    "text_raw": build_text_raw(chunk_text),
                    "dense": vectors[0],
                    "session_id": sid,
                    "turn_id": turns[5],
                    "created_at": turn5_epoch,
                },
                {
                    "pk": search_fact_id,
                    "kind": "fact",
                    "text": search_fact_text,
                    "text_raw": build_text_raw(search_fact_text),
                    "dense": vectors[1],
                    "session_id": sid,
                    "turn_id": turns[5],
                    "created_at": turn5_epoch,
                },
                {
                    "pk": delete_fact_id,
                    "kind": "fact",
                    "text": delete_fact_text,
                    "text_raw": build_text_raw(delete_fact_text),
                    "dense": vectors[2],
                    "session_id": sid,
                    "turn_id": turns[5],
                    "created_at": turn5_epoch,
                },
            ],
        )

        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES ('api_read probe retry') "
                "RETURNING id"
            )
            sid_r = int((await cur.fetchone())[0])
            session_ids.append(sid_r)
            await cur.execute(
                "INSERT INTO turns (session_id, turn_index) VALUES (%s, 1) "
                "RETURNING id",
                (sid_r,),
            )
            turn_r1 = int((await cur.fetchone())[0])
            for stage, status_value in (
                ("embed", "done"),
                ("extract", "failed"),
                ("resolve", "done"),
                ("fact_index", "done"),
            ):
                await cur.execute(
                    "INSERT INTO memory_jobs (task_type, session_id, turn_id, "
                    "stage, status, error) VALUES ('turn', %s, %s, %s, %s, %s)",
                    (
                        sid_r,
                        turn_r1,
                        stage,
                        status_value,
                        "probe failure" if status_value == "failed" else None,
                    ),
                )

            await cur.execute(
                "INSERT INTO sessions (title) VALUES ('api_read probe race') "
                "RETURNING id"
            )
            sid_v = int((await cur.fetchone())[0])
            session_ids.append(sid_v)
            race_turns: dict[int, int] = {}
            for index in range(1, 6):
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index) VALUES (%s, %s) "
                    "RETURNING id",
                    (sid_v, index),
                )
                race_turns[index] = int((await cur.fetchone())[0])
            await cur.execute(
                "INSERT INTO facts (subject, predicate, object, status, "
                "evidence_turn_id, evidence_quote) "
                "VALUES ('user', 'likes', '探针ap-竞态香蕉', 'active', %s, %s) "
                "RETURNING id",
                (race_turns[5], "证据:竞态"),
            )
            race_fact_id = int((await cur.fetchone())[0])
            await cur.execute(
                "INSERT INTO summaries (session_id, version, range_start, range_end, "
                "topic, open_items, tone, stale, stale_reason) "
                "VALUES (%s, 1, 1, 5, '竞态摘要', '无', '平静', true, %s)",
                (sid_v, race_fact_id),
            )
            await cur.execute(
                "INSERT INTO memory_jobs (task_type, session_id, range_start, "
                "range_end, trigger_turn_id, status, attempts, heartbeat_at) "
                "VALUES ('summarize', %s, 1, 5, %s, 'running', 1, now()) "
                "RETURNING id",
                (sid_v, race_turns[5]),
            )
            race_job_id = int((await cur.fetchone())[0])

        # ---------- sessions / history ----------
        print("\n=== sessions / history ===")
        code, body = http("GET", "/api/sessions")
        check(
            code == 200
            and any(item["id"] == sid for item in body["items"])
            and set(body["items"][0]) == {"id", "title", "created_at", "updated_at"},
            "GET /api/sessions 列表形状正确且含探针会话",
        )
        code, body = http(
            "POST", "/api/sessions", json_body={"title": "  api_read probe B  "}
        )
        check(
            code == 200 and body.get("title") == "api_read probe B",
            "POST /api/sessions 创建并 trim title",
        )
        if code == 200:
            session_ids.append(int(body["id"]))
        code, body = http("GET", f"/api/history/{sid}")
        check(
            code == 200
            and body["session_id"] == sid
            and len(body["turns"]) == 9
            and [t["turn_index"] for t in body["turns"]] == list(range(1, 10))
            and all(len(t["messages"]) == 2 for t in body["turns"])
            and set(body["turns"][0]["messages"][0])
            == {"id", "role", "content", "reasoning_content", "created_at"},
            "GET /api/history 分组/顺序/字段正确",
        )
        check(http("GET", "/api/history/999999999")[0] == 404, "history 不存在会话 404")

        # ---------- profile ----------
        print("\n=== profile ===")
        code, body = http("GET", "/api/memory/profile")
        items = body["items"] if code == 200 else []
        by_obj = {item["object"]: item for item in items}
        check(
            code == 200
            and "探针ap-删除苹果" in by_obj
            and by_obj["探针ap-删除苹果"]["text"] == "用户 喜欢 探针ap-删除苹果"
            and by_obj["探针ap-删除苹果"]["status"] == "active"
            and "evidence_quote" in by_obj["探针ap-删除苹果"],
            "GET /api/memory/profile 含全部字段与渲染文本",
        )
        check(
            any(
                item["status"] == "superseded" and item["object"] == "探针ap-旧橘子"
                for item in items
            )
            and any(
                item["status"] == "retracted" and item["object"] == "探针ap-旧梨"
                for item in items
            ),
            "profile 含 superseded / retracted 行",
        )
        code, body = http("GET", "/api/memory/profile", params={"status": "superseded"})
        check(
            code == 200
            and body["items"]
            and all(item["status"] == "superseded" for item in body["items"]),
            "profile status 过滤生效",
        )
        check(
            http("GET", "/api/memory/profile", params={"status": "bogus"})[0] == 422,
            "profile 非法 status 422",
        )

        # ---------- short-term / reflection ----------
        print("\n=== short-term / reflection ===")
        code, body = http("GET", "/api/memory/short-term", params={"session_id": sid})
        check(
            code == 200
            and len(body["window"]) == 16
            and body["window"][0]["turn_index"] == 2
            and body["summary_version"] == 2
            and body["summary"]["version"] == 2
            and body["summary"]["stale"] is False,
            "short-term 窗口 8 轮 16 条 + summary_version=2",
        )
        check(
            http("GET", "/api/memory/short-term", params={"session_id": 999999999})[0]
            == 404,
            "short-term 不存在会话 404",
        )
        code, body = http("GET", "/api/memory/reflection", params={"session_id": sid})
        check(
            code == 200
            and body["latest"]["version"] == 2
            and [v["version"] for v in body["versions"]] == [2, 1],
            "reflection 最新版与历史版本倒序",
        )
        check(
            http("GET", "/api/memory/reflection", params={"session_id": 999999999})[0]
            == 404,
            "reflection 不存在会话 404",
        )

        # ---------- jobs / retry ----------
        print("\n=== jobs / retry ===")
        code, body = http("GET", "/api/memory/jobs", params={"session_id": sid_r})
        check(
            code == 200
            and len(body["items"]) == 4
            and [item["id"] for item in body["items"]]
            == sorted([item["id"] for item in body["items"]], reverse=True)
            and all(
                "created_at" in item and "updated_at" in item for item in body["items"]
            ),
            "GET /api/memory/jobs 排序与字段正确",
        )
        code, body = http(
            "GET",
            "/api/memory/jobs",
            params={"session_id": sid_r, "status": "failed", "limit": 2},
        )
        check(
            code == 200
            and len(body["items"]) == 1
            and body["items"][0]["stage"] == "extract",
            "jobs status/turn 过滤与 limit 生效",
        )
        check(
            http("GET", "/api/memory/jobs", params={"status": "bogus"})[0] == 422,
            "jobs 非法 status 422",
        )
        check(
            http("GET", "/api/memory/jobs", params={"limit": 0})[0] == 422
            and http("GET", "/api/memory/jobs", params={"limit": 501})[0] == 422,
            "jobs limit 越界 422",
        )
        code, body = http("POST", f"/api/memory/retry/{turn_r1}")
        check(
            code == 200
            and body["turn_id"] == turn_r1
            and body["requeued"] == ["extract", "resolve", "fact_index"],
            "retry 复位 failed 及下游 done stage",
        )
        deadline = time_module.time() + 20.0
        all_done = False
        while time_module.time() < deadline:
            code, body = http("GET", "/api/memory/jobs", params={"session_id": sid_r})
            if code == 200 and all(item["status"] == "done" for item in body["items"]):
                all_done = True
                break
            await asyncio.sleep(0.3)
        check(all_done, "retry 后 4 个 stage 全部 done（空轮次免 LLM）")
        code, body = http("POST", f"/api/memory/retry/{turn_r1}")
        check(code == 200 and body["requeued"] == [], "全 done 时 retry 幂等返回空")
        check(
            http("POST", "/api/memory/retry/999999999")[0] == 404, "retry 未知 turn 404"
        )

        # ---------- search ----------
        print("\n=== search ===")
        code, body = http("GET", "/api/memory/search", params={"q": "探针ap-搜索香蕉"})
        expected_item_keys = {
            "pk",
            "kind",
            "text",
            "session_id",
            "turn_id",
            "created_at",
            "dense_cosine",
            "bm25",
            "bm25_raw",
            "paths",
            "best_rank",
            "rrf",
            "final",
            "in_time_range",
            "kept_by_floor",
            "annotation",
            "selected",
        }
        items = body.get("items", []) if code == 200 else []
        check(
            code == 200
            and body["query"] == "探针ap-搜索香蕉"
            and body["queries"] == ["探针ap-搜索香蕉"]
            and body["time_range"] is None,
            "search 基本响应结构正确",
        )
        check(
            bool(items)
            and all(set(item) == expected_item_keys for item in items)
            and any(
                item["pk"] == chunk_id and item["kind"] == "chunk" for item in items
            )
            and any(
                item["pk"] == search_fact_id and item["kind"] == "fact"
                for item in items
            ),
            "search 返回全部候选与字段集合（含 chunk / fact）",
        )
        check(
            any(item["selected"] for item in items)
            and all(isinstance(item["selected"], bool) for item in items),
            "search selected 标记存在",
        )
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT recall_count, last_recalled_at FROM facts WHERE id = %s",
                (search_fact_id,),
            )
            recall_count, last_recalled = await cur.fetchone()
        check(
            int(recall_count) == 0 and last_recalled is None,
            "search 只读：未回写 recall_count / last_recalled_at",
        )
        code, body = http(
            "GET", "/api/memory/search", params={"q": "昨天 探针ap-搜索香蕉"}
        )
        check(
            code == 200
            and isinstance(body.get("time_range"), list)
            and len(body["time_range"]) == 2
            and body["time_range"][0] <= body["time_range"][1],
            "search 解析时间窗为 epoch 闭区间",
        )

        # ---------- DELETE 手动软删除 + stale 传播 ----------
        print("\n=== DELETE 手动软删除 ===")
        code, body = http("DELETE", f"/api/memory/profile/{delete_fact_id}")
        check(
            code == 200
            and body["status"] == "retracted"
            and body["retracted_at"] is not None,
            "DELETE 返回 retracted 事实行",
        )
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT version, stale, stale_reason FROM summaries "
                "WHERE session_id = %s ORDER BY version",
                (sid,),
            )
            summary_state = list(await cur.fetchall())
            await cur.execute(
                "SELECT version, stale, stale_reason FROM reflections "
                "WHERE session_id = %s ORDER BY version",
                (sid,),
            )
            reflection_state = list(await cur.fetchall())
        check(
            summary_state[0][1] is False
            and summary_state[1][1] is True
            and summary_state[1][2] == delete_fact_id,
            "覆盖 turn5 的最新 summary 被标 stale 且指向 fact",
        )
        check(
            reflection_state[0][1] is True
            and reflection_state[1][1] is True
            and reflection_state[1][2] == delete_fact_id,
            "覆盖 turn5 的 reflections 被标 stale 且指向 fact",
        )
        deadline = time_module.time() + 15.0
        jobs_settled = False
        while time_module.time() < deadline:
            async with connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT task_type, status, range_start, range_end "
                    "FROM memory_jobs WHERE session_id = %s "
                    "AND task_type IN ('summarize', 'reflect') ORDER BY task_type",
                    (sid,),
                )
                cross_rows = list(await cur.fetchall())
                await cur.execute(
                    "SELECT count(*) FROM memory_jobs WHERE session_id = %s "
                    "AND status IN ('pending', 'running')",
                    (sid,),
                )
                busy = int((await cur.fetchone())[0])
            if cross_rows and busy == 0:
                jobs_settled = True
                break
            await asyncio.sleep(0.3)
        check(
            jobs_settled
            and len(cross_rows) == 2
            and {(row[0], row[2], row[3]) for row in cross_rows}
            == {("summarize", 1, 5), ("reflect", 1, 9)},
            "重算 job 按最新版 range 入队（summarize 1-5 / reflect 1-9）",
        )
        milvus_rows = milvus.query(
            collection_name=cfg.milvus_collection,
            filter=f"pk in [{delete_fact_id}]",
            output_fields=["pk"],
            consistency_level="Strong",
        )
        check(milvus_rows == [], "DELETE 后 Milvus 对应 pk 已清理")
        check(
            http("DELETE", f"/api/memory/profile/{delete_fact_id}")[0] == 409,
            "二次 DELETE 409",
        )
        check(
            http("DELETE", "/api/memory/profile/999999999")[0] == 404,
            "未知 fact DELETE 404",
        )
        code, body = http("GET", "/api/memory/reflection", params={"session_id": sid})
        check(
            code == 200 and body["latest"]["stale"] is True,
            "reflection 接口即时反映 stale=true",
        )

        # ---------- V51 竞态：prepare 后 persist 前出现 stale ----------
        print("\n=== V51 竞态加固 ===")
        race_draft = short_term.SummaryDraft(
            session_id=sid_v,
            version=2,
            range_start=1,
            range_end=5,
            topic="竞态新摘要",
            open_items="无",
            tone="平静",
            full_refresh=False,
            observed_latest_stale=False,
            observed_stale_reason=None,
        )

        async def fake_prepare_summary(
            session_id_arg: int,
            *,
            force: bool = False,
            range_end: int | None = None,
            client: Any = None,
        ) -> short_term.SummaryDraft:
            return race_draft

        original_prepare = short_term.prepare_summary
        short_term.prepare_summary = fake_prepare_summary
        try:
            race_job = await jobs.get_job(race_job_id)
            assert race_job is not None
            async with connection() as conn:
                await pipeline._run_summarize_job(race_job, conn)
        finally:
            short_term.prepare_summary = original_prepare
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT version, stale, stale_reason FROM summaries "
                "WHERE session_id = %s ORDER BY version",
                (sid_v,),
            )
            race_versions = list(await cur.fetchall())
            await cur.execute(
                "SELECT status FROM memory_jobs WHERE id = %s", (race_job_id,)
            )
            race_job_status = (await cur.fetchone())[0]
        check(
            len(race_versions) == 2
            and bool(race_versions[1][1]) is True
            and race_versions[1][2] == race_fact_id
            and bool(race_versions[0][1]) is True,
            "竞态：新版本保持 stale 继承 reason 且不清旧 stale",
        )
        check(
            race_job_status == "pending",
            f"竞态：已 done 的同键 job 被复位 pending（实际 {race_job_status}）",
        )
        recovery_draft = short_term.SummaryDraft(
            session_id=sid_v,
            version=3,
            range_start=1,
            range_end=5,
            topic="恢复摘要",
            open_items="无",
            tone="平静",
            full_refresh=True,
            observed_latest_stale=True,
            observed_stale_reason=race_fact_id,
        )
        async with connection() as conn:
            saved = await short_term.persist_summary(conn, recovery_draft)
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT version, stale FROM summaries WHERE session_id = %s "
                "ORDER BY version",
                (sid_v,),
            )
            recovered = list(await cur.fetchall())
        check(
            saved.stale is False
            and len(recovered) == 3
            and all(row[1] is False for row in recovered),
            "针对已观测 stale 的全量重算写 fresh 版本并清旧 stale",
        )
        deadline = time_module.time() + 20.0
        settled = False
        while time_module.time() < deadline:
            async with connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT count(*) FROM memory_jobs WHERE session_id = ANY(%s) "
                    "AND status IN ('pending', 'running')",
                    (session_ids,),
                )
                busy = int((await cur.fetchone())[0])
            if busy == 0:
                settled = True
                break
            await asyncio.sleep(0.3)
        check(settled, "探针结束前流水线 job 已收敛（无 pending/running）")
    finally:
        stop_tail = ""
        try:
            residue = await _chat_probe_cleanup(cfg, session_ids)
            print(f"\n  cleanup：{residue}")
            if any(residue.values()):
                failures.append(f"api_read 探针清理不完整: {residue}")
        finally:
            if proc is not None:
                if proc.poll() is not None:
                    log_file.flush()
                    stop_tail = (
                        "\n  server log tail:\n"
                        + log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                    )
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
            close_milvus = getattr(milvus, "close", None)
            if callable(close_milvus):
                close_milvus()
            log_file.close()
            try:
                log_path.unlink(missing_ok=True)
            except OSError:
                pass
            if stop_tail:
                print(stop_tail)

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_health() -> int:
    """T4.5：/api/health 四探针 + /api/debug/last-turn 快照（真 PG/Milvus/真模型）。"""
    cfg = get_settings()
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if condition:
            print(f"  OK   {message}")
        else:
            failures.append(message)
            print(f"  FAIL {message}")

    async def find_probe_sessions() -> list[int]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM sessions WHERE title LIKE 'health probe%'"
            )
            return [int(row[0]) for row in await cur.fetchall()]

    old_ids = await find_probe_sessions()
    old_residue = await _chat_probe_cleanup(cfg, old_ids)
    print(f"=== 清理上次残留的 health 探针数据 ===\n  残留：{old_residue}")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    backend_dir = Path(__file__).resolve().parents[1]
    log_path = Path(tempfile.gettempdir()) / f"mb_health_probe_{os.getpid()}.log"
    env = os.environ.copy()
    env["APP_HOST"] = "127.0.0.1"
    env["APP_PORT"] = str(port)
    log_file = log_path.open("w", encoding="utf-8")
    proc: subprocess.Popen | None = None
    session_id = 0
    milvus = make_milvus_client(cfg)
    base_url = f"http://127.0.0.1:{port}"

    def http_get(path: str) -> tuple[int, Any]:
        with httpx2.Client(timeout=60.0) as client:
            response = client.get(f"{base_url}{path}")
            try:
                return response.status_code, response.json()
            except ValueError:
                return response.status_code, response.text

    try:
        proc = subprocess.Popen(  # noqa: ASYNC220 - Windows Selector 循环不支持 asyncio 子进程
            [sys.executable, "-m", "app.main"],
            cwd=str(backend_dir),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        ready = False
        deadline = time_module.time() + 30.0
        while time_module.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                code, _ = http_get("/openapi.json")
            except (httpx2.HTTPError, OSError):
                await asyncio.sleep(0.3)
                continue
            if code == 200:
                ready = True
                break
            await asyncio.sleep(0.3)
        check(ready, "服务启动并在 30s 内就绪")
        if not ready:
            log_file.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            print("  server log tail:\n" + tail)
            return 1

        print("\n=== /api/debug/last-turn 空快照 ===")
        code, body = http_get("/api/debug/last-turn")
        check(
            code == 404 and body.get("detail") == "no turn yet",
            "新进程无快照时 404 no turn yet",
        )

        print("\n=== /api/health ===")
        code, body = http_get("/api/health")
        print(f"  health: {body}")
        checks = body.get("checks", {}) if isinstance(body, dict) else {}
        check(code == 200 and body.get("status") == "ok", "health 200 且 status=ok")
        check(
            set(checks) == {"postgres", "milvus", "deepseek", "dashscope"}
            and all(item.get("ok") is True for item in checks.values())
            and all(
                isinstance(item.get("latency_ms"), int) for item in checks.values()
            ),
            "四项检查全部 ok 且含 latency_ms",
        )

        # ---------- 造数：8 轮会话 + pinned 档案 + 窗外带标注 chunk ----------
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sessions (title) VALUES ('health probe A') RETURNING id"
            )
            session_id = int((await cur.fetchone())[0])
            turns: dict[int, int] = {}
            for index in range(1, 9):
                await cur.execute(
                    "INSERT INTO turns (session_id, turn_index) VALUES (%s, %s) "
                    "RETURNING id",
                    (session_id, index),
                )
                tid = int((await cur.fetchone())[0])
                turns[index] = tid
                if index == 1:
                    await cur.execute(
                        "INSERT INTO messages (turn_id, role, content) "
                        "VALUES (%s, 'user', %s), (%s, 'assistant', %s)",
                        (
                            tid,
                            "我很喜欢看 探针hq-龙猫电影",
                            tid,
                            "那部 探针hq-龙猫电影 确实很好看",
                        ),
                    )
                else:
                    await cur.execute(
                        "INSERT INTO messages (turn_id, role, content) "
                        "VALUES (%s, 'user', %s), (%s, 'assistant', %s)",
                        (
                            tid,
                            f"H_第{index}轮用户",
                            tid,
                            f"H_第{index}轮助手",
                        ),
                    )
            await cur.execute(
                "INSERT INTO facts (subject, predicate, object, status, "
                "evidence_turn_id, evidence_quote) VALUES "
                "('user', 'name', '小明', 'active', %s, '我叫小明'), "
                "('user', 'allergy', '猫毛', 'active', %s, '我对猫毛过敏'), "
                "('user', 'likes', '探针hq-旧电影', 'retracted', %s, '我不喜欢了')",
                (turns[2], turns[2], turns[1]),
            )
            await cur.execute(
                "UPDATE facts SET retracted_at = now() WHERE object = '探针hq-旧电影'"
            )
            chunk_text = "用户说 探针hq-龙猫电影 非常好看，是他的最爱"
            await cur.execute(
                "INSERT INTO chunks (turn_id, session_id, seq, text) "
                "VALUES (%s, %s, 0, %s) RETURNING id",
                (turns[1], session_id, chunk_text),
            )
            chunk_id = int((await cur.fetchone())[0])
            await cur.execute(
                "SELECT FLOOR(EXTRACT(EPOCH FROM created_at))::BIGINT "
                "FROM turns WHERE id = %s",
                (turns[1],),
            )
            turn1_epoch = int((await cur.fetchone())[0])
        vector = (await embed_texts([chunk_text]))[0]
        milvus.upsert(
            cfg.milvus_collection,
            [
                {
                    "pk": chunk_id,
                    "kind": "chunk",
                    "text": chunk_text,
                    "text_raw": build_text_raw(chunk_text),
                    "dense": vector,
                    "session_id": session_id,
                    "turn_id": turns[1],
                    "created_at": turn1_epoch,
                }
            ],
        )

        print("\n=== /api/chat + /api/debug/last-turn ===")
        chat_message = "我叫什么？我对什么过敏？探针hq-龙猫电影 好看吗？"
        status, _, events = await asyncio.to_thread(
            _post_chat_sse,
            base_url,
            {
                "session_id": session_id,
                "message": chat_message,
                "deep_thinking": False,
            },
        )
        content = "".join(
            payload["delta"] for name, payload in events if name == "content"
        )
        done = next((payload for name, payload in events if name == "done"), {})
        print(
            f"  events: {[name for name, _ in events][:6]} ... done={done.get('finish_reason')}"
        )
        check(
            status == 200 and done.get("finish_reason") == "stop", "chat SSE 正常完成"
        )
        check("小明" in content and "猫" in content, "回答含档案事实（小明 / 猫）")

        deadline = time_module.time() + 60.0
        jobs_settled = False
        while time_module.time() < deadline:
            async with connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT count(*) FROM memory_jobs WHERE session_id = %s "
                    "AND status IN ('pending', 'running')",
                    (session_id,),
                )
                busy = int((await cur.fetchone())[0])
            if busy == 0:
                jobs_settled = True
                break
            await asyncio.sleep(0.5)
        check(jobs_settled, "本轮记忆流水线 job 已收敛")

        code, snapshot = http_get("/api/debug/last-turn")
        required_keys = {
            "session_id",
            "turn_id",
            "turn_index",
            "created_at",
            "model",
            "deep_thinking",
            "queries",
            "time_range",
            "messages",
            "sections",
            "date_reminder",
            "recalls",
            "dropped_recall_pks",
            "reasoning_ms",
            "elapsed_ms",
            "finish_reason",
            "usage",
        }
        check(
            code == 200
            and required_keys.issubset(snapshot)
            and snapshot["session_id"] == session_id,
            "debug/last-turn 返回完整快照",
        )
        messages = snapshot.get("messages", [])
        system = messages[0]["content"] if messages else ""
        check(
            "用户 姓名 小明" in system
            and "用户 过敏 猫毛" in system
            and prompt.CONFLICT_PRIORITY_TEXT in system,
            "快照 system 可见档案注入与冲突优先级",
        )
        expected_reminder = prompt.build_date_reminder(datetime.now().astimezone())
        check(
            len(messages) >= 3
            and messages[-2]
            == {"role": "latest_reminder", "content": expected_reminder}
            and messages[-1] == {"role": "user", "content": chat_message},
            "latest_reminder 紧挨本轮 user 且格式正确",
        )
        recalls = snapshot.get("recalls", [])
        check(
            bool(recalls)
            and any(
                item.get("annotation") == episodic.CHUNK_ANNOTATION for item in recalls
            ),
            "快照 recalls 非空且带否认标注",
        )
        recall_section = snapshot.get("sections", {}).get("recalls", "")
        check(
            "探针hq-龙猫电影" in recall_section
            and episodic.CHUNK_ANNOTATION in recall_section,
            "prompt 召回段含窗外片段与标注（V35 未去重掉）",
        )
        check(
            snapshot.get("model") == cfg.deepseek_chat_model
            and snapshot.get("deep_thinking") is False
            and snapshot.get("finish_reason") == "stop"
            and isinstance(snapshot.get("elapsed_ms"), int)
            and snapshot["elapsed_ms"] > 0,
            "快照含 model / deep_thinking / 耗时元信息",
        )
    finally:
        residue = await _chat_probe_cleanup(cfg, [session_id] if session_id else [])
        print(f"\n  cleanup：{residue}")
        if any(residue.values()):
            failures.append(f"health 探针清理不完整: {residue}")
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        close_milvus = getattr(milvus, "close", None)
        if callable(close_milvus):
            close_milvus()
        log_file.close()
        try:
            log_path.unlink(missing_ok=True)
        except OSError:
            pass

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


async def probe_persona() -> int:
    """T4.6：/api/persona 读写校验 + 人设生效 + 深度思考开关默认/覆盖。"""
    cfg = get_settings()
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if condition:
            print(f"  OK   {message}")
        else:
            failures.append(message)
            print(f"  FAIL {message}")

    async def find_probe_sessions() -> list[int]:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM sessions WHERE title LIKE 'persona probe%'"
            )
            return [int(row[0]) for row in await cur.fetchall()]

    old_ids = await find_probe_sessions()
    old_residue = await _chat_probe_cleanup(cfg, old_ids)
    print(f"=== 清理上次残留的 persona 探针数据 ===\n  残留：{old_residue}")

    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT name, personality, style, relationship, deep_thinking "
            "FROM persona WHERE id = 1"
        )
        original_row = await cur.fetchone()
    original_persona = tuple(original_row) if original_row is not None else None

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    backend_dir = Path(__file__).resolve().parents[1]
    log_path = Path(tempfile.gettempdir()) / f"mb_persona_probe_{os.getpid()}.log"
    env = os.environ.copy()
    env["APP_HOST"] = "127.0.0.1"
    env["APP_PORT"] = str(port)
    log_file = log_path.open("w", encoding="utf-8")
    proc: subprocess.Popen | None = None
    session_ids: list[int] = []
    base_url = f"http://127.0.0.1:{port}"

    def http_json(
        method: str, path: str, json_body: dict[str, Any] | None = None
    ) -> tuple[int, Any]:
        with httpx2.Client(timeout=60.0) as client:
            response = client.request(method, f"{base_url}{path}", json=json_body)
            try:
                return response.status_code, response.json()
            except ValueError:
                return response.status_code, response.text

    try:
        proc = subprocess.Popen(  # noqa: ASYNC220 - Windows Selector 循环不支持 asyncio 子进程
            [sys.executable, "-m", "app.main"],
            cwd=str(backend_dir),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        ready = False
        deadline = time_module.time() + 30.0
        while time_module.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                code, _ = http_json("GET", "/openapi.json")
            except (httpx2.HTTPError, OSError):
                await asyncio.sleep(0.3)
                continue
            if code == 200:
                ready = True
                break
            await asyncio.sleep(0.3)
        check(ready, "服务启动并在 30s 内就绪")
        if not ready:
            log_file.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            print("  server log tail:\n" + tail)
            return 1

        print("\n=== /api/persona 读取与校验 ===")
        code, body = http_json("GET", "/api/persona")
        check(
            code == 200
            and body
            == {
                "name": "小忆",
                "personality": "温和、耐心、记性好",
                "style": "口语化、简洁",
                "relationship": "长期陪伴的朋友",
                "deep_thinking": True,
            },
            "GET /api/persona 返回种子默认值且 deep_thinking=true",
        )
        new_persona = {
            "name": "小忆测试",
            "personality": "活泼、直接",
            "style": "简洁、幽默",
            "relationship": "测试伙伴",
            "deep_thinking": False,
        }
        code, body = http_json("PUT", "/api/persona", new_persona)
        check(code == 200 and body == new_persona, "PUT /api/persona 保存成功")
        code, body = http_json("GET", "/api/persona")
        check(code == 200 and body == new_persona, "保存后 GET 一致")
        bad_payloads = [
            {**new_persona, "name": "   "},
            {**new_persona, "style": "x" * 2001},
            {**new_persona, "deep_thinking": "yes"},
            {k: v for k, v in new_persona.items() if k != "relationship"},
        ]
        invalid_codes = [
            http_json("PUT", "/api/persona", payload)[0] for payload in bad_payloads
        ]
        check(all(code == 422 for code in invalid_codes), "非法 PUT 均返回 422")

        print("\n=== 人设生效 + 思考开关默认关 ===")
        status, _, events = await asyncio.to_thread(
            _post_chat_sse,
            base_url,
            {"message": "你好呀，简单介绍一下你自己。"},
        )
        names = [name for name, _ in events]
        session_event = next(
            (payload for name, payload in events if name == "session"), {}
        )
        if session_event:
            session_ids.append(int(session_event["session_id"]))
        content = "".join(
            payload["delta"] for name, payload in events if name == "content"
        )
        done = next((payload for name, payload in events if name == "done"), {})
        check(status == 200 and done.get("finish_reason") == "stop", "chat SSE 完成")
        check(
            bool(content.strip()) and "reasoning" not in names,
            "人设默认关思考：无 reasoning 事件",
        )
        code, snapshot = http_json("GET", "/api/debug/last-turn")
        system = snapshot["messages"][0]["content"] if code == 200 else ""
        check(
            code == 200
            and "姓名：小忆测试" in system
            and "性格：活泼、直接" in system
            and "风格：简洁、幽默" in system
            and "关系：测试伙伴" in system
            and snapshot.get("deep_thinking") is False,
            "下一次 chat 的 system 与 debug 快照立即体现新人设且 deep_thinking=false",
        )

        print("\n=== 请求级 deep_thinking 覆盖 ===")
        status, _, events = await asyncio.to_thread(
            _post_chat_sse,
            base_url,
            {
                "session_id": session_event.get("session_id"),
                "message": "用一句话回答：1+1 等于几？",
                "deep_thinking": True,
            },
        )
        names = [name for name, _ in events]
        content = "".join(
            payload["delta"] for name, payload in events if name == "content"
        )
        done = next((payload for name, payload in events if name == "done"), {})
        check(
            status == 200
            and "reasoning" in names
            and bool(content.strip())
            and done.get("finish_reason") == "stop",
            "请求级 deep_thinking=true 出现 reasoning 事件",
        )
        code, snapshot = http_json("GET", "/api/debug/last-turn")
        check(
            code == 200
            and snapshot.get("deep_thinking") is True
            and "姓名：小忆测试" in snapshot["messages"][0]["content"],
            "覆盖后 debug 快照 deep_thinking=true 且人设仍生效",
        )

        if session_ids:
            deadline = time_module.time() + 60.0
            while time_module.time() < deadline:
                async with connection() as conn, conn.cursor() as cur:
                    await cur.execute(
                        "SELECT count(*) FROM memory_jobs WHERE session_id = ANY(%s) "
                        "AND status IN ('pending', 'running')",
                        (session_ids,),
                    )
                    busy = int((await cur.fetchone())[0])
                if busy == 0:
                    break
                await asyncio.sleep(0.5)
    finally:
        if original_persona is not None:
            async with connection() as conn, transaction(conn), conn.cursor() as cur:
                await cur.execute(
                    "UPDATE persona SET name = %s, personality = %s, style = %s, "
                    "relationship = %s, deep_thinking = %s, updated_at = now() "
                    "WHERE id = 1",
                    original_persona,
                )
        residue = await _chat_probe_cleanup(cfg, session_ids)
        print(f"\n  cleanup：{residue}（persona 已恢复）")
        if any(residue.values()):
            failures.append(f"persona 探针清理不完整: {residue}")
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        log_file.close()
        try:
            log_path.unlink(missing_ok=True)
        except OSError:
            pass

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


PROBES = {
    "deepseek": probe_deepseek,
    "embedding": probe_embedding,
    "pg": probe_pg,
    "schema": probe_schema,
    "facts": probe_facts,
    "predicates": probe_predicates,
    "episodic": probe_episodic,
    "time_expr": probe_time_expr,
    "rewrite": probe_rewrite,
    "extract": probe_extract,
    "resolve": probe_resolve,
    "fact_index": probe_fact_index,
    "short_term": probe_short_term,
    "reflection": probe_reflection,
    "pipeline": probe_pipeline,
    "stale": probe_stale,
    "chat": probe_chat,
    "prompt": probe_prompt,
    "events": probe_events,
    "api_read": probe_api_read,
    "health": probe_health,
    "persona": probe_persona,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="外部依赖探针")
    parser.add_argument("--probe", required=True, choices=sorted(PROBES))
    args = parser.parse_args()
    use_selector_event_loop()
    return asyncio.run(PROBES[args.probe]())


if __name__ == "__main__":
    sys.exit(main())
