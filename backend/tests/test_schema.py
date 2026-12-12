"""真 PostgreSQL 语义用例（部分唯一索引 / `ON CONFLICT` 推断 / advisory lock）。

默认 deselect（`pyproject.toml` 的 `addopts = "-m 'not pg'"`），本机用
`uv run pytest -q -m pg` 跑；CI 不起 Postgres（§13.2）。

每个用例在同一事件循环里跑完并 `close_pool()`；`close_pool()` 之后不再重开（T2.6），
所以跑完显式复位模块单例标记，否则同一进程里的下一个 pg 用例拿不到池。
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from psycopg.errors import UniqueViolation

from app import db
from app.config import get_settings
from app.db import close_pool, get_pool
from app.event_loop import use_selector_event_loop

pytestmark = pytest.mark.pg

PROBE_OBJECT = "pg-test-object"
LOCK_KEY = 20261212


def run_pg(scenario: Callable[[], Awaitable[Any]]) -> Any:
    use_selector_event_loop()

    async def wrapped() -> Any:
        try:
            return await scenario()
        finally:
            await close_pool()

    try:
        return asyncio.run(wrapped())
    finally:
        db._pool = None
        db._pool_closed = False


async def _setup(cur: Any) -> tuple[int, int]:
    await cur.execute(
        "INSERT INTO sessions (title) VALUES (%s) RETURNING id", ("pg test",)
    )
    session_id = (await cur.fetchone())[0]
    await cur.execute(
        "INSERT INTO turns (session_id, turn_index) VALUES (%s, 1) RETURNING id",
        (session_id,),
    )
    turn_id = (await cur.fetchone())[0]
    return session_id, turn_id


async def _cleanup(cur: Any, session_id: int | None) -> None:
    await cur.execute("DELETE FROM facts WHERE object = %s", (PROBE_OBJECT,))
    if session_id is not None:
        await cur.execute("DELETE FROM sessions WHERE id = %s", (session_id,))


def test_active_partial_unique_index_rejects_duplicate():
    async def scenario() -> None:
        pool = await get_pool()
        conn = await pool.getconn()
        session_id: int | None = None
        try:
            async with conn.cursor() as cur:
                session_id, turn_id = await _setup(cur)
                await cur.execute(
                    "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
                    "evidence_quote) VALUES ('user', 'likes', %s, 'active', %s, 'q')",
                    (PROBE_OBJECT, turn_id),
                )
                with pytest.raises(UniqueViolation):
                    await cur.execute(
                        "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
                        "evidence_quote) VALUES ('user', 'likes', %s, 'active', %s, 'q')",
                        (PROBE_OBJECT, turn_id),
                    )
                # 非 active 行不占用唯一槽位
                await cur.execute(
                    "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
                    "evidence_quote, retracted_at) "
                    "VALUES ('user', 'likes', %s, 'retracted', %s, 'q', now())",
                    (PROBE_OBJECT, turn_id),
                )
        finally:
            async with conn.cursor() as cur:
                await _cleanup(cur, session_id)
            await pool.putconn(conn)

    run_pg(scenario)


def test_on_conflict_requires_partial_where():
    async def scenario() -> None:
        pool = await get_pool()
        conn = await pool.getconn()
        session_id: int | None = None
        try:
            async with conn.cursor() as cur:
                session_id, turn_id = await _setup(cur)
                await cur.execute(
                    "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
                    "evidence_quote) VALUES ('user', 'likes', %s, 'active', %s, 'q')",
                    (PROBE_OBJECT, turn_id),
                )
                await cur.execute(
                    "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
                    "evidence_quote) VALUES ('user', 'likes', %s, 'active', %s, 'again') "
                    "ON CONFLICT (subject, predicate, object) WHERE status = 'active' "
                    "DO UPDATE SET confirm_count = facts.confirm_count + 1 RETURNING confirm_count",
                    (PROBE_OBJECT, turn_id),
                )
                assert (await cur.fetchone())[0] == 1

                with pytest.raises(Exception) as excinfo:
                    await cur.execute(
                        "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
                        "evidence_quote) VALUES ('user', 'likes', %s, 'active', %s, 's6') "
                        "ON CONFLICT (subject, predicate, object) DO UPDATE SET updated_at = now()",
                        (PROBE_OBJECT, turn_id),
                    )
                assert "no unique or exclusion constraint matching" in str(
                    excinfo.value
                )
        finally:
            async with conn.cursor() as cur:
                await _cleanup(cur, session_id)
            await pool.putconn(conn)

    run_pg(scenario)


def test_advisory_lock_leaks_when_connection_returns_to_pool():
    async def scenario() -> None:
        pool = await get_pool()
        holder = await pool.getconn()
        observer = await pool.getconn()
        try:
            async with holder.cursor() as cur:
                await cur.execute("SELECT pg_try_advisory_lock(%s)", (LOCK_KEY,))
                assert (await cur.fetchone())[0] is True
            await pool.putconn(holder)  # 反模式：不 unlock 就还池

            async with observer.cursor() as cur:
                await cur.execute("SELECT pg_try_advisory_lock(%s)", (LOCK_KEY,))
                again = (await cur.fetchone())[0]
            assert again is False
        finally:
            async with observer.cursor() as cur:
                await cur.execute("SELECT pg_advisory_unlock_all()")
            await pool.putconn(observer)
            drained = [await pool.getconn() for _ in range(get_settings().pg_pool_max)]
            for conn in drained:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT pg_advisory_unlock_all()")
            for conn in drained:
                await pool.putconn(conn)

    run_pg(scenario)
