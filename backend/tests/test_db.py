"""db.py 单测：全 mock，不起真实 PostgreSQL（§13.2）。

异步用例用 `asyncio.run` 包同步壳（不引入 pytest-asyncio）。
"""

from __future__ import annotations

import asyncio
from typing import Any, Self

import pytest

from app import db


class FakeCursor:
    def __init__(self, conn: FakeConnection) -> None:
        self.conn = conn

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def execute(self, sql: str, params: Any = None) -> None:
        self.conn.executed.append((sql, params))

    async def fetchone(self) -> tuple | None:
        return self.conn.results.pop(0) if self.conn.results else None


class FakeTransaction:
    def __init__(self, conn: FakeConnection) -> None:
        self.conn = conn

    async def __aenter__(self) -> FakeConnection:
        self.conn.events.append("BEGIN")
        return self.conn

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self.conn.events.append("ROLLBACK" if exc_type else "COMMIT")
        return False


class FakeConnection:
    def __init__(self, results: tuple = ()) -> None:
        self.results = list(results)
        self.executed: list[tuple[str, Any]] = []
        self.events: list[str] = []
        self.closed = False

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def transaction(self) -> FakeTransaction:
        return FakeTransaction(self)

    async def close(self) -> None:
        self.closed = True


class FakePool:
    def __init__(self, results: tuple = ()) -> None:
        self.conn = FakeConnection(results)
        self.getconn_calls = 0
        self.putconn_calls: list[FakeConnection] = []
        self.closed = False

    async def getconn(self) -> FakeConnection:
        self.getconn_calls += 1
        return self.conn

    async def putconn(self, conn: FakeConnection) -> None:
        self.putconn_calls.append(conn)

    async def close(self) -> None:
        self.closed = True


def _patch_pool(monkeypatch: pytest.MonkeyPatch, pool: FakePool) -> None:
    async def fake_get_pool() -> FakePool:
        return pool

    monkeypatch.setattr(db, "get_pool", fake_get_pool)


def test_libpq_conninfo_strips_sqlalchemy_scheme():
    assert (
        db._libpq_conninfo("postgresql+psycopg://u:p@h:5432/db")
        == "postgresql://u:p@h:5432/db"
    )


def test_transaction_commits_on_success():
    conn = FakeConnection()

    async def scenario() -> None:
        async with db.transaction(conn) as scoped:
            assert scoped is conn

    asyncio.run(scenario())
    assert conn.events == ["BEGIN", "COMMIT"]


def test_transaction_rolls_back_on_error():
    conn = FakeConnection()

    async def scenario() -> None:
        with pytest.raises(RuntimeError):
            async with db.transaction(conn):
                raise RuntimeError("boom")

    asyncio.run(scenario())
    assert conn.events == ["BEGIN", "ROLLBACK"]


def test_worker_lock_uses_dedicated_connection(monkeypatch):
    pool = FakePool(results=((True,),))
    _patch_pool(monkeypatch, pool)

    async def scenario() -> None:
        conn = await db.acquire_worker_lock(20261211)
        assert conn is pool.conn
        assert pool.putconn_calls == []
        assert pool.conn.executed[0][0].startswith("SELECT pg_try_advisory_lock")
        await db.release_worker_lock(conn)

    asyncio.run(scenario())
    assert pool.conn.closed is True
    assert pool.putconn_calls == [pool.conn]
    assert "pg_advisory_unlock_all" in pool.conn.executed[1][0]


def test_acquire_worker_lock_returns_connection_when_locked(monkeypatch):
    pool = FakePool(results=((False,),))
    _patch_pool(monkeypatch, pool)

    with pytest.raises(RuntimeError):
        asyncio.run(db.acquire_worker_lock(20261211))
    assert pool.putconn_calls == [pool.conn]
    assert pool.conn.closed is False


def test_connection_returns_to_pool(monkeypatch):
    pool = FakePool()
    _patch_pool(monkeypatch, pool)

    async def scenario() -> None:
        async with db.connection() as conn:
            assert conn is pool.conn
        assert pool.putconn_calls == [pool.conn]

        pool.putconn_calls.clear()
        with pytest.raises(RuntimeError):
            async with db.connection():
                raise RuntimeError("boom")
        assert pool.putconn_calls == [pool.conn]

    asyncio.run(scenario())


def test_close_pool_rejects_reopen(monkeypatch):
    pool = FakePool()
    monkeypatch.setattr(db, "_pool", pool)
    monkeypatch.setattr(db, "_pool_closed", False)

    async def scenario() -> None:
        await db.close_pool()
        assert pool.closed is True
        with pytest.raises(RuntimeError):
            await db.get_pool()

    asyncio.run(scenario())
