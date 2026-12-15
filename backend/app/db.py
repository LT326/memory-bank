"""PostgreSQL 异步池、事务助手与 worker 独占锁（方案 §5.6、§8 db.py）。

入口（脚本 / uvicorn 启动前）必须先调 `app.event_loop.use_selector_event_loop()`：
Windows 默认的 ProactorEventLoop 不被 psycopg3 异步支持（§C V21）。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings

# 模块级变量，进程内单例连接池
_pool: AsyncConnectionPool | None = None
_pool_closed = False


def _libpq_conninfo(url: str) -> str:
    """`.env` 存的是 SQLAlchemy 风格 `postgresql+psycopg://`，libpq 只认 `postgresql://`。"""
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


async def get_pool() -> AsyncConnectionPool:
    """返回进程内单例池，首次调用时打开（min/max 取 `.env`）。"""
    global _pool
    if _pool_closed:
        raise RuntimeError("连接池已关闭：close_pool() 之后不再重开")
    if _pool is None:
        cfg = get_settings()
        pool = AsyncConnectionPool(
            conninfo=_libpq_conninfo(cfg.database_url),
            min_size=cfg.pg_pool_min,
            max_size=cfg.pg_pool_max,
            # 事务边界全部由 transaction() 显式给出；autocommit 下裸语句各自成事务，
            # 不会出现"外层事务残留、后续 transaction() 退化成 savepoint"。
            kwargs={"autocommit": True},
            open=False,
        )
        await pool.open()
        _pool = pool
    return _pool


@asynccontextmanager
async def connection() -> AsyncIterator[AsyncConnection]:
    """HTTP 路由用的短连接：借出即用、退出即还。

    与 worker 独占连接各用各的（§5.6）；长事务不要跨 `await` 持有（风险 11）。
    """
    pool = await get_pool()
    conn = await pool.getconn()
    try:
        yield conn
    finally:
        await pool.putconn(conn)


async def close_pool() -> None:
    """应用关停时关闭池；关闭后不再重开。"""
    global _pool, _pool_closed
    if _pool is not None:
        await _pool.close()
        _pool = None
    _pool_closed = True


@asynccontextmanager
async def transaction(conn: AsyncConnection) -> AsyncIterator[AsyncConnection]:
    """§5.6：数据写入与 `stage=done` 必须在同一个事务里提交。"""
    async with conn.transaction():
        yield conn


async def acquire_worker_lock(key: int) -> AsyncConnection:
    """worker 启动时从池里取出一条连接并独占，用它取 session 级 advisory lock。

    拿不到锁说明已有 worker 在跑，调用方直接退出（§5.6）。连接**不放回池**，
    流水线的写事务都走这条连接。
    """
    pool = await get_pool()
    conn = await pool.getconn()
    try:
        async with conn.cursor() as cur:
            await cur.execute("SELECT pg_try_advisory_lock(%s)", (key,))
            row = await cur.fetchone()
    except Exception:
        await pool.putconn(conn)
        raise
    if row is None or not row[0]:
        await pool.putconn(conn)
        raise RuntimeError(f"advisory lock {key} 已被占用：已有 worker 在跑")
    return conn


async def release_worker_lock(conn: AsyncConnection) -> None:
    """worker 退出时解锁并关闭连接（§5.6：锁必须随专属连接一起结束）。

    解锁失败也保证关闭连接并归还池（避免泄漏）；池已关闭时仅关闭连接。
    """
    try:
        try:
            async with conn.cursor() as cur:
                await cur.execute("SELECT pg_advisory_unlock_all()")
        finally:
            await conn.close()
    finally:
        try:
            pool = await get_pool()
        except RuntimeError:
            pool = None
        if pool is not None:
            await pool.putconn(conn)
