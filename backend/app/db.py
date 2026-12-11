"""PostgreSQL 异步池、事务助手与 worker 独占锁（方案 §5.6、§8 db.py）。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings

#模块级变量，进程内单例连接池
_pool: AsyncConnectionPool | None = None


def _libpq_conninfo(url: str) -> str:
    """`.env` 存的是 SQLAlchemy 风格 `postgresql+psycopg://`，libpq 只认 `postgresql://`。"""
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


async def get_pool() -> AsyncConnectionPool:
    """返回进程内单例池，首次调用时打开（min/max 取 `.env`）。"""
    global _pool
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
    async with conn.cursor() as cur:
        await cur.execute("SELECT pg_try_advisory_lock(%s)", (key,))
        row = await cur.fetchone()
    if row is None or not row[0]:
        await pool.putconn(conn)
        raise RuntimeError(f"advisory lock {key} 已被占用：已有 worker 在跑")
    return conn


async def release_worker_lock(conn: AsyncConnection) -> None:
    """worker 退出时解锁并关闭连接（§5.6：锁必须随专属连接一起结束）。"""
    pool = await get_pool()
    async with conn.cursor() as cur:
        await cur.execute("SELECT pg_advisory_unlock_all()")
    await conn.close()
    await pool.putconn(conn)
