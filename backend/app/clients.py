"""外部客户端构造（方案 §8 clients.py）与进程内共享实例（§C V41）。

DeepSeek 与阿里云百炼都是 OpenAI 兼容接口，统一走 `AsyncOpenAI`；
Milvus 走 pymilvus 的 `MilvusClient`。

- `make_*_client`：供脚本 / 探针 / 单测构造临时客户端；
- `AppClients`：应用 lifespan 持有的共享客户端集合，由 `set_shared_clients()` 注册，
  业务模块在未显式注入时优先复用，避免每轮新建连接池且从不关闭；
- `async_client_ctx` / `milvus_client_ctx`：显式注入 > 共享实例 > 临时新建（用完关闭）。
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import Any, Literal

from openai import AsyncOpenAI
from pymilvus import MilvusClient

from app.config import Settings

logger = logging.getLogger(__name__)


def make_deepseek_client(cfg: Settings) -> AsyncOpenAI:
    """DeepSeek 客户端（主聊天 + 辅助调用共用，思考开关在调用处控制）。"""
    return AsyncOpenAI(
        api_key=cfg.deepseek_api_key,
        base_url=cfg.deepseek_base_url,
        timeout=cfg.deepseek_timeout_sec,
        max_retries=cfg.deepseek_max_retries,
    )


def make_milvus_client(cfg: Settings) -> MilvusClient:
    """Milvus 客户端。"""
    return MilvusClient(uri=cfg.milvus_uri)


def make_dashscope_client(cfg: Settings) -> AsyncOpenAI:
    """阿里云百炼客户端（OpenAI 兼容接口，用于 text-embedding-v4 向量化）。"""
    return AsyncOpenAI(
        api_key=cfg.dashscope_api_key,
        base_url=cfg.dashscope_base_url,
        timeout=cfg.deepseek_timeout_sec,
        max_retries=cfg.deepseek_max_retries,
    )


@dataclass
class AppClients:
    """应用 lifespan 持有的共享客户端集合。"""

    deepseek: AsyncOpenAI
    dashscope: AsyncOpenAI
    milvus: MilvusClient


_shared_clients: AppClients | None = None


def make_app_clients(cfg: Settings) -> AppClients:
    """构造共享客户端集合（lifespan 启动时调用）。"""
    return AppClients(
        deepseek=make_deepseek_client(cfg),
        dashscope=make_dashscope_client(cfg),
        milvus=make_milvus_client(cfg),
    )


def _close_sync_quietly(client: Any) -> None:
    close = getattr(client, "close", None)
    if close is None:
        return
    try:
        close()
    except Exception as exc:  # noqa: BLE001 - 清理失败只记日志
        logger.warning("关闭客户端失败：%s", type(exc).__name__)


async def _close_async_quietly(client: Any) -> None:
    close = getattr(client, "close", None)
    if close is None:
        return
    try:
        result = close()
        if inspect.isawaitable(result):
            await result
    except Exception as exc:  # noqa: BLE001 - 清理失败只记日志
        logger.warning("关闭客户端失败：%s", type(exc).__name__)


async def close_app_clients(clients: AppClients) -> None:
    """应用关停时关闭共享客户端（各客户端失败互不影响）。"""
    await _close_async_quietly(clients.deepseek)
    await _close_async_quietly(clients.dashscope)
    _close_sync_quietly(clients.milvus)


def set_shared_clients(clients: AppClients | None) -> None:
    """注册 / 清除进程内共享客户端（lifespan 启动 / 关停时调用）。"""
    global _shared_clients
    _shared_clients = clients


def get_shared_clients() -> AppClients | None:
    """返回当前进程共享客户端集合（未注册时为 None）。"""
    return _shared_clients


@asynccontextmanager
async def async_client_ctx(
    cfg: Settings,
    explicit: AsyncOpenAI | None,
    kind: Literal["deepseek", "dashscope"],
    factory: Any,
) -> AsyncIterator[AsyncOpenAI]:
    """解析异步 OpenAI 客户端：显式注入 > 共享实例 > 临时新建（退出时关闭）。"""
    if explicit is not None:
        yield explicit
        return
    shared = _shared_clients
    if shared is not None:
        yield shared.deepseek if kind == "deepseek" else shared.dashscope
        return
    client = factory(cfg)
    try:
        yield client
    finally:
        await _close_async_quietly(client)


@contextmanager
def milvus_client_ctx(
    cfg: Settings,
    clients: AppClients | None,
    factory: Any,
) -> Iterator[MilvusClient]:
    """解析 Milvus 客户端：显式 clients > 共享实例 > 临时新建（退出时关闭）。"""
    if clients is not None:
        yield clients.milvus
        return
    shared = _shared_clients
    if shared is not None:
        yield shared.milvus
        return
    client = factory(cfg)
    try:
        yield client
    finally:
        _close_sync_quietly(client)
