"""外部客户端构造（方案 §8 clients.py）。

DeepSeek 与阿里云百炼都是 OpenAI 兼容接口，统一走 `AsyncOpenAI`；
Milvus 走 pymilvus 的 `MilvusClient`。
"""

from __future__ import annotations

from openai import AsyncOpenAI
from pymilvus import MilvusClient

from app.config import Settings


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
