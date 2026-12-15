"""配置：从仓库根目录 `.env` 读取全部字段（方案 §8 config.py）。

`.env` 位于仓库根 `E:\\Memory_Bank\\.env`，而本文件在 `backend/app/` 下，
因此用 `__file__` 反推绝对路径，不依赖命令的工作目录。
"""

from __future__ import annotations

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/config.py -> parents[0]=app, [1]=backend, [2]=仓库根
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / ".env"


class Settings(BaseSettings):
    """`.env` 的全部字段，字段名即环境变量名的小写形式。"""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---------- 密钥 ----------
    deepseek_api_key: str
    dashscope_api_key: str

    # ---------- DeepSeek（主聊天 + 辅助调用） ----------
    deepseek_base_url: str
    deepseek_chat_model: str
    deepseek_aux_model: str
    thinking_chat_default: bool
    thinking_aux: bool
    deepseek_timeout_sec: int
    deepseek_max_retries: int

    # ---------- 阿里云百炼（向量化） ----------
    dashscope_base_url: str
    embedding_model: str
    embedding_dim: int
    embedding_batch_size: int

    # ---------- Milvus ----------
    milvus_uri: str
    milvus_collection: str

    # ---------- PostgreSQL / 备份 / 日志 ----------
    database_url: str
    pg_pool_min: int
    pg_pool_max: int
    backup_dir: str
    backup_keep_days: int
    backup_keep_recent: int
    log_dir: str

    # ---------- 服务 ----------
    app_host: str
    app_port: int

    # ---------- 短期记忆 ----------
    short_term_window_turns: int
    summary_batch_turns: int
    summary_max_tokens: int
    summary_full_refresh_every: int

    # ---------- 长期记忆（档案） ----------
    profile_max_inject: int
    reflection_every_turns: int

    # ---------- 情景检索 ----------
    rewrite_context_turns: int
    w_vec: float
    w_bm25: float
    w_bm25_raw: float
    rrf_k: int
    retrieve_candidates: int
    retrieve_fact_candidates: int
    retrieve_chunk_min: int
    retrieve_top_k: int
    # 唯一承重门槛：留空 = 暂不启用（§C V11，Step 6 标定后填入）
    retrieve_cosine_floor: float | None = None
    time_boost_alpha: float

    # ---------- 记忆流水线 ----------
    job_heartbeat_interval_sec: int
    job_heartbeat_timeout_sec: int

    @field_validator("retrieve_cosine_floor", mode="before")
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        """`.env` 里 `RETRIEVE_COSINE_FLOOR=` 留空时按 None 处理（不启用门槛）。"""
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("time_boost_alpha")
    @classmethod
    def _alpha_bounded(cls, value: float) -> float:
        """§5.3 第 6 步的形式保证只在 α ≤ 0.5 时成立（时间不可能篡位）。"""
        if not 0 <= value <= 0.5:
            raise ValueError("TIME_BOOST_ALPHA 必须在 [0, 0.5] 内")
        return value

    @field_validator("rrf_k")
    @classmethod
    def _rrf_k_positive(cls, value: int) -> int:
        """`RRF_K <= 0` 会让 `w / (k + rank)` 在 rank 很小时除零或出负分。"""
        if value <= 0:
            raise ValueError("RRF_K 必须为正")
        return value

    @field_validator("rewrite_context_turns")
    @classmethod
    def _rewrite_turns_bounded(cls, value: int) -> int:
        """§5.3 第 1 步要带最近 3~5 轮；配成 0 会让 `recent_turns[-0:]` 变成"全部历史"。"""
        if not 3 <= value <= 5:
            raise ValueError("REWRITE_CONTEXT_TURNS 必须在 3~5 内")
        return value

    @field_validator(
        "short_term_window_turns",
        "summary_batch_turns",
        "summary_max_tokens",
        "summary_full_refresh_every",
    )
    @classmethod
    def _short_term_positive(cls, value: int) -> int:
        """窗口/批量/限长/全量重摘周期都必须为正，0 会让触发条件恒真或窗口为空。"""
        if value < 1:
            raise ValueError("短期记忆相关配置必须 >= 1")
        return value

    @field_validator("reflection_every_turns")
    @classmethod
    def _reflection_every_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("REFLECTION_EVERY_TURNS 必须 >= 1")
        return value


def get_settings() -> Settings:
    """构造并返回配置对象。"""
    return Settings()
