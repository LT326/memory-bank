"""T6.4 60 轮 soak 压测（方案 §10.2，§C V6/V73–V75）。

用法（工作目录 `backend/`）：

    uv run python ../eval/soak.py --turns 60 --kill-at 30

- 驱动真实后端进程（`python -m app.main`）与 HTTP `/api/chat`（关思考），按 T6.1 语料拼 60 轮；
- 第 `kill_at` 轮在记忆任务 pending/running 时强杀后端并重启，验证 stage 幂等与 upsert 不丢不重；
- 从 `/api/debug/last-turn` 快照计量注入 token（system 各段 + latest_reminder），校验上限与不膨胀；
- 摘要长度按 V74(a) 用真实模型 completion_tokens 校验（保守 estimate_tokens 仅作诊断），并校验相邻版本字符 bigram 重合率；
- 通过 `EVAL_USAGE_LOG_PATH`（仅压测开启的只读埋点，见 V75）统计主聊天 + 辅助调用成本；
- 结束时清理 `__soak__:*` 会话的 PG + Milvus 残留并断言为 0。

上限/阈值常量（V6/V73/V74）：`SOAK_INJECT_TOKEN_CAP` 首轮基线后按峰值 × 1.2 向上取整固化，
`SOAK_SUMMARY_OVERLAP_CAP=0.9`，连续 3 版摘要完全一致判失败。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path
from typing import Any

import httpx2

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import metrics as eval_metrics

SOAK_TITLE_PREFIX = "__soak__"
SOAK_INJECT_TOKEN_CAP = (
    1187  # 基线峰值 989×1.2 向上取整固化（V6/V73，运行 20261217-140824）
)
SOAK_GROWTH_RATIO_CAP = 1.2
SOAK_SUMMARY_MAX_TOKENS = 400
SOAK_SUMMARY_OVERLAP_CAP = 0.9
SOAK_IDENTICAL_VERSION_MAX = 2

# 估算用单价（V75 假设价，人民币 / 百万 token；来源标注日期 2026-12-17，以官方定价页为准）
PRICE_DATE = "2026-12-17"
CURRENCY = "CNY"
PRICE_NOTE = (
    "估算用假设单价（CNY / 百万 token；来源标注日期 2026-12-17，"
    "实际账单以 DeepSeek 官方定价页为准）"
)
DEEPSEEK_PRICE_INPUT_PER_MTOK = 2.0
DEEPSEEK_PRICE_OUTPUT_PER_MTOK = 8.0
DEEPSEEK_PRICE_CACHE_HIT_PER_MTOK = 0.5
PEAK_MULTIPLIER = 1.0
OFFPEAK_MULTIPLIER = 0.5
BEIJING_TZ = timezone(timedelta(hours=8))
OFFPEAK_START = dtime(0, 30)
OFFPEAK_END = dtime(8, 30)

ASCII_WORD_RE = re.compile(r"[A-Za-z0-9_]+")

SOAK_SEGMENTS: tuple[tuple[str, int, int], ...] = (
    ("D01", 1, 8),
    ("D03", 1, 13),
    ("D08", 1, 8),
    ("D07", 1, 10),
    ("D05", 1, 10),
    ("D12", 1, 8),
    ("D06", 1, 3),
)
SOAK_KEY_SOURCES: dict[str, str] = {
    "basics": "D01#1",
    "strawberry": "D03#1",
    "strawberry_retract": "D03#13",
    "order": "D08#2",
    "balatro": "D08#5",
    "kill_turn": "D07#1",
    "hotpot": "D07#10",
    "movie": "D05#10",
    "allergy_retract": "D12#5",
}
SOAK_KILL_TURN_INDEX = 30
SOAK_REQUIRED_ACTIVE_FACTS: tuple[tuple[str, str, str], ...] = (
    ("user", "name", "林澄"),
    ("user", "allergy", "猫毛"),
    ("user", "likes", "香蕉"),
    ("user", "likes", "麻辣火锅"),
    ("user", "likes", "牛油锅底"),
    ("user", "likes", "红茶"),
    ("user", "dislikes", "苦瓜"),
)
SOAK_FORBIDDEN_ACTIVE_FACTS: tuple[tuple[str, str, str], ...] = (
    ("user", "likes", "草莓"),
    ("user", "likes", "绿茶"),
    ("user", "allergy", "花生"),
)
SOAK_SEARCH_CHECKS: tuple[dict[str, Any], ...] = (
    {
        "name": "strawberry_annotation",
        "query": "草莓",
        "kind": "chunk",
        "must_contain": "草莓",
        "require_annotation": True,
    },
    {
        "name": "scenario_movie",
        "query": "雾港旧梦",
        "kind": "chunk",
        "must_contain": "雾港旧梦",
    },
    {
        "name": "scenario_hotpot",
        "query": "渝火巷",
        "kind": "chunk",
        "must_contain": "渝火巷",
    },
    {
        "name": "identifier_order_dash",
        "query": "SKU-20261208-A7",
        "kind": "chunk",
        "must_contain": "SKU-20261208-A7",
        "normalize_identifier": True,
    },
    {
        "name": "identifier_order_plain",
        "query": "SKU20261208A7",
        "kind": "chunk",
        "must_contain": "SKU20261208A7",
        "normalize_identifier": True,
    },
    {
        "name": "identifier_game",
        "query": "Balatro",
        "kind": "chunk",
        "must_contain": "Balatro",
        "casefold": True,
    },
)
SNAPSHOT_REQUIRED_KEYS = {
    "session_id",
    "turn_id",
    "turn_index",
    "messages",
    "sections",
    "recalls",
    "queries",
    "time_range",
    "deep_thinking",
}


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0


@dataclass(frozen=True)
class CostEntry:
    prompt_tokens: int
    completion_tokens: int
    cache_hit_tokens: int
    input_cost_cny: float
    output_cost_cny: float
    total_cost_cny: float
    period: str
    multiplier: float


def estimate_tokens(text: str) -> int:
    """保守 token 上界：CJK/全角字符按 1 字 = 1 token，ASCII 字母数字词按 1 token。"""
    if not text:
        return 0
    cjk = sum(1 for char in text if ord(char) >= 0x2E80)
    ascii_text = "".join(" " if ord(char) >= 0x2E80 else char for char in text)
    return cjk + len(ASCII_WORD_RE.findall(ascii_text))


def summary_overlap(prev: str, curr: str, n: int = 2) -> float:
    """相邻摘要字符 n-gram 重合率：|bigrams(new) ∩ bigrams(old)| / |bigrams(new)|。"""

    def ngrams(text: str) -> set[str]:
        if not text:
            return set()
        if len(text) < n:
            return {text}
        return {text[index : index + n] for index in range(len(text) - n + 1)}

    curr_grams = ngrams(curr)
    if not curr_grams:
        return 0.0
    return len(ngrams(prev) & curr_grams) / len(curr_grams)


def _beijing_period(at: datetime) -> tuple[str, float]:
    beijing = (
        at.replace(tzinfo=BEIJING_TZ)
        if at.tzinfo is None
        else at.astimezone(BEIJING_TZ)
    )
    local_time = beijing.time()
    if OFFPEAK_START <= local_time < OFFPEAK_END:
        return "offpeak", OFFPEAK_MULTIPLIER
    return "peak", PEAK_MULTIPLIER


def _usage_get(usage: Usage | dict[str, Any] | Any, key: str) -> int:
    if isinstance(usage, dict):
        value = usage.get(key)
    else:
        value = getattr(usage, key, None)
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def cost_of(usage: Usage | dict[str, Any] | Any, at: datetime) -> CostEntry:
    prompt_tokens = _usage_get(usage, "prompt_tokens")
    completion_tokens = _usage_get(usage, "completion_tokens")
    cache_hit = _usage_get(usage, "cache_hit_tokens")
    if not cache_hit:
        cache_hit = _usage_get(usage, "prompt_cache_hit_tokens")
    cache_hit = min(cache_hit, prompt_tokens)
    cache_miss = max(0, prompt_tokens - cache_hit)
    period, multiplier = _beijing_period(at)
    input_cost = (
        (
            cache_miss * DEEPSEEK_PRICE_INPUT_PER_MTOK
            + cache_hit * DEEPSEEK_PRICE_CACHE_HIT_PER_MTOK
        )
        / 1_000_000
        * multiplier
    )
    output_cost = (
        completion_tokens * DEEPSEEK_PRICE_OUTPUT_PER_MTOK / 1_000_000 * multiplier
    )
    return CostEntry(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cache_hit_tokens=cache_hit,
        input_cost_cny=input_cost,
        output_cost_cny=output_cost,
        total_cost_cny=input_cost + output_cost,
        period=period,
        multiplier=multiplier,
    )


def build_soak_turns(
    corpus: Sequence[Any], total_turns: int = 60
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """从 T6.1 语料按固定分段拼出压测对话，返回（轮列表, 关键轮号表）。"""
    by_id = {dialogue.dialogue_id: dialogue for dialogue in corpus}
    turns: list[dict[str, Any]] = []
    source_to_session_index: dict[str, int] = {}
    for dialogue_id, start, end in SOAK_SEGMENTS:
        dialogue = by_id[dialogue_id]
        for local_index in range(start, end + 1):
            if len(turns) >= total_turns:
                break
            source_turn = dialogue.turns[local_index - 1]
            session_index = len(turns) + 1
            source = f"{dialogue_id}#{local_index}"
            source_to_session_index[source] = session_index
            turns.append(
                {
                    "turn_index": session_index,
                    "user": source_turn.user,
                    "assistant": source_turn.assistant,
                    "source": source,
                }
            )
    key_turns = {
        key: source_to_session_index[source]
        for key, source in SOAK_KEY_SOURCES.items()
        if source in source_to_session_index
    }
    return turns, key_turns


def evaluate_injection_curve(
    inject_tokens: Sequence[int],
    *,
    cap: int = SOAK_INJECT_TOKEN_CAP,
    window_start: int = 31,
    growth_ratio_cap: float = SOAK_GROWTH_RATIO_CAP,
) -> dict[str, Any]:
    values = [int(value) for value in inject_tokens]
    if not values:
        return {
            "n": 0,
            "peak": 0,
            "cap": cap,
            "cap_ok": False,
            "growth_ok": False,
            "passed": False,
        }
    peak = max(values)
    cap_ok = peak <= cap
    window = values[window_start - 1 :]
    if len(window) >= 2:
        mid = len(window) // 2
        early = window[:mid]
        late = window[mid:]
        early_peak = max(early)
        late_peak = max(late)
        early_median = float(statistics.median(early))
        late_median = float(statistics.median(late))
        peak_growth = (late_peak / early_peak) if early_peak else 1.0
        median_growth = (late_median / early_median) if early_median else 1.0
        growth_ok = (
            late_peak <= early_peak * growth_ratio_cap
            and late_median <= early_median * growth_ratio_cap
        )
    else:
        early_peak = late_peak = 0
        early_median = late_median = 0.0
        peak_growth = median_growth = 1.0
        growth_ok = True
    return {
        "n": len(values),
        "peak": peak,
        "cap": cap,
        "cap_ok": cap_ok,
        "window_start": window_start,
        "early_peak": early_peak,
        "late_peak": late_peak,
        "peak_growth_ratio": peak_growth,
        "early_median": early_median,
        "late_median": late_median,
        "median_growth_ratio": median_growth,
        "growth_ratio_cap": growth_ratio_cap,
        "growth_ok": growth_ok,
        "passed": cap_ok and growth_ok,
    }


def evaluate_summary_versions(
    versions: Sequence[dict[str, Any]],
    *,
    max_tokens: int = SOAK_SUMMARY_MAX_TOKENS,
    overlap_cap: float = SOAK_SUMMARY_OVERLAP_CAP,
    identical_max: int = SOAK_IDENTICAL_VERSION_MAX,
) -> dict[str, Any]:
    """V74(a)：长度用真实模型 completion_tokens 判定；保守估计仅作诊断展示。"""
    ordered = sorted(versions, key=lambda item: int(item["version"]))
    issues: list[str] = []
    actual_lengths: list[int] = []
    estimate_lengths: list[int] = []
    overlaps: list[float] = []
    previous_text: str | None = None
    identical_streak = 0
    details: list[dict[str, Any]] = []
    for item in ordered:
        text = str(item.get("text", ""))
        estimate_length = estimate_tokens(text)
        estimate_lengths.append(estimate_length)
        actual_tokens = item.get("actual_completion_tokens")
        if actual_tokens is None:
            issues.append(
                f"summary v{item['version']} 缺少实际 completion_tokens（usage 埋点未匹配）"
            )
            actual_length = None
        else:
            actual_length = int(actual_tokens)
            actual_lengths.append(actual_length)
            if actual_length > max_tokens:
                issues.append(
                    f"summary v{item['version']} 实际 completion_tokens "
                    f"{actual_length} > {max_tokens}"
                )
        overlap = summary_overlap(previous_text or "", text) if previous_text else 0.0
        if previous_text is not None:
            overlaps.append(overlap)
            if overlap > overlap_cap:
                issues.append(
                    f"summary v{item['version']} bigram 重合率 {overlap:.3f} > {overlap_cap}"
                )
        if previous_text is not None and text == previous_text:
            identical_streak += 1
        else:
            identical_streak = 1
        if identical_streak > identical_max:
            issues.append(
                f"summary 连续 {identical_streak} 版完全相同（v{item['version']}）"
            )
        details.append(
            {
                "version": int(item["version"]),
                "actual_completion_tokens": actual_length,
                "estimate_tokens_diagnostic": estimate_length,
                "overlap": overlap,
                "stale": bool(item.get("stale", False)),
            }
        )
        previous_text = text
    return {
        "n_versions": len(ordered),
        "max_actual_completion_tokens": max(actual_lengths) if actual_lengths else 0,
        "min_actual_completion_tokens": min(actual_lengths) if actual_lengths else 0,
        "max_estimate_tokens_diagnostic": max(estimate_lengths)
        if estimate_lengths
        else 0,
        "max_overlap": max(overlaps) if overlaps else 0.0,
        "identical_max": identical_max,
        "details": details,
        "issues": issues,
        "passed": not issues and bool(ordered),
    }


def pending_or_running_turn_jobs(
    jobs: Sequence[dict[str, Any]], turn_id: int
) -> list[dict[str, Any]]:
    return [
        job
        for job in jobs
        if job.get("turn_id") == turn_id and job.get("status") in ("pending", "running")
    ]


def find_single_predicate_violations(
    active_facts: Sequence[tuple[str, str, str]],
) -> list[tuple[str, str, int]]:
    counts = Counter(
        (subject, predicate)
        for subject, predicate, _obj in active_facts
        if (
            (entry := eval_metrics.predicates.PREDICATES.get(predicate)) is not None
            and entry.cardinality == "single"
        )
    )
    return [
        (subject, predicate, count)
        for (subject, predicate), count in sorted(counts.items())
        if count > 1
    ]


def evaluate_recovery_consistency(
    *,
    pg_chunk_count: int,
    milvus_chunk_count: int,
    duplicate_chunk_groups: int,
    active_facts: Sequence[tuple[str, str, str]],
    milvus_fact_count: int,
    turn_kill_expected: set[tuple[str, str, str]],
    turn_kill_active: set[tuple[str, str, str]],
) -> dict[str, Any]:
    issues: list[str] = []
    if duplicate_chunk_groups:
        issues.append(f"PG chunks 存在重复 (turn_id, seq) 组：{duplicate_chunk_groups}")
    if pg_chunk_count != milvus_chunk_count:
        issues.append(
            f"chunks 数量不一致：PG={pg_chunk_count} Milvus={milvus_chunk_count}"
        )
    if len(active_facts) != len(set(active_facts)):
        issues.append("active facts 存在重复三元组")
    if len(set(active_facts)) != milvus_fact_count:
        issues.append(
            f"facts 数量不一致：PG active={len(set(active_facts))} Milvus={milvus_fact_count}"
        )
    violations = find_single_predicate_violations(active_facts)
    if violations:
        issues.append(f"single 谓词存在多条 active：{violations}")
    missing = turn_kill_expected - turn_kill_active
    extra = turn_kill_active - turn_kill_expected
    if missing:
        issues.append(f"第 kill 轮预期事实缺失：{sorted(missing)}")
    if extra:
        issues.append(f"第 kill 轮多抽事实：{sorted(extra)}")
    return {"passed": not issues, "issues": issues}


def _identifier_in_text(token: str, text: str) -> bool:
    def norm(value: str) -> str:
        return re.sub(r"[-_]", "", value).casefold()

    return norm(token) in norm(text)


def job_list_all_done(jobs: Sequence[dict[str, Any]], *, minimum: int = 1) -> bool:
    return len(jobs) >= minimum and all(job.get("status") == "done" for job in jobs)


def job_list_failed(jobs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [job for job in jobs if job.get("status") in ("failed", "partial")]


async def cleanup_soak_sessions(
    cfg: Any, session_ids: Sequence[int]
) -> dict[str, dict[str, int]]:
    residues: dict[str, dict[str, int]] = {}
    for session_id in session_ids:
        residues[str(session_id)] = await eval_metrics.cleanup_eval_session(
            cfg, int(session_id)
        )
    return residues


async def _prepare_soak_state(cfg: Any) -> dict[str, Any]:
    from app.clients import make_milvus_client
    from app.db import connection

    client = make_milvus_client(cfg)
    try:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM sessions WHERE starts_with(title, %s) ORDER BY id",
                (f"{SOAK_TITLE_PREFIX}:",),
            )
            leftovers = [int(row[0]) for row in await cur.fetchall()]
        if leftovers:
            residues = await cleanup_soak_sessions(cfg, leftovers)
            if any(any(residue.values()) for residue in residues.values()):
                raise RuntimeError(f"清理历史 soak 会话失败：{residues}")
        async with connection() as conn, conn.cursor() as cur:
            counts = {}
            for table in (
                "sessions",
                "turns",
                "messages",
                "chunks",
                "facts",
                "summaries",
                "reflections",
                "memory_jobs",
            ):
                await cur.execute(f"SELECT count(*) FROM {table}")
                counts[table] = int((await cur.fetchone())[0])
            if any(counts.values()):
                raise RuntimeError(
                    "soak 要求隔离的空库/空集合（仅 persona），当前非空："
                    f"{counts}；请先清理或在临时库/临时 collection 上运行"
                )
            await cur.execute(
                "SELECT name, personality, style, relationship, deep_thinking "
                "FROM persona WHERE id = 1"
            )
            row = await cur.fetchone()
            persona_snapshot = tuple(row) if row is not None else None
        has_rows = list(
            client.query(
                collection_name=cfg.milvus_collection,
                filter="pk >= 0",
                output_fields=["pk"],
                limit=1,
                consistency_level="Strong",
            )
        )
        if has_rows:
            raise RuntimeError(
                "soak 要求 Milvus collection 为空；当前存在实体，"
                "请先清理或在临时 collection 上运行"
            )
        return {
            "persona_snapshot": persona_snapshot,
            "cleaned_leftover_sessions": leftovers,
        }
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _spawn_backend(
    port: int,
    usage_log_path: Path,
    stdout_handle: Any,
    env_base: dict[str, str],
) -> subprocess.Popen:
    env = env_base.copy()
    env["APP_HOST"] = "127.0.0.1"
    env["APP_PORT"] = str(port)
    env["EVAL_USAGE_LOG_PATH"] = str(usage_log_path)
    env["PYTHONUNBUFFERED"] = "1"
    return subprocess.Popen(
        [sys.executable, "-m", "app.main"],
        cwd=str(BACKEND_DIR),
        env=env,
        stdout=stdout_handle,
        stderr=subprocess.STDOUT,
    )


def _wait_backend_ready(
    base_url: str, proc: subprocess.Popen, timeout_sec: float = 45.0
) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            response = httpx2.get(f"{base_url}/openapi.json", timeout=1.0)
        except (httpx2.HTTPError, OSError):
            time.sleep(0.3)
            continue
        if response.status_code == 200:
            return True
        time.sleep(0.3)
    return False


def _stop_backend(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.kill()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def _http_json(
    base_url: str,
    method: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> tuple[int, Any]:
    try:
        with httpx2.Client(timeout=timeout) as client:
            response = client.request(
                method, f"{base_url}{path}", json=payload, params=params
            )
            try:
                body = response.json()
            except ValueError:
                body = {"_raw": response.text}
            return response.status_code, body
    except (httpx2.HTTPError, OSError) as exc:
        return 0, {"error": type(exc).__name__}


def _post_chat_sse(
    base_url: str, payload: dict[str, Any], *, timeout: float = 300.0
) -> tuple[int, list[tuple[str, dict[str, Any]]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    try:
        with (
            httpx2.Client(timeout=timeout) as client,
            client.stream("POST", f"{base_url}/api/chat", json=payload) as response,
        ):
            if response.status_code != 200:
                return response.status_code, events
            current_event = ""
            for raw_line in response.iter_lines():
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
                    events.append((current_event, parsed))
                    current_event = ""
            return 200, events
    except (httpx2.HTTPError, OSError) as exc:
        return 0, [("transport_error", {"error": type(exc).__name__})]


def _fetch_jobs(base_url: str, session_id: int) -> list[dict[str, Any]]:
    code, body = _http_json(
        base_url,
        "GET",
        "/api/memory/jobs",
        params={"session_id": session_id, "limit": 500},
    )
    if code != 200 or not isinstance(body, dict):
        return []
    return list(body.get("items") or [])


def _wait_jobs_all_done(
    base_url: str,
    session_id: int,
    *,
    timeout_sec: float = 300.0,
    minimum: int = 1,
) -> tuple[bool, list[dict[str, Any]], float]:
    started = time.monotonic()
    deadline = started + timeout_sec
    last_jobs: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        last_jobs = _fetch_jobs(base_url, session_id)
        failed = job_list_failed(last_jobs)
        if failed:
            return False, last_jobs, time.monotonic() - started
        if job_list_all_done(last_jobs, minimum=minimum):
            return True, last_jobs, time.monotonic() - started
        time.sleep(0.5)
    return False, last_jobs, time.monotonic() - started


def _read_usage_entries(
    path: Path, start_index: int
) -> tuple[list[dict[str, Any]], int]:
    if not path.exists():
        return [], start_index
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except ValueError:
            continue
    return entries[start_index:], len(entries)


def _summarize_usage(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    prompt_tokens = 0
    completion_tokens = 0
    cache_hit_tokens = 0
    total_cost = 0.0
    input_cost = 0.0
    output_cost = 0.0
    periods: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    for entry in entries:
        usage = Usage(
            prompt_tokens=int(entry.get("prompt_tokens") or 0),
            completion_tokens=int(entry.get("completion_tokens") or 0),
            cache_hit_tokens=int(
                entry.get("prompt_cache_hit_tokens")
                or entry.get("cache_hit_tokens")
                or 0
            ),
        )
        try:
            stamp = datetime.fromisoformat(str(entry.get("ts")))
        except ValueError:
            stamp = datetime.now().astimezone()
        cost = cost_of(usage, stamp)
        prompt_tokens += usage.prompt_tokens
        completion_tokens += usage.completion_tokens
        cache_hit_tokens += cost.cache_hit_tokens
        input_cost += cost.input_cost_cny
        output_cost += cost.output_cost_cny
        total_cost += cost.total_cost_cny
        periods[cost.period] += 1
        kinds[str(entry.get("kind", "unknown"))] += 1
    if len(periods) > 1:
        period_label = "mixed"
    elif periods:
        period_label = next(iter(periods))
    else:
        period_label = "none"
    return {
        "calls": len(entries),
        "kinds": dict(kinds),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cache_hit_tokens": cache_hit_tokens,
        "input_cost_cny": input_cost,
        "output_cost_cny": output_cost,
        "total_cost_cny": total_cost,
        "periods": dict(periods),
        "period": period_label,
    }


async def _load_summary_versions(session_id: int) -> list[dict[str, Any]]:
    from app.db import connection

    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT version, range_start, range_end, topic, open_items, tone, stale "
            "FROM summaries WHERE session_id = %s ORDER BY version ASC",
            (session_id,),
        )
        rows = await cur.fetchall()
    return [
        {
            "version": int(row[0]),
            "range_start": int(row[1]),
            "range_end": int(row[2]),
            "text": f"话题：{row[3]}\n未决事项：{row[4]}\n情绪基调：{row[5]}",
            "stale": bool(row[6]),
        }
        for row in rows
    ]


async def _check_recovery_state(
    cfg: Any,
    session_id: int,
    kill_turn_id: int,
    expected_kill_facts: set[tuple[str, str, str]],
) -> dict[str, Any]:
    from app.clients import make_milvus_client
    from app.db import connection

    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT count(*) FROM chunks WHERE session_id = %s", (session_id,)
        )
        pg_chunk_count = int((await cur.fetchone())[0])
        await cur.execute(
            "SELECT count(*) FROM ("
            "SELECT turn_id, seq FROM chunks WHERE session_id = %s "
            "GROUP BY turn_id, seq HAVING count(*) > 1) dup",
            (session_id,),
        )
        duplicate_chunk_groups = int((await cur.fetchone())[0])
        await cur.execute(
            "SELECT subject, predicate, object, evidence_turn_id FROM facts "
            "WHERE status = 'active' ORDER BY id"
        )
        active_rows = await cur.fetchall()
        await cur.execute(
            "SELECT subject, predicate, object FROM facts "
            "WHERE status = 'active' AND evidence_turn_id = %s",
            (kill_turn_id,),
        )
        kill_rows = await cur.fetchall()
    active_facts = [(row[0], row[1], row[2]) for row in active_rows]
    kill_turn_active = {(row[0], row[1], row[2]) for row in kill_rows}
    client = make_milvus_client(cfg)
    try:
        milvus_rows = list(
            client.query(
                collection_name=cfg.milvus_collection,
                filter=f"session_id == {session_id}",
                output_fields=["pk", "kind", "text"],
                limit=10000,
                consistency_level="Strong",
            )
        )
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()
    milvus_chunks = sum(1 for row in milvus_rows if row.get("kind") == "chunk")
    milvus_facts = sum(1 for row in milvus_rows if row.get("kind") == "fact")
    report = evaluate_recovery_consistency(
        pg_chunk_count=pg_chunk_count,
        milvus_chunk_count=milvus_chunks,
        duplicate_chunk_groups=duplicate_chunk_groups,
        active_facts=active_facts,
        milvus_fact_count=milvus_facts,
        turn_kill_expected=expected_kill_facts,
        turn_kill_active=kill_turn_active,
    )
    report.update(
        {
            "pg_chunks": pg_chunk_count,
            "milvus_chunks": milvus_chunks,
            "pg_active_facts": len(set(active_facts)),
            "milvus_facts": milvus_facts,
            "duplicate_chunk_groups": duplicate_chunk_groups,
            "kill_turn_active_facts": [list(item) for item in sorted(kill_turn_active)],
        }
    )
    return report


async def _collect_summary_snapshot(
    session_id: int,
    previous_versions: list[dict[str, Any]],
    completion_by_version: dict[int, int | None],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    versions = await _load_summary_versions(session_id)
    for item in versions:
        item["actual_completion_tokens"] = completion_by_version.get(item["version"])
    if len(versions) > len(previous_versions):
        new_versions = versions[len(previous_versions) :]
        previous_text = previous_versions[-1]["text"] if previous_versions else ""
        latest = new_versions[-1]
        latest_info = {
            "version": latest["version"],
            "actual_completion_tokens": latest.get("actual_completion_tokens"),
            "estimate_tokens_diagnostic": estimate_tokens(latest["text"]),
            "overlap": (
                summary_overlap(previous_text, latest["text"]) if previous_text else 0.0
            ),
            "stale": latest["stale"],
        }
        return versions, latest_info
    return versions, None


async def _search_assertions(base_url: str) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for check in SOAK_SEARCH_CHECKS:
        code, body = _http_json(
            base_url,
            "GET",
            "/api/memory/search",
            params={"q": check["query"]},
        )
        items = body.get("items") if code == 200 and isinstance(body, dict) else []
        matched = None
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                if not item.get("selected"):
                    continue
                if item.get("kind") != check["kind"]:
                    continue
                text = str(item.get("text", ""))
                if check.get("normalize_identifier"):
                    text_ok = _identifier_in_text(check["must_contain"], text)
                elif check.get("casefold"):
                    text_ok = check["must_contain"].casefold() in text.casefold()
                else:
                    text_ok = check["must_contain"] in text
                if not text_ok:
                    continue
                if check.get("require_annotation") and not item.get("annotation"):
                    continue
                matched = item
                break
        result = {
            "name": check["name"],
            "query": check["query"],
            "code": code,
            "ok": matched is not None,
        }
        if matched is not None:
            result.update(
                {
                    "pk": matched.get("pk"),
                    "kind": matched.get("kind"),
                    "text_excerpt": str(matched.get("text", ""))[:120],
                    "annotation": matched.get("annotation"),
                }
            )
        results[check["name"]] = result
    return results


def _snapshot_injection_metrics(snapshot: dict[str, Any]) -> dict[str, Any]:
    messages = snapshot.get("messages") or []
    system_content = ""
    if messages and isinstance(messages[0], dict):
        system_content = str(messages[0].get("content", ""))
    reminder = str(snapshot.get("date_reminder", ""))
    sections = snapshot.get("sections") or {}
    section_chars = {str(key): len(str(value or "")) for key, value in sections.items()}
    system_tokens = estimate_tokens(system_content)
    reminder_tokens = estimate_tokens(reminder)
    return {
        "inject_tokens": system_tokens + reminder_tokens,
        "system_tokens": system_tokens,
        "reminder_tokens": reminder_tokens,
        "section_chars": section_chars,
        "system_content": system_content,
    }


def format_soak_report(result: dict[str, Any]) -> str:
    lines = [
        f"=== T6.4 60 轮 soak（run_id={result['run_id']}, turns={result['turns']}）===",
        "逐轮结果：",
    ]
    for round_info in result["rounds"]:
        summary = round_info.get("summary")
        summary_text = (
            f"summary=v{summary['version']}("
            f"actual={summary['actual_completion_tokens']}t,"
            f"est={summary['estimate_tokens_diagnostic']}t,"
            f"ov={summary['overlap']:.3f})"
            if summary
            else "summary=-"
        )
        lines.append(
            f"  [R{round_info['turn_index']:02d}] inject={round_info['inject_tokens']} "
            f"prompt={round_info.get('prompt_tokens')} "
            f"usage={round_info['usage']['prompt_tokens']}/"
            f"{round_info['usage']['completion_tokens']} "
            f"cost=¥{round_info['usage']['total_cost_cny']:.4f} "
            f"period={round_info['usage']['period']} {summary_text}"
        )
    curve = result["injection_curve"]
    lines.append(
        f"注入 token 曲线：peak={curve['peak']} cap={curve['cap']} "
        f"cap_ok={curve['cap_ok']}；31-45 peak={curve['early_peak']} "
        f"46-60 peak={curve['late_peak']} "
        f"peak_growth={curve['peak_growth_ratio']:.3f} "
        f"median_growth={curve['median_growth_ratio']:.3f} "
        f"growth_ok={curve['growth_ok']} passed={curve['passed']}"
    )
    summary_report = result["summary_bounds"]
    lines.append(
        f"摘要界（V74(a)）：versions={summary_report['n_versions']} "
        f"max_actual_completion_tokens="
        f"{summary_report['max_actual_completion_tokens']}（≤400） "
        f"max_estimate_tokens_diagnostic="
        f"{summary_report['max_estimate_tokens_diagnostic']}（保守估计仅诊断） "
        f"max_bigram_overlap={summary_report['max_overlap']:.3f}"
        f"（≤{SOAK_SUMMARY_OVERLAP_CAP}） passed={summary_report['passed']}"
    )
    for detail in summary_report["details"]:
        lines.append(
            f"  v{detail['version']}: actual_completion_tokens="
            f"{detail['actual_completion_tokens']} "
            f"estimate_diagnostic={detail['estimate_tokens_diagnostic']} "
            f"overlap={detail['overlap']:.3f} stale={detail['stale']}"
        )
    recovery = result.get("recovery") or {}
    lines.append(
        "第 30 轮 kill/重启："
        f"killed_job_states={recovery.get('killed_job_states')}；"
        f"recovery_seconds={recovery.get('recovery_seconds')}；"
        f"consistency_passed={recovery.get('consistency', {}).get('passed')}"
    )
    for issue in recovery.get("consistency", {}).get("issues", []):
        lines.append(f"  FAIL consistency: {issue}")
    lines.append("验收 1–5 关键状态断言：")
    for name, payload in result["acceptance"].items():
        mark = "PASS" if payload.get("passed") else "FAIL"
        lines.append(f"  [{mark}] {name}: {payload.get('detail')}")
    cost = result["cost"]
    lines.append(
        f"成本合计：calls={cost['calls']} prompt_tokens={cost['prompt_tokens']} "
        f"completion_tokens={cost['completion_tokens']} "
        f"cost=¥{cost['total_cost_cny']:.4f} period={cost['period']} "
        f"breakdown={cost['periods']} by_kind={cost['kinds']}"
    )
    lines.append(f"价格口径：{PRICE_NOTE}（{PRICE_DATE}, {CURRENCY}）")
    cleanup_total = sum(
        value for residue in result["cleanup"].values() for value in residue.values()
    )
    lines.append(
        f"清理残留：{result['cleanup']}（判定={cleanup_total}）；"
        f"persona_unchanged={result['persona_unchanged']}"
    )
    lines.append(f"raw={result['raw_results_path']}；passed={result['passed']}")
    return "\n".join(lines)


async def run_soak(turns: int = 60, *, kill_at: int | None = 30) -> dict[str, Any]:
    """T6.4 主流程：真后端进程 + HTTP /api/chat 跑 turns 轮并断言。"""
    from app.config import get_settings
    from app.db import close_pool

    cfg = get_settings()
    corpus = eval_metrics.load_corpus()
    soak_turns, key_turns = build_soak_turns(corpus, turns)
    if len(soak_turns) != turns:
        raise ValueError(f"请求 {turns} 轮超出语料可拼上限 {len(soak_turns)}")
    fact_labels = eval_metrics.load_fact_labels()
    kill_label = next(
        (
            label
            for label in fact_labels
            if label.dialogue_id == "D07" and label.turn_index == 1
        ),
        None,
    )
    expected_kill_facts = (
        {
            (fact.subject, fact.predicate, fact.object)
            for fact in kill_label.expected_facts
        }
        if kill_label is not None
        else set()
    )
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    prepared = await _prepare_soak_state(cfg)
    persona_before = prepared["persona_snapshot"]
    temp_dir = Path(tempfile.mkdtemp(prefix="mb_soak_"))
    usage_log_path = temp_dir / "usage.jsonl"
    backend_log_path = temp_dir / "backend.log"
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env_base = os.environ.copy()
    log_handle = backend_log_path.open("w", encoding="utf-8")
    proc: subprocess.Popen | None = None
    session_id = 0
    cleanup_results: dict[str, dict[str, int]] = {}
    rounds: list[dict[str, Any]] = []
    summary_versions: list[dict[str, Any]] = []
    summary_completion_by_version: dict[int, int | None] = {}
    usage_count = 0
    all_usage_entries: list[dict[str, Any]] = []
    failures: list[str] = []
    recovery: dict[str, Any] | None = None
    acceptance: dict[str, dict[str, Any]] = {}
    kill_turn_index = kill_at if kill_at and kill_at > 0 else None

    def note_failure(message: str) -> None:
        failures.append(message)
        print(f"  FAIL {message}")

    try:
        proc = _spawn_backend(port, usage_log_path, log_handle, env_base)
        if not _wait_backend_ready(base_url, proc):
            tail = backend_log_path.read_text(encoding="utf-8", errors="replace")[
                -2000:
            ]
            raise RuntimeError(f"soak 后端启动失败：\n{tail}")
        code, body = _http_json(
            base_url,
            "POST",
            "/api/sessions",
            payload={"title": f"{SOAK_TITLE_PREFIX}:{run_id}"},
        )
        if code != 200 or not isinstance(body, dict):
            raise RuntimeError(f"创建 soak session 失败：code={code} body={body}")
        session_id = int(body["id"])

        for turn in soak_turns:
            index = int(turn["turn_index"])
            code, events = await asyncio.to_thread(
                _post_chat_sse,
                base_url,
                {
                    "session_id": session_id,
                    "message": turn["user"],
                    "deep_thinking": False,
                },
            )
            names = [name for name, _ in events]
            done_payload = next(
                (payload for name, payload in events if name == "done"), {}
            )
            session_payload = next(
                (payload for name, payload in events if name == "session"), {}
            )
            if code != 200 or "done" not in names:
                note_failure(
                    f"R{index} /api/chat 未正常完成 code={code} events={names} "
                    f"errors={[p for n, p in events if n == 'error']}"
                )
                break
            turn_id = int(
                done_payload.get("turn_id") or session_payload.get("turn_id") or 0
            )
            snapshot_code, snapshot = _http_json(
                base_url, "GET", "/api/debug/last-turn"
            )
            if snapshot_code != 200 or not isinstance(snapshot, dict):
                note_failure(
                    f"R{index} /api/debug/last-turn 不可读 code={snapshot_code}"
                )
                snapshot = {}
            snapshot_metrics = _snapshot_injection_metrics(snapshot)
            if snapshot_metrics["inject_tokens"] <= 0:
                note_failure(f"R{index} 注入 token 计量为 0")
            prompt_tokens = None
            snapshot_usage = snapshot.get("usage")
            if isinstance(snapshot_usage, dict):
                prompt_tokens = snapshot_usage.get("prompt_tokens")
            if prompt_tokens is None:
                done_usage = done_payload.get("usage")
                if isinstance(done_usage, dict):
                    prompt_tokens = done_usage.get("prompt_tokens")

            if kill_turn_index is not None and index == kill_turn_index:
                jobs = _fetch_jobs(base_url, session_id)
                killable = pending_or_running_turn_jobs(jobs, turn_id)
                probe_deadline = time.monotonic() + 3.0
                while not killable and time.monotonic() < probe_deadline:
                    await asyncio.sleep(0.05)
                    jobs = _fetch_jobs(base_url, session_id)
                    killable = pending_or_running_turn_jobs(jobs, turn_id)
                kill_hit = bool(killable)
                if not kill_hit:
                    note_failure(
                        f"R{index} kill 时机未命中：turn {turn_id} 无 pending/running 任务"
                    )
                killed_states = [
                    {
                        "id": job.get("id"),
                        "task_type": job.get("task_type"),
                        "stage": job.get("stage"),
                        "status": job.get("status"),
                    }
                    for job in killable
                ]
                kill_started = time.monotonic()
                _stop_backend(proc)
                proc = _spawn_backend(port, usage_log_path, log_handle, env_base)
                restarted_ready = _wait_backend_ready(base_url, proc)
                if not restarted_ready:
                    note_failure("kill 后后端重启未就绪")
                    break
                ok, jobs_after, recovery_elapsed = _wait_jobs_all_done(
                    base_url,
                    session_id,
                    timeout_sec=240.0,
                    minimum=max(1, len(jobs)),
                )
                recovery = {
                    "turn_index": index,
                    "turn_id": turn_id,
                    "kill_hit": kill_hit,
                    "killed_job_states": killed_states,
                    "restarted_ready": restarted_ready,
                    "jobs_done": ok,
                    "recovery_seconds": round(time.monotonic() - kill_started, 2),
                    "jobs_after_count": len(jobs_after),
                    "failed_jobs": job_list_failed(jobs_after),
                }
                if not ok:
                    note_failure(
                        f"R{index} kill 重启后任务未全部 done：failed={recovery['failed_jobs']}"
                    )
                consistency = await _check_recovery_state(
                    cfg, session_id, turn_id, expected_kill_facts
                )
                recovery["consistency"] = consistency
                if not consistency["passed"]:
                    note_failure(
                        f"R{index} 重启一致性断言失败：{consistency['issues']}"
                    )
            else:
                ok, jobs_after, _elapsed = _wait_jobs_all_done(
                    base_url,
                    session_id,
                    timeout_sec=300.0,
                    minimum=max(1, (index * 4)),
                )
                if not ok:
                    note_failure(
                        f"R{index} 任务未全部 done：failed={job_list_failed(jobs_after)}"
                    )
                    break

            new_entries, usage_count = _read_usage_entries(usage_log_path, usage_count)
            all_usage_entries.extend(new_entries)
            for entry in new_entries:
                if entry.get("kind") != "summarize":
                    continue
                meta = entry.get("meta") or {}
                version = meta.get("version")
                if isinstance(version, int):
                    raw_completion = entry.get("completion_tokens")
                    if isinstance(raw_completion, bool) or not isinstance(
                        raw_completion, (int, float)
                    ):
                        summary_completion_by_version.setdefault(version, None)
                    else:
                        completion_tokens = max(0, int(raw_completion))
                        existing = summary_completion_by_version.get(version)
                        summary_completion_by_version[version] = (
                            completion_tokens
                            if existing is None
                            else max(existing, completion_tokens)
                        )
            round_usage = _summarize_usage(new_entries)
            summary_versions, latest_summary = await _collect_summary_snapshot(
                session_id, summary_versions, summary_completion_by_version
            )
            rounds.append(
                {
                    "turn_index": index,
                    "source": turn["source"],
                    "inject_tokens": snapshot_metrics["inject_tokens"],
                    "system_tokens": snapshot_metrics["system_tokens"],
                    "reminder_tokens": snapshot_metrics["reminder_tokens"],
                    "section_chars": snapshot_metrics["section_chars"],
                    "prompt_tokens": prompt_tokens,
                    "usage": round_usage,
                    "summary": latest_summary,
                }
            )
        # ---------- 最终验收断言 ----------
        ok_final, final_jobs, _ = _wait_jobs_all_done(
            base_url, session_id, timeout_sec=60.0, minimum=max(1, turns * 4)
        )
        if not ok_final:
            note_failure(f"最终任务未全部 done：failed={job_list_failed(final_jobs)}")
        code_profile, profile_body = _http_json(
            base_url, "GET", "/api/memory/profile", params={"status": "active"}
        )
        active_items = (
            profile_body.get("items", [])
            if code_profile == 200 and isinstance(profile_body, dict)
            else []
        )
        active_facts = {
            (
                str(item.get("subject")),
                str(item.get("predicate")),
                str(item.get("object")),
            )
            for item in active_items
            if isinstance(item, dict)
        }
        missing_active = [
            fact for fact in SOAK_REQUIRED_ACTIVE_FACTS if fact not in active_facts
        ]
        forbidden_active = [
            fact for fact in SOAK_FORBIDDEN_ACTIVE_FACTS if fact in active_facts
        ]
        acceptance["acceptance1_cross_turn_memory"] = {
            "passed": not missing_active and not forbidden_active,
            "detail": (
                f"required_active={len(SOAK_REQUIRED_ACTIVE_FACTS) - len(missing_active)}/"
                f"{len(SOAK_REQUIRED_ACTIVE_FACTS)}; missing={missing_active}; "
                f"forbidden_active={forbidden_active}"
            ),
        }
        snapshot_code, snapshot_final = _http_json(
            base_url, "GET", "/api/debug/last-turn"
        )
        snapshot_ok = (
            snapshot_code == 200
            and isinstance(snapshot_final, dict)
            and SNAPSHOT_REQUIRED_KEYS.issubset(snapshot_final.keys())
            and snapshot_final.get("deep_thinking") is False
        )
        snapshot_system = ""
        snapshot_final_metrics: dict[str, Any] | None = None
        if isinstance(snapshot_final, dict):
            snapshot_final_metrics = _snapshot_injection_metrics(snapshot_final)
            snapshot_system = snapshot_final_metrics["system_content"]
        profile_evident = all(
            token in snapshot_system for token in ("林澄", "猫毛", "香蕉")
        )
        acceptance["acceptance5_debug_snapshot"] = {
            "passed": snapshot_ok and profile_evident,
            "detail": (
                f"keys_ok={snapshot_ok}; profile_in_system={profile_evident}; "
                f"inject_tokens="
                f"{snapshot_final_metrics.get('inject_tokens') if snapshot_final_metrics else None}"
            ),
        }
        search_results = await _search_assertions(base_url)
        strawberry_ok = bool(search_results.get("strawberry_annotation", {}).get("ok"))
        acceptance["acceptance2_soft_delete_no_resurrect"] = {
            "passed": (strawberry_ok and ("user", "likes", "草莓") not in active_facts),
            "detail": (
                f"strawberry_chunk_annotated={strawberry_ok}; "
                f"old_fact_active={('user', 'likes', '草莓') in active_facts}; "
                f"search={search_results.get('strawberry_annotation')}"
            ),
        }
        scenario_ok = bool(
            search_results.get("scenario_movie", {}).get("ok")
            and search_results.get("scenario_hotpot", {}).get("ok")
        )
        acceptance["acceptance3_scenario_recall"] = {
            "passed": scenario_ok,
            "detail": {
                "movie": search_results.get("scenario_movie"),
                "hotpot": search_results.get("scenario_hotpot"),
            },
        }
        identifier_ok = bool(
            search_results.get("identifier_order_dash", {}).get("ok")
            and search_results.get("identifier_order_plain", {}).get("ok")
            and search_results.get("identifier_game", {}).get("ok")
        )
        acceptance["acceptance4_identifier_recall"] = {
            "passed": identifier_ok,
            "detail": {
                "order_dash": search_results.get("identifier_order_dash"),
                "order_plain": search_results.get("identifier_order_plain"),
                "game": search_results.get("identifier_game"),
            },
        }
        history_code, history_body = _http_json(
            base_url, "GET", f"/api/history/{session_id}"
        )
        history_turns = (
            len(history_body.get("turns", []))
            if history_code == 200 and isinstance(history_body, dict)
            else 0
        )
        if history_turns != turns:
            note_failure(f"history 轮数 {history_turns} != {turns}")

        injection_curve = evaluate_injection_curve(
            [int(round_info["inject_tokens"]) for round_info in rounds],
            cap=SOAK_INJECT_TOKEN_CAP,
            window_start=31,
            growth_ratio_cap=SOAK_GROWTH_RATIO_CAP,
        )
        if not injection_curve["passed"]:
            note_failure(f"注入 token 曲线断言失败：{injection_curve}")
        summary_bounds = evaluate_summary_versions(
            summary_versions,
            max_tokens=cfg.summary_max_tokens,
            overlap_cap=SOAK_SUMMARY_OVERLAP_CAP,
            identical_max=SOAK_IDENTICAL_VERSION_MAX,
        )
        if not summary_bounds["passed"]:
            note_failure(f"摘要界断言失败：{summary_bounds['issues']}")
        total_cost = _summarize_usage(all_usage_entries)
        if any(
            "chat_main" not in round_info["usage"]["kinds"] for round_info in rounds
        ):
            note_failure("存在未采集到主聊天 usage（chat_main）的轮次")
    finally:
        _stop_backend(proc)
        try:
            log_handle.close()
        except OSError:
            pass
        if session_id:
            try:
                cleanup_results = await cleanup_soak_sessions(cfg, [session_id])
            except Exception as exc:  # noqa: BLE001
                cleanup_results = {
                    str(session_id): {"cleanup_error": 1},
                }
                note_failure(f"清理异常：{type(exc).__name__}")
        from app.db import connection

        try:
            async with connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT name, personality, style, relationship, deep_thinking "
                    "FROM persona WHERE id = 1"
                )
                row = await cur.fetchone()
                persona_after = tuple(row) if row is not None else None
        except Exception:  # noqa: BLE001 - 清理阶段只记状态
            persona_after = None
        persona_unchanged = persona_after == persona_before
        if not persona_unchanged:
            note_failure("persona 在 soak 期间发生变化")
        # 清除临时文件
        for temp_file in (usage_log_path, backend_log_path):
            try:
                temp_file.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            temp_dir.rmdir()
        except OSError:
            pass
        await close_pool()

    if "injection_curve" not in locals():
        injection_curve = evaluate_injection_curve(
            [int(round_info["inject_tokens"]) for round_info in rounds],
            cap=SOAK_INJECT_TOKEN_CAP,
            window_start=31,
            growth_ratio_cap=SOAK_GROWTH_RATIO_CAP,
        )
    if "summary_bounds" not in locals():
        summary_bounds = evaluate_summary_versions(
            summary_versions,
            max_tokens=cfg.summary_max_tokens,
            overlap_cap=SOAK_SUMMARY_OVERLAP_CAP,
            identical_max=SOAK_IDENTICAL_VERSION_MAX,
        )
    if "total_cost" not in locals():
        total_cost = _summarize_usage(all_usage_entries)
    cleanup_residue = sum(
        value for residue in cleanup_results.values() for value in residue.values()
    )
    if cleanup_residue:
        note_failure(f"清理残留非 0：{cleanup_results}")
    passed = (
        not failures
        and bool(injection_curve["passed"])
        and bool(summary_bounds["passed"])
        and bool(acceptance)
        and all(bool(payload.get("passed")) for payload in acceptance.values())
        and (
            kill_turn_index is None
            or bool(recovery and recovery.get("consistency", {}).get("passed"))
        )
        and cleanup_residue == 0
        and persona_unchanged
    )
    result: dict[str, Any] = {
        "run_id": run_id,
        "turns": turns,
        "kill_at": kill_turn_index,
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "key_turns": key_turns,
        "rounds": rounds,
        "injection_curve": injection_curve,
        "summary_versions": summary_versions,
        "summary_bounds": summary_bounds,
        "recovery": recovery,
        "acceptance": acceptance,
        "search_results": search_results if "search_results" in locals() else {},
        "cost": total_cost,
        "price": {
            "date": PRICE_DATE,
            "currency": CURRENCY,
            "note": PRICE_NOTE,
            "input_per_mtok": DEEPSEEK_PRICE_INPUT_PER_MTOK,
            "output_per_mtok": DEEPSEEK_PRICE_OUTPUT_PER_MTOK,
            "cache_hit_per_mtok": DEEPSEEK_PRICE_CACHE_HIT_PER_MTOK,
            "offpeak_multiplier": OFFPEAK_MULTIPLIER,
            "offpeak_window_beijing": "00:30-08:30",
        },
        "cleanup": cleanup_results,
        "persona_unchanged": persona_unchanged,
        "failures": failures,
        "passed": passed,
    }
    eval_metrics.EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_rel = f"data/eval/{run_id}-soak.json"
    result["raw_results_path"] = raw_rel
    (eval_metrics.REPO_ROOT / raw_rel).write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    # 精简快照内容避免 raw 过大
    for round_info in result["rounds"]:
        round_info.pop("section_chars", None)
    return result


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="T6.4 60 轮 soak 压测")
    parser.add_argument("--turns", type=int, default=60)
    parser.add_argument("--kill-at", type=int, default=30)
    args = parser.parse_args(argv)
    from app.event_loop import use_selector_event_loop

    use_selector_event_loop()
    try:
        result = asyncio.run(
            run_soak(args.turns, kill_at=args.kill_at if args.kill_at > 0 else None)
        )
    except Exception as exc:  # noqa: BLE001
        print(f"soak 运行失败：{type(exc).__name__}: {exc}")
        return 1
    print(format_soak_report(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
