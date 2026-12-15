"""记忆流水线：stage 幂等执行、事务边界、heartbeat 与 worker 串行队列（方案 §5.6 / §5.8）。

- 每轮四 stage：`embed / extract / resolve / fact_index`；跨轮任务：`summarize / reflect`。
- 事务边界：
  * `extract / resolve`：数据写入与 `mark_done` 同一 PostgreSQL 事务；
  * `embed / fact_index`：PG 写入先提交 → Milvus upsert → 单独事务标 done；
  * `summarize / reflect`：prepare_* 在事务外调 LLM，persist_* + mark_done 同事务。
- 心跳：每个 stage 开始/结束各更新一次 `heartbeat_at`，执行期间另由后台任务按
  `JOB_HEARTBEAT_INTERVAL_SEC` 用短连接刷新（§C V8）；worker 启动时重放
  `pending` 与心跳超时的 `running`。
- worker 用 `acquire_worker_lock()` 独占连接贯穿生命周期（风险 32），串行处理队列；
  常驻模式下连接异常会释放旧连接并退避重新取锁。
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from dataclasses import dataclass

from psycopg import AsyncConnection

from app import events
from app.clients import make_milvus_client, milvus_client_ctx
from app.config import get_settings
from app.db import acquire_worker_lock, connection, release_worker_lock, transaction
from app.embedding import embed_texts
from app.memory import jobs, profile, reflection, short_term
from app.text_norm import build_text_raw

logger = logging.getLogger(__name__)

POLL_INTERVAL_SEC = 0.5
CHUNK_MAX_CHARS = 800

# extract 与 resolve 之间没有候选持久化表：同进程正常路径走内存缓存；
# worker 重启/重放缓存缺失时回退为重新抽取（不丢事实，只多一次 LLM 调用）。
_candidate_cache: dict[int, list[profile.FactCandidate]] = {}
_changed_facts_cache: dict[int, list[int]] = {}
_turn_outcome_cache: dict[int, dict[str, int]] = {}


@dataclass(frozen=True)
class _TurnData:
    session_id: int
    turn_index: int
    created_at_epoch: int
    messages: tuple[tuple[str, str], ...]


async def _load_turn_data(conn: AsyncConnection, turn_id: int) -> _TurnData:
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT session_id, turn_index, "
            "FLOOR(EXTRACT(EPOCH FROM created_at))::BIGINT "
            "FROM turns WHERE id = %s",
            (turn_id,),
        )
        row = await cur.fetchone()
        if row is None:
            raise ValueError(f"turn {turn_id} 不存在")
        await cur.execute(
            "SELECT role, content FROM messages WHERE turn_id = %s ORDER BY id",
            (turn_id,),
        )
        messages = tuple((item[0], item[1]) for item in await cur.fetchall())
    return _TurnData(
        session_id=int(row[0]),
        turn_index=int(row[1]),
        created_at_epoch=int(row[2]),
        messages=messages,
    )


def _turn_text_for_extract(messages: tuple[tuple[str, str], ...]) -> str:
    user_parts = [content for role, content in messages if role == "user"]
    selected = user_parts or [content for _, content in messages]
    return "\n".join(selected).strip()


def _split_turn_chunks(text: str, max_chars: int = CHUNK_MAX_CHARS) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    chunks: list[str] = []
    current = ""
    for raw_line in stripped.splitlines():
        line = raw_line.rstrip()
        if not line:
            continue
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        while len(line) > max_chars:
            chunks.append(line[:max_chars])
            line = line[max_chars:]
        current = line
    if current:
        chunks.append(current)
    return chunks


async def _persist_chunks(
    conn: AsyncConnection,
    turn_id: int,
    turn: _TurnData,
    chunks: list[str],
) -> tuple[list[int], list[int]]:
    chunk_ids: list[int] = []
    async with transaction(conn), conn.cursor() as cur:
        for seq, text in enumerate(chunks):
            await cur.execute(
                "INSERT INTO chunks (turn_id, session_id, seq, text) "
                "VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (turn_id, seq) DO UPDATE SET text = EXCLUDED.text "
                "RETURNING id",
                (turn_id, turn.session_id, seq, text),
            )
            chunk_ids.append(int((await cur.fetchone())[0]))
        await cur.execute(
            "DELETE FROM chunks WHERE turn_id = %s AND seq >= %s RETURNING id",
            (turn_id, len(chunks)),
        )
        removed_ids = [int(row[0]) for row in await cur.fetchall()]
    return chunk_ids, removed_ids


async def _stage_embed(job: jobs.Job, conn: AsyncConnection) -> None:
    if job.turn_id is None:
        raise ValueError("turn embed 任务缺 turn_id")
    turn = await _load_turn_data(conn, job.turn_id)
    text = "\n".join(content for _, content in turn.messages)
    chunks = _split_turn_chunks(text)
    chunk_ids, removed_ids = await _persist_chunks(conn, job.turn_id, turn, chunks)

    cfg = get_settings()
    vectors = await embed_texts(chunks) if chunks else []
    with milvus_client_ctx(cfg, None, make_milvus_client) as client:
        existing_rows = client.query(
            collection_name=cfg.milvus_collection,
            filter=f"kind == 'chunk' and turn_id == {job.turn_id}",
            output_fields=["pk"],
            consistency_level="Strong",
        )
        existing_ids = {int(row["pk"]) for row in existing_rows}
        obsolete_ids = sorted((existing_ids | set(removed_ids)) - set(chunk_ids))
        if obsolete_ids:
            client.delete(cfg.milvus_collection, ids=obsolete_ids)
        if chunks:
            rows = [
                {
                    "pk": chunk_id,
                    "kind": "chunk",
                    "text": chunk_text,
                    "text_raw": build_text_raw(chunk_text),
                    "dense": vector,
                    "session_id": turn.session_id,
                    "turn_id": job.turn_id,
                    "created_at": turn.created_at_epoch,
                }
                for chunk_id, chunk_text, vector in zip(
                    chunk_ids, chunks, vectors, strict=True
                )
            ]
            client.upsert(cfg.milvus_collection, rows)
    async with transaction(conn):
        await jobs.mark_done(conn, job.id)
    logger.info(
        "stage embed job=%s turn=%s chunks=%d removed=%d obsolete=%d",
        job.id,
        job.turn_id,
        len(chunks),
        len(removed_ids),
        len(obsolete_ids),
    )


async def _stage_extract(job: jobs.Job, conn: AsyncConnection) -> None:
    if job.turn_id is None:
        raise ValueError("turn extract 任务缺 turn_id")
    turn = await _load_turn_data(conn, job.turn_id)
    text = _turn_text_for_extract(turn.messages)
    candidates = await profile.extract_facts(text, job.turn_id, raise_on_failure=True)
    _candidate_cache[job.turn_id] = candidates
    async with transaction(conn):
        await jobs.mark_done(conn, job.id)
    logger.info(
        "stage extract job=%s turn=%s candidates=%d",
        job.id,
        job.turn_id,
        len(candidates),
    )


async def _stage_resolve(job: jobs.Job, conn: AsyncConnection) -> None:
    if job.turn_id is None:
        raise ValueError("turn resolve 任务缺 turn_id")
    candidates = _candidate_cache.get(job.turn_id)
    if candidates is None:
        turn = await _load_turn_data(conn, job.turn_id)
        candidates = await profile.extract_facts(
            _turn_text_for_extract(turn.messages),
            job.turn_id,
            raise_on_failure=True,
        )
    prepared = await profile.prepare_resolve(candidates)
    async with transaction(conn):
        result = await profile.apply_resolve(conn, prepared)
        await jobs.mark_done(conn, job.id)
    _candidate_cache.pop(job.turn_id, None)
    _changed_facts_cache[job.turn_id] = result.changed_fact_ids
    _turn_outcome_cache[job.turn_id] = profile.action_counts(result)
    logger.info(
        "stage resolve job=%s turn=%s actions=%d changed_facts=%d",
        job.id,
        job.turn_id,
        len(result.actions),
        len(result.changed_fact_ids),
    )


async def _stage_fact_index(job: jobs.Job, conn: AsyncConnection) -> None:
    if job.turn_id is None:
        raise ValueError("turn fact_index 任务缺 turn_id")
    fact_ids = _changed_facts_cache.get(job.turn_id)
    if fact_ids is None:
        async with conn.cursor() as cur:
            await cur.execute("SELECT id FROM facts ORDER BY id")
            fact_ids = [int(row[0]) for row in await cur.fetchall()]
        logger.info(
            "stage fact_index job=%s 缓存缺失，回退全量重灌 facts=%d",
            job.id,
            len(fact_ids),
        )
    indexed = await profile.index_facts(fact_ids)
    async with transaction(conn):
        await jobs.mark_done(conn, job.id)
    _changed_facts_cache.pop(job.turn_id, None)
    logger.info(
        "stage fact_index job=%s turn=%s indexed=%d",
        job.id,
        job.turn_id,
        indexed,
    )


async def _run_turn_stage(job: jobs.Job, conn: AsyncConnection) -> None:
    if job.stage == "embed":
        await _stage_embed(job, conn)
    elif job.stage == "extract":
        await _stage_extract(job, conn)
    elif job.stage == "resolve":
        await _stage_resolve(job, conn)
    elif job.stage == "fact_index":
        await _stage_fact_index(job, conn)
    else:
        raise ValueError(f"未知 turn stage：{job.stage}")


async def _run_summarize_job(job: jobs.Job, conn: AsyncConnection) -> None:
    draft = await short_term.prepare_summary(job.session_id, range_end=job.range_end)
    if draft is None:
        async with transaction(conn):
            await jobs.mark_done(conn, job.id)
        logger.info("summarize job=%s 未达触发条件，标记 done", job.id)
        return
    async with transaction(conn):
        saved = await short_term.persist_summary(conn, draft)
        await jobs.mark_done(conn, job.id)
        if getattr(saved, "stale", False):
            # §C V51：prepare 期间发生 retract/supersede，新版本保持 stale 并补入队重算
            await jobs._enqueue_recompute_in_tx(
                conn,
                job.session_id,
                "summarize",
                int(saved.range_start),
                int(saved.range_end),
                trigger_turn_id=job.trigger_turn_id,
            )
    logger.info(
        "summarize job=%s session=%s version=%d",
        job.id,
        job.session_id,
        draft.version,
    )


async def _run_reflect_job(job: jobs.Job, conn: AsyncConnection) -> None:
    draft = await reflection.prepare_reflection(
        job.session_id,
        range_end=job.range_end,
    )
    if draft is None:
        async with transaction(conn):
            await jobs.mark_done(conn, job.id)
        logger.info("reflect job=%s 无可用轮次，标记 done", job.id)
        return
    async with transaction(conn):
        saved = await reflection.persist_reflection(conn, draft)
        await jobs.mark_done(conn, job.id)
        if getattr(saved, "stale", False):
            # §C V51：prepare 期间发生 retract/supersede，新版本保持 stale 并补入队重算
            await jobs._enqueue_recompute_in_tx(
                conn,
                job.session_id,
                "reflect",
                int(saved.range_start),
                int(saved.range_end),
                trigger_turn_id=job.trigger_turn_id,
            )
    logger.info(
        "reflect job=%s session=%s version=%d",
        job.id,
        job.session_id,
        draft.version,
    )


def _safe_error(exc: Exception) -> str:
    """只保留异常类型与首行摘要，避免把 DB DETAIL 里的用户事实原文写进日志/error。"""
    raw = str(exc).strip()
    first_line = raw.splitlines()[0] if raw else ""
    return f"{type(exc).__name__}: {first_line}"[:500]


async def _publish_memory_updated(
    session_id: int,
    turn_id: int | None,
    status: str,
    counts: dict[str, int] | None = None,
    *,
    conn: AsyncConnection | None = None,
) -> None:
    """发布 `memory_updated`（§C V55）；任何失败只记日志，不影响任务状态。"""
    counts = counts or {}
    try:

        async def _do_publish(use_conn: AsyncConnection) -> None:
            async with use_conn.cursor() as cur:
                await cur.execute(
                    "SELECT max(version) FROM summaries WHERE session_id = %s",
                    (session_id,),
                )
                row = await cur.fetchone()
                summary_version = (
                    int(row[0]) if row is not None and row[0] is not None else None
                )
                resolved_turn_id = turn_id
                if resolved_turn_id is None:
                    await cur.execute(
                        "SELECT id FROM turns WHERE session_id = %s "
                        "ORDER BY turn_index DESC LIMIT 1",
                        (session_id,),
                    )
                    turn_row = await cur.fetchone()
                    if turn_row is None:
                        return
                    resolved_turn_id = int(turn_row[0])
            payload = {
                "turn_id": int(resolved_turn_id),
                "status": status,
                "added": int(counts.get("added", 0)),
                "updated": int(counts.get("updated", 0)),
                "retracted": int(counts.get("retracted", 0)),
                "summary_version": summary_version,
            }
            events.publish("memory_updated", payload)

        if conn is not None:
            await _do_publish(conn)
        else:
            async with connection() as own_conn:
                await _do_publish(own_conn)
    except Exception as exc:  # noqa: BLE001 - 事件发布失败不能影响任务
        logger.warning(
            "memory_updated 发布失败 session=%s turn=%s: %s",
            session_id,
            turn_id,
            type(exc).__name__,
        )


async def _heartbeat_loop(job_id: int, interval_sec: int) -> None:
    delay = interval_sec if interval_sec > 0 else 30
    while True:
        await asyncio.sleep(delay)
        try:
            async with connection() as hb_conn:
                await jobs.touch_heartbeat(hb_conn, job_id)
        except Exception as exc:  # noqa: BLE001 - 心跳失败不能打死正在执行的 stage
            logger.warning(
                "pipeline 心跳更新失败 job=%s: %s", job_id, type(exc).__name__
            )


async def _execute_stage(job: jobs.Job, conn: AsyncConnection) -> None:
    await jobs.start_stage(conn, job)
    cfg = get_settings()
    heartbeat_task = asyncio.create_task(
        _heartbeat_loop(job.id, cfg.job_heartbeat_interval_sec)
    )
    try:
        if job.task_type == "turn":
            await _run_turn_stage(job, conn)
            if job.stage == "fact_index" and job.turn_id is not None:
                counts = _turn_outcome_cache.pop(job.turn_id, None) or {}
                await _publish_memory_updated(
                    job.session_id, job.turn_id, "done", counts, conn=conn
                )
        elif job.task_type == "summarize":
            await _run_summarize_job(job, conn)
            await _publish_memory_updated(
                job.session_id, job.trigger_turn_id, "done", {}, conn=conn
            )
        elif job.task_type == "reflect":
            await _run_reflect_job(job, conn)
            await _publish_memory_updated(
                job.session_id, job.trigger_turn_id, "done", {}, conn=conn
            )
        else:
            raise ValueError(f"未知 task_type：{job.task_type}")
    except Exception as exc:
        status = "partial" if "partial" in str(exc).lower() else "failed"
        error_text = _safe_error(exc)
        try:
            await jobs.mark_failed(
                conn,
                job.id,
                status=status,
                error=error_text,
            )
        except Exception as mark_exc:  # noqa: BLE001 - 标记失败本身失败也不能掩盖原异常
            logger.warning(
                "pipeline 标记失败状态出错 job=%s: %s",
                job.id,
                type(mark_exc).__name__,
            )
        logger.warning(
            "pipeline job=%s task=%s stage=%s 失败 status=%s: %s",
            job.id,
            job.task_type,
            job.stage,
            status,
            error_text,
        )
        if job.task_type == "turn" and job.turn_id is not None:
            counts = _turn_outcome_cache.pop(job.turn_id, None) or {}
            await _publish_memory_updated(
                job.session_id, job.turn_id, status, counts, conn=conn
            )
        elif job.task_type in ("summarize", "reflect"):
            await _publish_memory_updated(
                job.session_id, job.trigger_turn_id, status, {}, conn=conn
            )
        raise
    finally:
        heartbeat_task.cancel()
        with suppress(asyncio.CancelledError):
            await heartbeat_task


async def run_stage(job: jobs.Job, conn: AsyncConnection | None = None) -> None:
    """执行一条任务并落 done/failed/partial；失败会重新抛出由 worker 决定继续。"""
    if conn is not None:
        await _execute_stage(job, conn)
        return
    async with connection() as own_conn:
        await _execute_stage(job, own_conn)


async def _worker_loop(worker_conn: AsyncConnection, *, drain: bool) -> None:
    cfg = get_settings()
    requeued = await jobs.recover_stale_running(
        worker_conn, cfg.job_heartbeat_timeout_sec
    )
    if requeued:
        logger.info("pipeline 启动重放心跳超时 running：%d 条", requeued)
    while True:
        job = await jobs.claim_next_job(worker_conn)
        if job is None:
            if drain:
                break
            await asyncio.sleep(POLL_INTERVAL_SEC)
            await jobs.recover_stale_running(worker_conn, cfg.job_heartbeat_timeout_sec)
            continue
        try:
            await run_stage(job, conn=worker_conn)
        except Exception as exc:  # noqa: BLE001 - 单条失败不能打死常驻 worker
            logger.warning(
                "pipeline job=%s 失败后 worker 继续：%s",
                job.id,
                type(exc).__name__,
            )


async def run_worker(*, drain: bool = False) -> None:
    """串行 worker：独占 advisory lock 贯穿生命周期；`drain=True` 处理完队列即退出。

    默认 `drain=False` 为常驻循环（应用 lifespan 后台任务）；启动时先重放 pending 与
    心跳停滞超时的 running（§5.6）。第二个 worker 拿不到锁直接退出；常驻模式下
    PG 连接异常会释放旧连接并按退避重新取锁。
    """
    while True:
        try:
            worker_conn = await acquire_worker_lock(jobs.WORKER_LOCK_KEY)
        except RuntimeError as exc:
            if drain and "连接池已关闭" in str(exc):
                raise
            logger.warning("pipeline worker 退出：%s", exc)
            return
        except Exception as exc:
            logger.warning("pipeline acquire lock 异常：%s", type(exc).__name__)
            if drain:
                raise
            await asyncio.sleep(2.0)
            continue
        try:
            await _worker_loop(worker_conn, drain=drain)
            return
        except Exception as exc:
            logger.warning("pipeline worker 循环异常：%s", _safe_error(exc))
            if drain:
                raise
        finally:
            try:
                await release_worker_lock(worker_conn)
            except Exception as rel_exc:  # noqa: BLE001 - 退出清理失败只记录
                logger.warning("pipeline release lock 失败：%s", type(rel_exc).__name__)
        await asyncio.sleep(2.0)
