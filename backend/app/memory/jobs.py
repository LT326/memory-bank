"""异步记忆流水线的队列与状态机（方案 §5.6 / §C V8、V24、V28）。

状态集合：`pending / running / done / failed / partial`。
- turn 任务按 `(turn_id, stage)` 唯一；跨轮 `summarize / reflect` 按
  `(task_type, session_id, range_start, range_end)` 唯一（§C V24）。
- 普通入队（`enqueue_turn_jobs` / `enqueue_cross_turn_job`）重复入队不新增行，
  只把 `failed / partial` 旧行复位为 `pending` 以便重放；`enqueue_recompute`
  用于 stale 重算，会把非 `running` 的旧行（含 `done`）复位 `pending`。
- 心跳由每个 stage 开始与结束各更新一次，执行期间由 pipeline 后台任务按
  `JOB_HEARTBEAT_INTERVAL_SEC` 刷新（§C V8）；`running` 心跳停滞超过
  `JOB_HEARTBEAT_TIMEOUT_SEC` 时由 `recover_stale_running()` 重置为 `pending` 重放。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from psycopg import AsyncConnection

from app.config import get_settings
from app.db import connection, transaction
from app.memory.episodic import CHUNK_ANNOTATION

logger = logging.getLogger(__name__)

# §5.8 三层（chunk / summary / reflection）共用的失效标注文案
STALE_ANNOTATION = CHUNK_ANNOTATION

TURN_STAGES: tuple[str, ...] = ("embed", "extract", "resolve", "fact_index")
CROSS_TURN_TASKS: tuple[str, ...] = ("summarize", "reflect")
JOB_STATUSES: tuple[str, ...] = ("pending", "running", "done", "failed", "partial")
WORKER_LOCK_KEY = 20261213

_JOB_COLUMNS = (
    "id, task_type, session_id, turn_id, stage, range_start, range_end, "
    "trigger_turn_id, status, attempts, error, heartbeat_at"
)


@dataclass(frozen=True)
class Job:
    id: int
    task_type: str
    session_id: int
    turn_id: int | None = None
    stage: str | None = None
    range_start: int | None = None
    range_end: int | None = None
    trigger_turn_id: int | None = None
    status: str = "pending"
    attempts: int = 0
    error: str | None = None
    heartbeat_at: datetime | None = None


def _job_from_row(row: tuple) -> Job:
    return Job(
        id=int(row[0]),
        task_type=row[1],
        session_id=int(row[2]),
        turn_id=int(row[3]) if row[3] is not None else None,
        stage=row[4],
        range_start=int(row[5]) if row[5] is not None else None,
        range_end=int(row[6]) if row[6] is not None else None,
        trigger_turn_id=int(row[7]) if row[7] is not None else None,
        status=row[8],
        attempts=int(row[9]),
        error=row[10],
        heartbeat_at=row[11],
    )


async def enqueue_turn_jobs(turn_id: int) -> None:
    """为一轮入队四个 stage；重复入队幂等（失败/partial 旧行复位为 pending）。"""
    async with connection() as conn, transaction(conn), conn.cursor() as cur:
        await cur.execute(
            "SELECT session_id FROM turns WHERE id = %s",
            (turn_id,),
        )
        row = await cur.fetchone()
        if row is None:
            raise ValueError(f"turn {turn_id} 不存在")
        session_id = int(row[0])
        for stage in TURN_STAGES:
            await cur.execute(
                "INSERT INTO memory_jobs (task_type, session_id, turn_id, "
                "stage, status) VALUES ('turn', %s, %s, %s, 'pending') "
                "ON CONFLICT (turn_id, stage) WHERE task_type = 'turn' "
                "DO UPDATE SET status = 'pending', error = NULL, "
                "updated_at = now() "
                "WHERE memory_jobs.status IN ('failed', 'partial')",
                (session_id, turn_id, stage),
            )
        # 上游 stage 需要重放时，已 done 的下游 stage 也必须重放（否则新 facts 永不入索引）
        await cur.execute(
            "UPDATE memory_jobs SET status = 'pending', error = NULL, "
            "updated_at = now() "
            "WHERE task_type = 'turn' AND turn_id = %s AND status = 'done' "
            "AND array_position(ARRAY['embed', 'extract', 'resolve', "
            "'fact_index']::text[], stage) > COALESCE(("
            "SELECT MIN(array_position(ARRAY['embed', 'extract', 'resolve', "
            "'fact_index']::text[], stage)) FROM memory_jobs "
            "WHERE task_type = 'turn' AND turn_id = %s "
            "AND status IN ('pending', 'failed', 'partial')), 999)",
            (turn_id, turn_id),
        )


async def enqueue_cross_turn_job(
    task_type: str,
    session_id: int,
    range_start: int,
    range_end: int,
    trigger_turn_id: int | None = None,
) -> None:
    """跨轮任务入队（summarize / reflect）；按 V24 复合键幂等。"""
    if task_type not in CROSS_TURN_TASKS:
        raise ValueError(f"未知跨轮 task_type：{task_type}")
    if range_start < 1 or range_start > range_end:
        raise ValueError("range 必须满足 1 <= range_start <= range_end")
    async with connection() as conn, transaction(conn), conn.cursor() as cur:
        await cur.execute(
            "INSERT INTO memory_jobs (task_type, session_id, range_start, "
            "range_end, trigger_turn_id, status) "
            "VALUES (%s, %s, %s, %s, %s, 'pending') "
            "ON CONFLICT (task_type, session_id, range_start, range_end) "
            "WHERE task_type <> 'turn' "
            "DO UPDATE SET status = 'pending', error = NULL, "
            "trigger_turn_id = COALESCE(EXCLUDED.trigger_turn_id, "
            "memory_jobs.trigger_turn_id), updated_at = now() "
            "WHERE memory_jobs.status IN ('failed', 'partial')",
            (task_type, session_id, range_start, range_end, trigger_turn_id),
        )


@dataclass(frozen=True)
class DueCrossTurnJobs:
    summarize: tuple[int, int] | None = None
    reflect: tuple[int, int] | None = None


def _plan_due_cross_turn_jobs(
    *,
    max_turn_index: int | None,
    first_turn: int | None,
    latest_summary_start: int | None,
    latest_summary_end: int | None,
    new_overflow_turns: int,
    latest_reflection_end: int | None,
    window_turns: int,
    batch_turns: int,
    reflection_every: int,
) -> DueCrossTurnJobs:
    """纯规划：镜像 `_plan_summary` / `_plan_reflection` 的触发口径，算出到期且幂等的 range。"""
    if max_turn_index is None or first_turn is None:
        return DueCrossTurnJobs()
    summarize: tuple[int, int] | None = None
    overflow_end = max_turn_index - window_turns
    if overflow_end >= 1:
        if latest_summary_end is not None:
            last_end = latest_summary_end
            start = (
                latest_summary_start if latest_summary_start is not None else first_turn
            )
        else:
            last_end = 0
            start = first_turn
        if (
            new_overflow_turns >= batch_turns
            and overflow_end > last_end
            and start <= overflow_end
        ):
            summarize = (start, overflow_end)

    reflect: tuple[int, int] | None = None
    if reflection_every >= 1:
        boundary = (max_turn_index // reflection_every) * reflection_every
        if (
            boundary >= reflection_every
            and boundary >= first_turn
            and (latest_reflection_end is None or latest_reflection_end < boundary)
        ):
            reflect = (first_turn, boundary)
    return DueCrossTurnJobs(summarize=summarize, reflect=reflect)


async def enqueue_due_cross_turn_jobs(
    session_id: int, trigger_turn_id: int | None = None
) -> int:
    """聊天每轮成功后调用：到期才入队 summarize / reflect，未到期不写 job 行（§C V56）。"""
    cfg = get_settings()
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT max(turn_index), min(turn_index) FROM turns WHERE session_id = %s",
            (session_id,),
        )
        bounds = await cur.fetchone()
        if bounds is None or bounds[0] is None:
            return 0
        max_turn_index = int(bounds[0])
        first_turn = int(bounds[1])

        await cur.execute(
            "SELECT range_start, range_end FROM summaries WHERE session_id = %s "
            "ORDER BY version DESC LIMIT 1",
            (session_id,),
        )
        summary_row = await cur.fetchone()
        latest_summary_start = int(summary_row[0]) if summary_row is not None else None
        latest_summary_end = int(summary_row[1]) if summary_row is not None else None

        await cur.execute(
            "SELECT range_end FROM reflections WHERE session_id = %s "
            "ORDER BY version DESC LIMIT 1",
            (session_id,),
        )
        reflection_row = await cur.fetchone()
        latest_reflection_end = (
            int(reflection_row[0]) if reflection_row is not None else None
        )

        overflow_end = max_turn_index - cfg.short_term_window_turns
        new_overflow_turns = 0
        if overflow_end >= 1:
            last_end = latest_summary_end if latest_summary_end is not None else 0
            await cur.execute(
                "SELECT count(*) FROM turns WHERE session_id = %s "
                "AND turn_index > %s AND turn_index <= %s",
                (session_id, last_end, overflow_end),
            )
            new_overflow_turns = int((await cur.fetchone())[0])

    plan = _plan_due_cross_turn_jobs(
        max_turn_index=max_turn_index,
        first_turn=first_turn,
        latest_summary_start=latest_summary_start,
        latest_summary_end=latest_summary_end,
        new_overflow_turns=new_overflow_turns,
        latest_reflection_end=latest_reflection_end,
        window_turns=cfg.short_term_window_turns,
        batch_turns=cfg.summary_batch_turns,
        reflection_every=cfg.reflection_every_turns,
    )
    due = 0
    if plan.summarize is not None:
        await enqueue_cross_turn_job(
            "summarize",
            session_id,
            plan.summarize[0],
            plan.summarize[1],
            trigger_turn_id=trigger_turn_id,
        )
        due += 1
    if plan.reflect is not None:
        await enqueue_cross_turn_job(
            "reflect",
            session_id,
            plan.reflect[0],
            plan.reflect[1],
            trigger_turn_id=trigger_turn_id,
        )
        due += 1
    if due:
        logger.info(
            "enqueue due cross-turn session=%s trigger_turn=%s due=%d",
            session_id,
            trigger_turn_id,
            due,
        )
    return due


async def _enqueue_recompute_in_tx(
    conn: AsyncConnection,
    session_id: int,
    task_type: str,
    range_start: int,
    range_end: int,
    trigger_turn_id: int | None = None,
) -> None:
    if task_type not in CROSS_TURN_TASKS:
        raise ValueError(f"未知跨轮 task_type：{task_type}")
    if range_start < 1 or range_start > range_end:
        raise ValueError("range 必须满足 1 <= range_start <= range_end")
    async with conn.cursor() as cur:
        await cur.execute(
            "INSERT INTO memory_jobs (task_type, session_id, range_start, "
            "range_end, trigger_turn_id, status) "
            "VALUES (%s, %s, %s, %s, %s, 'pending') "
            "ON CONFLICT (task_type, session_id, range_start, range_end) "
            "WHERE task_type <> 'turn' "
            "DO UPDATE SET status = 'pending', error = NULL, "
            "trigger_turn_id = COALESCE(EXCLUDED.trigger_turn_id, "
            "memory_jobs.trigger_turn_id), updated_at = now() "
            "WHERE memory_jobs.status <> 'running'",
            (task_type, session_id, range_start, range_end, trigger_turn_id),
        )


async def enqueue_recompute(
    session_id: int,
    task_type: str,
    range_start: int,
    range_end: int,
    trigger_turn_id: int | None = None,
) -> None:
    """stale 重算入队：按 V24 键幂等；已 done/failed/partial 的旧行复位为 pending。"""
    if task_type not in CROSS_TURN_TASKS:
        raise ValueError(f"未知跨轮 task_type：{task_type}")
    if range_start < 1 or range_start > range_end:
        raise ValueError("range 必须满足 1 <= range_start <= range_end")
    async with connection() as conn, transaction(conn):
        await _enqueue_recompute_in_tx(
            conn,
            session_id,
            task_type,
            range_start,
            range_end,
            trigger_turn_id=trigger_turn_id,
        )


async def propagate_stale_in_tx(conn: AsyncConnection, fact_id: int) -> int:
    """在调用方事务内传播失效：标记覆盖该 turn 的 summary/reflection 为 stale。

    仅对 `retracted` / `superseded` fact 生效；返回被标记的派生视图行数。
    每张表只对覆盖该 turn 的最新版本入队重算（同一事务内写 memory_jobs）。
    """
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT f.status, f.evidence_turn_id, t.session_id, t.turn_index "
            "FROM facts f JOIN turns t ON t.id = f.evidence_turn_id "
            "WHERE f.id = %s",
            (fact_id,),
        )
        row = await cur.fetchone()
    if row is None:
        logger.warning("propagate_stale fact=%s 不存在", fact_id)
        return 0
    status, evidence_turn_id, session_id, turn_index = row
    if status not in ("retracted", "superseded"):
        return 0
    affected = 0
    for table, task_type in (
        ("summaries", "summarize"),
        ("reflections", "reflect"),
    ):
        async with conn.cursor() as cur:
            await cur.execute(
                f"UPDATE {table} SET stale = true, stale_reason = %s "
                "WHERE session_id = %s AND range_start <= %s AND range_end >= %s "
                "RETURNING version, range_start, range_end",
                (fact_id, session_id, turn_index, turn_index),
            )
            rows = list(await cur.fetchall())
        affected += len(rows)
        if rows:
            latest = max(rows, key=lambda item: int(item[0]))
            await _enqueue_recompute_in_tx(
                conn,
                int(session_id),
                task_type,
                int(latest[1]),
                int(latest[2]),
                trigger_turn_id=int(evidence_turn_id),
            )
    if affected:
        logger.info(
            "stale propagated fact=%s session=%s turn_index=%s affected=%d",
            fact_id,
            session_id,
            turn_index,
            affected,
        )
    return affected


async def propagate_stale(fact_id: int) -> int:
    """facts 被 retract/supersede 后标记覆盖该 turn 的 summary/reflection 并幂等入队重算。"""
    async with connection() as conn, transaction(conn):
        return await propagate_stale_in_tx(conn, fact_id)


async def get_job(job_id: int, conn: AsyncConnection | None = None) -> Job | None:
    """按 id 取任务（测试 / 诊断 / 只读接口用）。"""
    if conn is not None:
        return await _get_job(conn, job_id)
    async with connection() as own_conn:
        return await _get_job(own_conn, job_id)


async def _get_job(conn: AsyncConnection, job_id: int) -> Job | None:
    async with conn.cursor() as cur:
        await cur.execute(
            f"SELECT {_JOB_COLUMNS} FROM memory_jobs WHERE id = %s",
            (job_id,),
        )
        row = await cur.fetchone()
    return _job_from_row(row) if row is not None else None


async def recover_stale_running(conn: AsyncConnection, timeout_sec: int) -> int:
    """把心跳停滞超过 `timeout_sec` 的 running 重置为 pending，返回条数。"""
    async with conn.cursor() as cur:
        await cur.execute(
            "UPDATE memory_jobs SET status = 'pending', "
            "error = 'heartbeat timeout: requeued', updated_at = now() "
            "WHERE status = 'running' "
            "AND COALESCE(heartbeat_at, updated_at) < now() - "
            "(%s * interval '1 second') RETURNING id",
            (timeout_sec,),
        )
        rows = await cur.fetchall()
    if rows:
        logger.warning("pipeline 重放心跳超时任务 %d 条", len(rows))
    return len(rows)


async def claim_next_job(conn: AsyncConnection) -> Job | None:
    """原子领取最早的一条 pending：置 running、attempts+1、写心跳。

    turn 任务按 `embed → extract → resolve → fact_index` 顺序推进：同一 turn 存在
    更早 stage 尚未 `done` 时，该 stage 不会被领取（避免上游失败/崩溃重放期间
    下游 fact_index 抢先 done 导致漏索引）。
    """
    async with conn.cursor() as cur:
        await cur.execute(
            "UPDATE memory_jobs SET status = 'running', attempts = attempts + 1, "
            "heartbeat_at = now(), updated_at = now(), error = NULL "
            "WHERE id = ("
            "SELECT j.id FROM memory_jobs j WHERE j.status = 'pending' AND ("
            "j.task_type <> 'turn' OR NOT EXISTS ("
            "SELECT 1 FROM memory_jobs p WHERE p.task_type = 'turn' "
            "AND p.turn_id = j.turn_id AND p.id <> j.id "
            "AND array_position(ARRAY['embed', 'extract', 'resolve', "
            "'fact_index']::text[], p.stage) < array_position("
            "ARRAY['embed', 'extract', 'resolve', 'fact_index']::text[], "
            "j.stage) AND p.status <> 'done')) "
            "ORDER BY j.id LIMIT 1 FOR UPDATE SKIP LOCKED) "
            f"RETURNING {_JOB_COLUMNS}"
        )
        row = await cur.fetchone()
    return _job_from_row(row) if row is not None else None


async def start_stage(conn: AsyncConnection, job: Job) -> None:
    """stage 开始：已在 running 只刷新心跳；直接调用 pending/failed 则转 running。"""
    async with conn.cursor() as cur:
        if job.status == "running":
            await cur.execute(
                "UPDATE memory_jobs SET heartbeat_at = now(), updated_at = now() "
                "WHERE id = %s",
                (job.id,),
            )
        else:
            await cur.execute(
                "UPDATE memory_jobs SET status = 'running', attempts = attempts + 1, "
                "heartbeat_at = now(), updated_at = now(), error = NULL "
                "WHERE id = %s",
                (job.id,),
            )


async def touch_heartbeat(conn: AsyncConnection, job_id: int) -> None:
    async with conn.cursor() as cur:
        await cur.execute(
            "UPDATE memory_jobs SET heartbeat_at = now(), updated_at = now() "
            "WHERE id = %s",
            (job_id,),
        )


async def mark_done(conn: AsyncConnection, job_id: int) -> None:
    async with conn.cursor() as cur:
        await cur.execute(
            "UPDATE memory_jobs SET status = 'done', error = NULL, "
            "heartbeat_at = now(), updated_at = now() WHERE id = %s",
            (job_id,),
        )


async def mark_failed(
    conn: AsyncConnection,
    job_id: int,
    *,
    status: str = "failed",
    error: str,
) -> None:
    if status not in ("failed", "partial"):
        raise ValueError(f"非法失败状态：{status}")
    clipped = error if len(error) <= 2000 else error[:2000]
    async with conn.cursor() as cur:
        await cur.execute(
            "UPDATE memory_jobs SET status = %s, error = %s, "
            "heartbeat_at = now(), updated_at = now() WHERE id = %s",
            (status, clipped, job_id),
        )
