"""jobs / pipeline 纯函数单测（全 mock，不打 PG / Milvus / 外网，CI 可跑）。"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from app.memory import jobs, pipeline


def test_split_turn_chunks_keeps_short_turn_single_chunk():
    assert pipeline._split_turn_chunks("我喜欢香蕉\n好的") == ["我喜欢香蕉\n好的"]
    assert pipeline._split_turn_chunks("   ") == []


def test_split_turn_chunks_splits_long_turn_without_loss():
    text = "行" * 10 + "\n" + "测" * 15
    chunks = pipeline._split_turn_chunks(text, max_chars=12)
    assert len(chunks) == 3
    assert "".join(chunks) == ("行" * 10 + "测" * 15)
    assert all(len(chunk) <= 12 for chunk in chunks)


def test_turn_text_for_extract_prefers_user_messages():
    messages = (("user", "我喜欢香蕉"), ("assistant", "好的"))
    assert pipeline._turn_text_for_extract(messages) == "我喜欢香蕉"
    assert pipeline._turn_text_for_extract((("assistant", "仅助手"),)) == "仅助手"


def test_job_from_row_maps_all_fields():
    row = (
        1,
        "turn",
        2,
        3,
        "embed",
        None,
        None,
        None,
        "pending",
        0,
        None,
        None,
    )
    job = jobs._job_from_row(row)
    assert job == jobs.Job(
        id=1,
        task_type="turn",
        session_id=2,
        turn_id=3,
        stage="embed",
        status="pending",
    )


def test_run_worker_exits_when_lock_busy(monkeypatch):
    called = {"claim": 0}

    async def busy_acquire(key: int):
        raise RuntimeError(f"lock {key} busy")

    async def fail_claim(conn):
        called["claim"] += 1

    monkeypatch.setattr(pipeline, "acquire_worker_lock", busy_acquire)
    monkeypatch.setattr(jobs, "claim_next_job", fail_claim)
    monkeypatch.setattr(
        pipeline,
        "get_settings",
        lambda: SimpleNamespace(
            job_heartbeat_timeout_sec=120,
            job_heartbeat_interval_sec=30,
        ),
    )
    asyncio.run(pipeline.run_worker(drain=True))
    assert called["claim"] == 0


def test_job_status_set_fixed():
    assert jobs.JOB_STATUSES == ("pending", "running", "done", "failed", "partial")
    assert jobs.TURN_STAGES == ("embed", "extract", "resolve", "fact_index")
    assert jobs.CROSS_TURN_TASKS == ("summarize", "reflect")


def test_run_stage_marks_partial_on_partial_error(monkeypatch):
    executed: list[tuple] = []

    class FakeCursor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def execute(self, sql, params=None):
            executed.append((sql, params))

    class FakeConn:
        def cursor(self):
            return FakeCursor()

    async def fail_turn_stage(job, conn):
        raise RuntimeError("summarize partial: length")

    monkeypatch.setattr(pipeline, "_run_turn_stage", fail_turn_stage)
    monkeypatch.setattr(
        pipeline,
        "get_settings",
        lambda: SimpleNamespace(job_heartbeat_interval_sec=30),
    )
    job = jobs.Job(
        id=5,
        task_type="turn",
        session_id=1,
        turn_id=2,
        stage="resolve",
        status="running",
    )
    with pytest.raises(RuntimeError):
        asyncio.run(pipeline.run_stage(job, conn=FakeConn()))
    status_params = [params for sql, params in executed if "status = %s" in sql]
    assert status_params and status_params[0][0] == "partial"
    assert status_params[0][2] == 5


def test_run_summarize_job_passes_range_and_persists_with_done(monkeypatch):
    seen: dict = {}

    @asynccontextmanager
    async def fake_transaction(conn):
        yield conn

    async def fake_prepare(session_id: int, *, force: bool = False, range_end=None):
        seen.update(session_id=session_id, force=force, range_end=range_end)
        return SimpleNamespace(version=2)

    async def fake_persist(conn, draft):
        seen["persisted_version"] = draft.version

    async def fake_mark_done(conn, job_id):
        seen["done_job"] = job_id

    monkeypatch.setattr(pipeline.short_term, "prepare_summary", fake_prepare)
    monkeypatch.setattr(pipeline.short_term, "persist_summary", fake_persist)
    monkeypatch.setattr(pipeline.jobs, "mark_done", fake_mark_done)
    monkeypatch.setattr(pipeline, "transaction", fake_transaction)
    job = jobs.Job(
        id=11,
        task_type="summarize",
        session_id=3,
        range_start=1,
        range_end=8,
    )
    asyncio.run(pipeline._run_summarize_job(job, object()))
    assert seen["session_id"] == 3
    assert seen["range_end"] == 8
    assert seen["persisted_version"] == 2
    assert seen["done_job"] == 11


def test_run_reflect_job_does_not_force_full_recompute(monkeypatch):
    seen: dict = {}

    @asynccontextmanager
    async def fake_transaction(conn):
        yield conn

    async def fake_prepare(
        session_id: int,
        *,
        force: bool = False,
        range_end: int | None = None,
    ):
        seen.update(session_id=session_id, force=force, range_end=range_end)
        return SimpleNamespace(version=2)

    async def fake_persist(conn, draft):
        seen["persisted_version"] = draft.version

    async def fake_mark_done(conn, job_id):
        seen["done_job"] = job_id

    monkeypatch.setattr(pipeline.reflection, "prepare_reflection", fake_prepare)
    monkeypatch.setattr(pipeline.reflection, "persist_reflection", fake_persist)
    monkeypatch.setattr(pipeline.jobs, "mark_done", fake_mark_done)
    monkeypatch.setattr(pipeline, "transaction", fake_transaction)
    job = jobs.Job(
        id=12,
        task_type="reflect",
        session_id=4,
        range_start=1,
        range_end=20,
    )
    asyncio.run(pipeline._run_reflect_job(job, object()))
    assert seen["session_id"] == 4
    assert seen["force"] is False
    assert seen["range_end"] == 20
    assert seen["persisted_version"] == 2
    assert seen["done_job"] == 12


def test_enqueue_recompute_validates_args_without_db():
    with pytest.raises(ValueError):
        asyncio.run(jobs.enqueue_recompute(1, "bogus", 1, 10))
    with pytest.raises(ValueError):
        asyncio.run(jobs.enqueue_recompute(1, "summarize", 10, 1))


def test_stale_annotation_shared_with_chunk_annotation():
    from app.memory import episodic

    assert jobs.STALE_ANNOTATION == episodic.CHUNK_ANNOTATION


class _PropCursor:
    def __init__(self, conn) -> None:
        self.conn = conn

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, sql, params=None):
        self.conn.statements.append((sql, params))
        if sql.startswith("SELECT f.status"):
            self.conn.last_one = self.conn.fact_row
        elif sql.startswith("UPDATE summaries"):
            self.conn.last_rows = self.conn.summary_rows
        elif sql.startswith("UPDATE reflections"):
            self.conn.last_rows = self.conn.reflection_rows
        else:
            self.conn.last_rows = []

    async def fetchone(self):
        return self.conn.last_one

    async def fetchall(self):
        return list(self.conn.last_rows)


class _PropConn:
    def __init__(self, fact_row, summary_rows=(), reflection_rows=()) -> None:
        self.fact_row = fact_row
        self.summary_rows = list(summary_rows)
        self.reflection_rows = list(reflection_rows)
        self.statements: list[tuple] = []
        self.last_one = None
        self.last_rows: list = []

    def cursor(self):
        return _PropCursor(self)


def test_propagate_stale_in_tx_marks_and_enqueues_latest_version():
    conn = _PropConn(
        ("retracted", 42, 7, 6),
        summary_rows=[(1, 1, 10), (2, 1, 20)],
        reflection_rows=[(1, 1, 10)],
    )
    affected = asyncio.run(jobs.propagate_stale_in_tx(conn, 99))
    assert affected == 3
    updates = [(s, p) for s, p in conn.statements if s.startswith("UPDATE ")]
    assert len(updates) == 2
    inserts = [p for s, p in conn.statements if s.startswith("INSERT INTO memory_jobs")]
    assert inserts == [
        ("summarize", 7, 1, 20, 42),
        ("reflect", 7, 1, 10, 42),
    ]


def test_propagate_stale_in_tx_ignores_active_fact():
    conn = _PropConn(("active", 42, 7, 6))
    assert asyncio.run(jobs.propagate_stale_in_tx(conn, 99)) == 0
    assert len(conn.statements) == 1
