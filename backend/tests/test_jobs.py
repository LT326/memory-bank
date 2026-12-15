"""jobs / pipeline 纯函数单测（全 mock，不打 PG / Milvus / 外网，CI 可跑）。"""

from __future__ import annotations

import asyncio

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
