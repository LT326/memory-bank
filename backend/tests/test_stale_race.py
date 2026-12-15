"""V51 并发加固单测：persist 复查 stale + pipeline 同事务补入队（全 mock，CI 可跑）。"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from app.memory import jobs, pipeline, reflection, short_term


class _PersistCursor:
    def __init__(self, conn: _PersistConn) -> None:
        self.conn = conn

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, sql, params=None):
        self.conn.statements.append((sql, params))
        if sql.startswith("SELECT version, stale, stale_reason"):
            self.conn.last_one = self.conn.previous
        elif sql.startswith(("INSERT INTO summaries", "INSERT INTO reflections")):
            self.conn.last_one = (1, bool(params[-2]), params[-1])

    async def fetchone(self):
        return self.conn.last_one


class _PersistConn:
    def __init__(self, previous: tuple | None) -> None:
        self.previous = previous
        self.last_one = None
        self.statements: list[tuple] = []

    def cursor(self):
        return _PersistCursor(self)


def _patch_transaction(module, monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def fake_transaction(conn):
        yield conn

    monkeypatch.setattr(module, "transaction", fake_transaction)


def test_persist_summary_keeps_stale_when_retract_during_prepare(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_transaction(short_term, monkeypatch)
    conn = _PersistConn((1, True, 42))
    draft = short_term.SummaryDraft(
        session_id=1,
        version=2,
        range_start=1,
        range_end=5,
        topic="t",
        open_items="o",
        tone="x",
        full_refresh=False,
        observed_latest_stale=False,
        observed_stale_reason=None,
    )
    saved = asyncio.run(short_term.persist_summary(conn, draft))
    assert saved.stale is True
    assert saved.stale_reason == 42
    clears = [
        sql for sql, _ in conn.statements if "UPDATE summaries SET stale = false" in sql
    ]
    assert clears == []


def test_persist_summary_remediation_clears_stale_after_forced_refresh(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_transaction(short_term, monkeypatch)
    conn = _PersistConn((2, True, 42))
    draft = short_term.SummaryDraft(
        session_id=1,
        version=3,
        range_start=1,
        range_end=5,
        topic="t",
        open_items="o",
        tone="x",
        full_refresh=True,
        observed_latest_stale=True,
        observed_stale_reason=42,
    )
    saved = asyncio.run(short_term.persist_summary(conn, draft))
    assert saved.stale is False
    assert saved.stale_reason is None
    clears = [
        sql for sql, _ in conn.statements if "UPDATE summaries SET stale = false" in sql
    ]
    assert len(clears) == 1


def test_persist_summary_detects_changed_stale_reason(monkeypatch: pytest.MonkeyPatch):
    _patch_transaction(short_term, monkeypatch)
    conn = _PersistConn((2, True, 99))
    draft = short_term.SummaryDraft(
        session_id=1,
        version=3,
        range_start=1,
        range_end=5,
        topic="t",
        open_items="o",
        tone="x",
        full_refresh=True,
        observed_latest_stale=True,
        observed_stale_reason=42,
    )
    saved = asyncio.run(short_term.persist_summary(conn, draft))
    assert saved.stale is True
    assert saved.stale_reason == 99
    assert not any(
        "UPDATE summaries SET stale = false" in sql for sql, _ in conn.statements
    )


def test_persist_reflection_keeps_stale_when_retract_during_prepare(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_transaction(reflection, monkeypatch)
    conn = _PersistConn((1, True, 7))
    draft = reflection.ReflectionDraft(
        session_id=1,
        version=2,
        range_start=1,
        range_end=10,
        content="画像",
        full_recompute=False,
        observed_latest_stale=False,
        observed_stale_reason=None,
    )
    saved = asyncio.run(reflection.persist_reflection(conn, draft))
    assert saved.stale is True
    assert saved.stale_reason == 7
    assert not any(
        "UPDATE reflections SET stale = false" in sql for sql, _ in conn.statements
    )


def test_persist_reflection_remediation_clears_stale(monkeypatch: pytest.MonkeyPatch):
    _patch_transaction(reflection, monkeypatch)
    conn = _PersistConn((2, True, 7))
    draft = reflection.ReflectionDraft(
        session_id=1,
        version=3,
        range_start=1,
        range_end=10,
        content="画像",
        full_recompute=True,
        observed_latest_stale=True,
        observed_stale_reason=7,
    )
    saved = asyncio.run(reflection.persist_reflection(conn, draft))
    assert saved.stale is False
    assert (
        len(
            [
                sql
                for sql, _ in conn.statements
                if "UPDATE reflections SET stale = false" in sql
            ]
        )
        == 1
    )


def _patch_pipeline_job(monkeypatch: pytest.MonkeyPatch, *, saved):
    seen: dict = {}

    @asynccontextmanager
    async def fake_transaction(conn):
        yield conn

    async def fake_persist(conn, draft):
        return saved

    async def fake_mark_done(conn, job_id):
        seen["done"] = job_id

    async def fake_enqueue(conn, session_id, task_type, start, end, **kwargs):
        seen["enqueue"] = (session_id, task_type, start, end, kwargs)
        return 1

    monkeypatch.setattr(pipeline, "transaction", fake_transaction)
    monkeypatch.setattr(pipeline.jobs, "mark_done", fake_mark_done)
    monkeypatch.setattr(pipeline.jobs, "_enqueue_recompute_in_tx", fake_enqueue)
    return seen


def test_summarize_job_reenqueues_when_persisted_stale(monkeypatch: pytest.MonkeyPatch):
    saved = short_term.Summary(
        id=5,
        session_id=3,
        version=2,
        range_start=1,
        range_end=8,
        topic="t",
        open_items="o",
        tone="x",
        stale=True,
        stale_reason=9,
    )
    seen = _patch_pipeline_job(monkeypatch, saved=saved)

    async def fake_prepare(session_id, *, range_end=None):
        return SimpleNamespace(version=2)

    async def fake_persist(conn, draft):
        return saved

    monkeypatch.setattr(pipeline.short_term, "prepare_summary", fake_prepare)
    monkeypatch.setattr(pipeline.short_term, "persist_summary", fake_persist)
    job = jobs.Job(
        id=11,
        task_type="summarize",
        session_id=3,
        range_start=1,
        range_end=8,
        trigger_turn_id=33,
    )
    asyncio.run(pipeline._run_summarize_job(job, object()))
    assert seen["done"] == 11
    assert seen["enqueue"][:4] == (3, "summarize", 1, 8)
    assert seen["enqueue"][4]["trigger_turn_id"] == 33


def test_reflect_job_reenqueues_when_persisted_stale(monkeypatch: pytest.MonkeyPatch):
    saved = reflection.Reflection(
        id=5,
        session_id=4,
        version=2,
        range_start=1,
        range_end=20,
        content="画像",
        stale=True,
        stale_reason=9,
    )
    seen = _patch_pipeline_job(monkeypatch, saved=saved)

    async def fake_prepare(session_id, *, range_end=None):
        return SimpleNamespace(version=2)

    async def fake_persist(conn, draft):
        return saved

    monkeypatch.setattr(pipeline.reflection, "prepare_reflection", fake_prepare)
    monkeypatch.setattr(pipeline.reflection, "persist_reflection", fake_persist)
    job = jobs.Job(
        id=12,
        task_type="reflect",
        session_id=4,
        range_start=1,
        range_end=20,
        trigger_turn_id=44,
    )
    asyncio.run(pipeline._run_reflect_job(job, object()))
    assert seen["enqueue"][:4] == (4, "reflect", 1, 20)


def test_job_not_reenqueued_when_persisted_fresh(monkeypatch: pytest.MonkeyPatch):
    saved = SimpleNamespace(stale=False)
    seen = _patch_pipeline_job(monkeypatch, saved=saved)

    async def fake_prepare(session_id, *, range_end=None):
        return SimpleNamespace(version=2)

    async def fake_persist(conn, draft):
        return saved

    monkeypatch.setattr(pipeline.short_term, "prepare_summary", fake_prepare)
    monkeypatch.setattr(pipeline.short_term, "persist_summary", fake_persist)
    job = jobs.Job(
        id=13,
        task_type="summarize",
        session_id=3,
        range_start=1,
        range_end=8,
    )
    asyncio.run(pipeline._run_summarize_job(job, object()))
    assert "enqueue" not in seen
