"""事件总线 / SSE 格式化 / memory_updated 计数与发布单测（不连 DB，CI 可跑）。"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from app import events
from app.memory import jobs, pipeline, profile


def test_bus_fanout_and_unsubscribe():
    bus = events.EventBus()
    first = bus.subscribe()
    second = bus.subscribe()
    assert bus.subscriber_count() == 2

    bus.publish("memory_updated", {"turn_id": 1, "status": "done"})
    for queue in (first, second):
        message = queue.get_nowait()
        assert message == {
            "event": "memory_updated",
            "payload": {"turn_id": 1, "status": "done"},
        }
    assert first.empty() and second.empty()

    bus.unsubscribe(first)
    assert bus.subscriber_count() == 1
    bus.publish("memory_updated", {"turn_id": 2, "status": "failed"})
    assert first.empty()
    assert second.get_nowait()["payload"]["turn_id"] == 2
    bus.unsubscribe(first)
    assert bus.subscriber_count() == 1


def test_bus_drops_oldest_when_full():
    bus = events.EventBus(max_queue_size=2)
    queue = bus.subscribe()
    for index in range(3):
        bus.publish("memory_updated", {"n": index})
    kept = [queue.get_nowait()["payload"]["n"], queue.get_nowait()["payload"]["n"]]
    assert kept == [1, 2]


def test_publish_never_raises_on_bad_subscriber():
    bus = events.EventBus()

    class BadQueue:
        def put_nowait(self, item):
            raise RuntimeError("boom")

    bus._subscribers.add(BadQueue())  # type: ignore[arg-type]
    bus.publish("memory_updated", {"n": 1})


def test_format_sse_unescaped_chinese():
    frame = events.format_sse("memory_updated", {"status": "done"})
    assert frame.startswith("event: memory_updated\ndata: ")
    assert frame.endswith("\n\n")
    data = frame.splitlines()[1][len("data: ") :]
    assert json.loads(data) == {"status": "done"}
    assert "中文" in events.format_sse("content", {"delta": "中文"})


def _candidate():
    return profile.FactCandidate(subject="user", predicate="likes", object="苹果")


def test_action_counts_mapping():
    result = profile.ResolveResult(
        actions=[
            profile.ResolvedAction(
                action="ADD", candidate=_candidate(), fact_id=1, reason=""
            ),
            profile.ResolvedAction(
                action="ADD", candidate=_candidate(), fact_id=2, reason="confirm"
            ),
            profile.ResolvedAction(
                action="UPDATE", candidate=_candidate(), fact_id=3, reason="single"
            ),
            profile.ResolvedAction(
                action="DELETE", candidate=_candidate(), fact_id=4, reason="negation"
            ),
            profile.ResolvedAction(
                action="NOOP", candidate=_candidate(), reason="nothing"
            ),
        ]
    )
    assert profile.action_counts(result) == {
        "added": 1,
        "updated": 2,
        "retracted": 1,
    }


class _FakeCursor:
    def __init__(self, conn: _FakeConn) -> None:
        self.conn = conn

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def execute(self, query, params=None):
        self.conn.queries.append(query)

    async def fetchone(self):
        return self.conn.rows.pop(0)


class _FakeConn:
    def __init__(self, rows: list[tuple]) -> None:
        self.rows = list(rows)
        self.queries: list[str] = []

    def cursor(self):
        return _FakeCursor(self)


def test_publish_memory_updated_payload(monkeypatch: pytest.MonkeyPatch):
    captured: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        pipeline.events,
        "publish",
        lambda event, payload: captured.append((event, payload)),
    )
    conn = _FakeConn([(3,)])
    asyncio.run(
        pipeline._publish_memory_updated(
            session_id=10,
            turn_id=77,
            status="done",
            counts={"added": 1, "updated": 2, "retracted": 1},
            conn=conn,  # type: ignore[arg-type]
        )
    )
    assert captured == [
        (
            "memory_updated",
            {
                "turn_id": 77,
                "status": "done",
                "added": 1,
                "updated": 2,
                "retracted": 1,
                "summary_version": 3,
            },
        )
    ]
    assert set(captured[0][1]) == {
        "turn_id",
        "status",
        "added",
        "updated",
        "retracted",
        "summary_version",
    }


def test_publish_memory_updated_falls_back_to_latest_turn(
    monkeypatch: pytest.MonkeyPatch,
):
    captured: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        pipeline.events,
        "publish",
        lambda event, payload: captured.append((event, payload)),
    )
    conn = _FakeConn([(None,), (55,)])
    asyncio.run(
        pipeline._publish_memory_updated(
            session_id=10,
            turn_id=None,
            status="failed",
            conn=conn,  # type: ignore[arg-type]
        )
    )
    assert captured[0][1] == {
        "turn_id": 55,
        "status": "failed",
        "added": 0,
        "updated": 0,
        "retracted": 0,
        "summary_version": None,
    }


def test_publish_memory_updated_swallows_errors(monkeypatch: pytest.MonkeyPatch):
    captured: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        pipeline.events,
        "publish",
        lambda event, payload: captured.append((event, payload)),
    )

    class BrokenConn:
        def cursor(self):
            raise RuntimeError("db down")

    asyncio.run(
        pipeline._publish_memory_updated(
            session_id=10,
            turn_id=55,
            status="failed",
            conn=BrokenConn(),  # type: ignore[arg-type]
        )
    )
    assert captured == []


def _patch_stage_environment(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict]]:
    captured: list[tuple[str, dict]] = []

    async def noop(*args, **kwargs):
        return None

    async def fake_mark_failed(conn, job_id, *, status="failed", error=""):
        captured.append(("mark_failed", {"job_id": job_id, "status": status}))

    monkeypatch.setattr(pipeline.jobs, "start_stage", noop)
    monkeypatch.setattr(pipeline.jobs, "mark_done", noop)
    monkeypatch.setattr(pipeline.jobs, "mark_failed", fake_mark_failed)
    monkeypatch.setattr(
        pipeline,
        "get_settings",
        lambda: SimpleNamespace(job_heartbeat_interval_sec=30),
    )
    monkeypatch.setattr(
        pipeline.events,
        "publish",
        lambda event, payload: captured.append((event, payload)),
    )
    return captured


def test_execute_stage_publishes_done_with_cached_counts(
    monkeypatch: pytest.MonkeyPatch,
):
    captured = _patch_stage_environment(monkeypatch)

    async def fake_turn_stage(job, conn):
        return None

    monkeypatch.setattr(pipeline, "_run_turn_stage", fake_turn_stage)
    pipeline._turn_outcome_cache[99] = {
        "added": 1,
        "updated": 2,
        "retracted": 3,
    }
    job = jobs.Job(
        id=1, task_type="turn", session_id=10, turn_id=99, stage="fact_index"
    )
    conn = _FakeConn([(3,)])
    asyncio.run(pipeline._execute_stage(job, conn))  # type: ignore[arg-type]

    assert captured == [
        (
            "memory_updated",
            {
                "turn_id": 99,
                "status": "done",
                "added": 1,
                "updated": 2,
                "retracted": 3,
                "summary_version": 3,
            },
        )
    ]
    assert 99 not in pipeline._turn_outcome_cache


def test_execute_stage_publishes_failure_with_cached_counts(
    monkeypatch: pytest.MonkeyPatch,
):
    captured = _patch_stage_environment(monkeypatch)

    async def failing_turn_stage(job, conn):
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "_run_turn_stage", failing_turn_stage)
    pipeline._turn_outcome_cache[99] = {
        "added": 1,
        "updated": 0,
        "retracted": 1,
    }
    job = jobs.Job(
        id=2, task_type="turn", session_id=10, turn_id=99, stage="fact_index"
    )
    conn = _FakeConn([(2,)])
    with pytest.raises(RuntimeError):
        asyncio.run(pipeline._execute_stage(job, conn))  # type: ignore[arg-type]

    assert captured[0] == ("mark_failed", {"job_id": 2, "status": "failed"})
    assert captured[1] == (
        "memory_updated",
        {
            "turn_id": 99,
            "status": "failed",
            "added": 1,
            "updated": 0,
            "retracted": 1,
            "summary_version": 2,
        },
    )
    assert 99 not in pipeline._turn_outcome_cache


def test_execute_stage_cross_turn_failure_publishes(monkeypatch: pytest.MonkeyPatch):
    captured = _patch_stage_environment(monkeypatch)

    async def failing_reflect(job, conn):
        raise RuntimeError("reflect failed")

    monkeypatch.setattr(pipeline, "_run_reflect_job", failing_reflect)
    job = jobs.Job(
        id=3,
        task_type="reflect",
        session_id=10,
        range_start=1,
        range_end=10,
        trigger_turn_id=55,
    )
    conn = _FakeConn([(None,)])
    with pytest.raises(RuntimeError):
        asyncio.run(pipeline._execute_stage(job, conn))  # type: ignore[arg-type]

    assert captured[1] == (
        "memory_updated",
        {
            "turn_id": 55,
            "status": "failed",
            "added": 0,
            "updated": 0,
            "retracted": 0,
            "summary_version": None,
        },
    )
