"""聊天 SSE 与跨轮自动入队的纯函数单测（不读 .env、不连 DB，CI 可跑）。"""

from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.main import _effective_thinking, _sse, _usage_to_dict, app
from app.memory.jobs import _plan_due_cross_turn_jobs


def test_sse_frame_format():
    frame = _sse("session", {"session_id": 1, "turn_id": 2})
    assert frame.startswith("event: session\n")
    assert frame.endswith("\n\n")
    data_line = frame.splitlines()[1]
    assert data_line.startswith("data: ")
    assert json.loads(data_line[len("data: ") :]) == {
        "session_id": 1,
        "turn_id": 2,
    }
    # 中文不转义
    assert "中文" in _sse("content", {"delta": "中文"})


def test_effective_thinking_uses_request_then_default():
    cfg = SimpleNamespace(thinking_chat_default=True)
    assert _effective_thinking(None, cfg) is True
    assert _effective_thinking(False, cfg) is False
    assert (
        _effective_thinking(True, SimpleNamespace(thinking_chat_default=False)) is True
    )


def test_usage_to_dict_variants():
    assert _usage_to_dict(None) is None
    assert _usage_to_dict({"total_tokens": 3}) == {"total_tokens": 3}
    dumped = SimpleNamespace(model_dump=lambda: {"total_tokens": 5})
    assert _usage_to_dict(dumped) == {"total_tokens": 5}
    plain = SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3)
    assert _usage_to_dict(plain) == {
        "prompt_tokens": 1,
        "completion_tokens": 2,
        "total_tokens": 3,
    }


def test_chat_rejects_blank_message_before_db():
    client = TestClient(app)
    response = client.post("/api/chat", json={"message": "   "})
    assert response.status_code == 422


def test_due_jobs_requires_turns():
    plan = _plan_due_cross_turn_jobs(
        max_turn_index=None,
        first_turn=None,
        latest_summary_start=None,
        latest_summary_end=None,
        new_overflow_turns=0,
        latest_reflection_end=None,
        window_turns=8,
        batch_turns=4,
        reflection_every=10,
    )
    assert plan.summarize is None
    assert plan.reflect is None


def test_due_jobs_below_threshold():
    plan = _plan_due_cross_turn_jobs(
        max_turn_index=11,
        first_turn=1,
        latest_summary_start=None,
        latest_summary_end=None,
        new_overflow_turns=3,
        latest_reflection_end=None,
        window_turns=8,
        batch_turns=4,
        reflection_every=10,
    )
    assert plan.summarize is None
    assert plan.reflect == (1, 10)


def test_due_jobs_summarize_and_reflect_ranges():
    plan = _plan_due_cross_turn_jobs(
        max_turn_index=12,
        first_turn=1,
        latest_summary_start=None,
        latest_summary_end=None,
        new_overflow_turns=4,
        latest_reflection_end=None,
        window_turns=8,
        batch_turns=4,
        reflection_every=10,
    )
    assert plan.summarize == (1, 4)
    assert plan.reflect == (1, 10)

    next_plan = _plan_due_cross_turn_jobs(
        max_turn_index=16,
        first_turn=1,
        latest_summary_start=1,
        latest_summary_end=4,
        new_overflow_turns=4,
        latest_reflection_end=10,
        window_turns=8,
        batch_turns=4,
        reflection_every=10,
    )
    assert next_plan.summarize == (1, 8)
    assert next_plan.reflect is None

    later = _plan_due_cross_turn_jobs(
        max_turn_index=20,
        first_turn=1,
        latest_summary_start=1,
        latest_summary_end=8,
        new_overflow_turns=2,
        latest_reflection_end=10,
        window_turns=8,
        batch_turns=4,
        reflection_every=10,
    )
    assert later.summarize is None
    assert later.reflect == (1, 20)
