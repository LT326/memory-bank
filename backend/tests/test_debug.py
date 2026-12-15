"""/api/debug/last-turn 与 Prompt 快照存取单测（不连 DB，CI 可跑）。"""

from __future__ import annotations

from fastapi.testclient import TestClient

import app.main as main_module
from app import prompt


def test_prompt_snapshot_single_slot_overwrite_and_clear():
    prompt.clear_last_prompt()
    assert prompt.get_last_prompt() is None
    first = {"turn_id": 1, "messages": []}
    prompt.remember_last_prompt(first)
    assert prompt.get_last_prompt() is first
    second = {"turn_id": 2, "messages": [{"role": "user", "content": "hi"}]}
    prompt.remember_last_prompt(second)
    assert prompt.get_last_prompt() is second
    prompt.clear_last_prompt()
    assert prompt.get_last_prompt() is None


def test_last_turn_404_when_no_snapshot(monkeypatch):
    monkeypatch.setattr(prompt, "get_last_prompt", lambda: None)
    client = TestClient(main_module.app)
    response = client.get("/api/debug/last-turn")
    assert response.status_code == 404
    assert response.json()["detail"] == "no turn yet"


def test_last_turn_returns_snapshot(monkeypatch):
    snapshot = {
        "session_id": 1,
        "turn_id": 2,
        "turn_index": 3,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "latest_reminder", "content": "2026-12-09,星期三,武汉,Web,中文"},
            {"role": "user", "content": "你好"},
        ],
        "sections": {"persona": "你叫小忆。"},
        "date_reminder": "2026-12-09,星期三,武汉,Web,中文",
        "recalls": [],
        "dropped_recall_pks": [],
        "deep_thinking": False,
        "reasoning_ms": 0,
        "elapsed_ms": 123,
    }
    monkeypatch.setattr(prompt, "get_last_prompt", lambda: snapshot)
    client = TestClient(main_module.app)
    response = client.get("/api/debug/last-turn")
    assert response.status_code == 200
    assert response.json() == snapshot
