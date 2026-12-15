"""T4.4 只读接口路由单测（TestClient 不进入 lifespan；DB 全 mock，CI 可跑）。"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

from fastapi.testclient import TestClient

import app.main as main_module


class _Cursor:
    def __init__(self, conn: _Conn) -> None:
        self.conn = conn

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, sql, params=None):
        self.conn.statements.append((sql, params))

    async def fetchone(self):
        return self.conn.one.pop(0) if self.conn.one else None

    async def fetchall(self):
        return self.conn.many.pop(0) if self.conn.many else []


class _Conn:
    def __init__(self, *, one=(), many=()) -> None:
        self.one = list(one)
        self.many = list(many)
        self.statements: list[tuple] = []

    def cursor(self):
        return _Cursor(self)


def _patch_conn(monkeypatch, conn: _Conn) -> None:
    @asynccontextmanager
    async def fake_connection():
        yield conn

    monkeypatch.setattr(main_module, "connection", fake_connection)


def test_sessions_list_shape(monkeypatch):
    rows = [(2, "B", "2026-01-02", "2026-01-03"), (1, "A", None, None)]
    _patch_conn(monkeypatch, _Conn(many=[rows]))
    client = TestClient(main_module.app)
    response = client.get("/api/sessions")
    assert response.status_code == 200
    assert response.json() == {
        "items": [
            {
                "id": 2,
                "title": "B",
                "created_at": "2026-01-02",
                "updated_at": "2026-01-03",
            },
            {"id": 1, "title": "A", "created_at": None, "updated_at": None},
        ]
    }


def test_history_404_when_session_missing(monkeypatch):
    _patch_conn(monkeypatch, _Conn(one=[None]))
    client = TestClient(main_module.app)
    response = client.get("/api/history/999")
    assert response.status_code == 404


def test_profile_invalid_status_422_before_db():
    client = TestClient(main_module.app)
    assert client.get("/api/memory/profile?status=bogus").status_code == 422


def test_jobs_query_validation_422():
    client = TestClient(main_module.app)
    assert client.get("/api/memory/jobs?status=bogus").status_code == 422
    assert client.get("/api/memory/jobs?limit=0").status_code == 422
    assert client.get("/api/memory/jobs?limit=501").status_code == 422


def test_search_empty_query_422_before_db():
    client = TestClient(main_module.app)
    assert client.get("/api/memory/search?q=%20%20").status_code == 422


def test_session_title_validation_422_before_db():
    client = TestClient(main_module.app)
    response = client.post("/api/sessions", json={"title": "x" * 201})
    assert response.status_code == 422


def test_short_term_404_when_session_missing(monkeypatch):
    _patch_conn(monkeypatch, _Conn(one=[None]))
    client = TestClient(main_module.app)
    assert (
        client.get("/api/memory/short-term", params={"session_id": 5}).status_code
        == 404
    )


def test_retry_404_when_turn_missing(monkeypatch):
    _patch_conn(monkeypatch, _Conn(one=[None]))
    client = TestClient(main_module.app)
    assert client.post("/api/memory/retry/77").status_code == 404


def test_reflection_shape_latest_first(monkeypatch):
    conn = _Conn(
        one=[(1,)],
        many=[
            [
                (2, 2, 1, 9, "新画像", False, None, "2026-01-02"),
                (1, 1, 1, 5, "旧画像", True, 7, "2026-01-01"),
            ]
        ],
    )
    _patch_conn(monkeypatch, conn)
    client = TestClient(main_module.app)
    response = client.get("/api/memory/reflection", params={"session_id": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["latest"]["version"] == 2
    assert [item["version"] for item in body["versions"]] == [2, 1]
    assert body["versions"][1]["stale"] is True


def test_short_term_window_serialization(monkeypatch):
    conn = _Conn(
        one=[
            (1,),
            (2, 1, 5, "话题", "未决", "平静", False, None, "2026-01-02"),
        ],
    )
    _patch_conn(monkeypatch, conn)

    async def fake_window(session_id: int):
        return [
            SimpleNamespace(turn_id=10, turn_index=2, role="user", content="你好"),
            SimpleNamespace(
                turn_id=10, turn_index=2, role="assistant", content="你也好"
            ),
        ]

    monkeypatch.setattr(main_module.short_term, "build_window", fake_window)
    client = TestClient(main_module.app)
    response = client.get("/api/memory/short-term", params={"session_id": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["summary_version"] == 2
    assert body["summary"]["topic"] == "话题"
    assert body["window"][0] == {
        "turn_id": 10,
        "turn_index": 2,
        "role": "user",
        "content": "你好",
    }
