"""fact_index 单测：全 mock，不打 PG / Milvus / 百炼（CI 可跑）。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Self

import pytest

from app import predicates
from app.memory import profile
from app.text_norm import build_text_raw


class FakeCursor:
    def __init__(self, conn: FakeConnection) -> None:
        self.conn = conn

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def execute(self, sql: str, params: Any = None) -> None:
        self.conn.executed.append((sql, params))

    async def fetchall(self) -> list[tuple]:
        return list(self.conn.rows)


class FakeConnection:
    def __init__(self, rows: list[tuple]) -> None:
        self.rows = rows
        self.executed: list[tuple[str, Any]] = []

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)


class FakeConnectionContext:
    def __init__(self, conn: FakeConnection) -> None:
        self.conn = conn
        self.entered = 0

    async def __aenter__(self) -> FakeConnection:
        self.entered += 1
        return self.conn

    async def __aexit__(self, *exc: object) -> bool:
        return False


class FakeMilvus:
    def __init__(self, fail_upsert: bool = False) -> None:
        self.calls: list[tuple] = []
        self.fail_upsert = fail_upsert

    def delete(self, collection_name: str, ids: list[int]) -> None:
        self.calls.append(("delete", collection_name, list(ids)))

    def upsert(self, collection_name: str, rows: list[dict]) -> None:
        if self.fail_upsert:
            raise RuntimeError("milvus down")
        self.calls.append(("upsert", collection_name, [dict(row) for row in rows]))


def _row(
    fact_id: int,
    *,
    subject: str = "user",
    predicate: str = "likes",
    obj: str = "香蕉",
    status: str = "active",
    evidence_turn_id: int = 7,
    session_id: int = 3,
    created_at: int = 1_700_000_000,
) -> tuple:
    return (
        fact_id,
        subject,
        predicate,
        obj,
        status,
        evidence_turn_id,
        session_id,
        created_at,
    )


def _patch(
    monkeypatch: pytest.MonkeyPatch,
    rows: list[tuple],
    *,
    fail_upsert: bool = False,
) -> tuple[FakeConnection, FakeMilvus, list[list[str]]]:
    conn = FakeConnection(rows)
    ctx = FakeConnectionContext(conn)
    milvus = FakeMilvus(fail_upsert=fail_upsert)
    embed_calls: list[list[str]] = []

    async def fake_embed(texts: list[str]) -> list[list[float]]:
        embed_calls.append(list(texts))
        return [[float(index)] for index in range(len(texts))]

    monkeypatch.setattr(profile, "connection", lambda: ctx)
    monkeypatch.setattr(
        profile, "get_settings", lambda: SimpleNamespace(milvus_collection="test_facts")
    )
    monkeypatch.setattr(profile, "make_milvus_client", lambda cfg: milvus)
    monkeypatch.setattr(profile, "embed_texts", fake_embed)
    return conn, milvus, embed_calls


def test_index_facts_upserts_only_active_and_deletes_stale(monkeypatch):
    conn, milvus, embed_calls = _patch(
        monkeypatch,
        [
            _row(101, evidence_turn_id=7, session_id=3, created_at=1_700_000_001),
            _row(102, status="retracted"),
            _row(103, status="superseded"),
            _row(
                104,
                subject="user.friend.小明",
                obj="sku-20261208-a7",
                evidence_turn_id=9,
                session_id=4,
                created_at=1_700_000_004,
            ),
        ],
    )

    count = asyncio.run(profile.index_facts([104, 101, 104, 102, 103]))

    assert count == 2
    assert conn.executed[0][1] == ([101, 102, 103, 104],)
    rendered_101 = predicates.render_fact("user", "likes", "香蕉")
    rendered_104 = predicates.render_fact(
        "user.friend.小明", "likes", "sku-20261208-a7"
    )
    assert embed_calls == [[rendered_101, rendered_104]]
    assert [call[0] for call in milvus.calls] == ["delete", "upsert"]
    assert milvus.calls[0] == ("delete", "test_facts", [102, 103])

    upsert_name, rows = milvus.calls[1][1], milvus.calls[1][2]
    assert upsert_name == "test_facts"
    assert rows == [
        {
            "pk": 101,
            "kind": "fact",
            "text": rendered_101,
            "text_raw": build_text_raw(rendered_101),
            "dense": [0.0],
            "session_id": 3,
            "turn_id": 7,
            "created_at": 1_700_000_001,
        },
        {
            "pk": 104,
            "kind": "fact",
            "text": rendered_104,
            "text_raw": build_text_raw(rendered_104),
            "dense": [1.0],
            "session_id": 4,
            "turn_id": 9,
            "created_at": 1_700_000_004,
        },
    ]
    assert "sku20261208a7" in rows[1]["text_raw"]


def test_index_facts_only_deletes_stale_without_embedding(monkeypatch):
    _, milvus, embed_calls = _patch(
        monkeypatch, [_row(201, status="retracted"), _row(202, status="superseded")]
    )

    assert asyncio.run(profile.index_facts([201, 202])) == 0
    assert embed_calls == []
    assert milvus.calls == [("delete", "test_facts", [201, 202])]

    # 重复 delete 幂等：第二次调用同样不报错
    assert asyncio.run(profile.index_facts([201, 202])) == 0
    assert milvus.calls == [
        ("delete", "test_facts", [201, 202]),
        ("delete", "test_facts", [201, 202]),
    ]


def test_index_facts_ignores_missing_ids_and_never_deletes_them(monkeypatch):
    _, milvus, embed_calls = _patch(monkeypatch, [_row(301)])

    assert asyncio.run(profile.index_facts([999, 301])) == 1
    # pk 与 chunk 共享序列（§C V26）：PG 查不到的 id 不能盲删，否则可能误删 chunk
    assert [call[0] for call in milvus.calls] == ["upsert"]
    assert embed_calls == [[predicates.render_fact("user", "likes", "香蕉")]]


def test_index_facts_empty_ids_does_not_touch_dependencies(monkeypatch):
    conn, milvus, embed_calls = _patch(monkeypatch, [])
    ctx = FakeConnectionContext(conn)
    monkeypatch.setattr(profile, "connection", lambda: ctx)

    assert asyncio.run(profile.index_facts([])) == 0
    assert ctx.entered == 0
    assert embed_calls == []
    assert milvus.calls == []


def test_index_facts_propagates_milvus_failure(monkeypatch):
    _patch(monkeypatch, [_row(401)], fail_upsert=True)

    with pytest.raises(RuntimeError, match="milvus down"):
        asyncio.run(profile.index_facts([401]))


def test_index_facts_embed_failure_happens_before_milvus_writes(monkeypatch):
    _, milvus, _ = _patch(monkeypatch, [_row(501), _row(502, status="retracted")])

    async def fail_embed(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embed down")

    monkeypatch.setattr(profile, "embed_texts", fail_embed)

    with pytest.raises(RuntimeError, match="embed down"):
        asyncio.run(profile.index_facts([501, 502]))
    # embedding 先于任何 Milvus 写入：失败时不能已经 delete 掉旧索引
    assert milvus.calls == []


def test_index_facts_replay_after_milvus_failure_is_idempotent(monkeypatch):
    _, milvus, embed_calls = _patch(
        monkeypatch, [_row(601), _row(602, status="retracted")], fail_upsert=True
    )

    with pytest.raises(RuntimeError, match="milvus down"):
        asyncio.run(profile.index_facts([601, 602]))
    assert milvus.calls == [("delete", "test_facts", [602])]

    milvus.fail_upsert = False
    assert asyncio.run(profile.index_facts([601, 602])) == 1
    assert [call[0] for call in milvus.calls] == ["delete", "delete", "upsert"]
    assert len(embed_calls) == 2
