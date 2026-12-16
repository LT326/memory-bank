"""eval 指标 / 回归断言 / 死代码对比纯单测（T6.2，CI 可跑，不读 .env、不连服务）。"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

EVAL_METRICS_PATH = Path(__file__).resolve().parents[2] / "eval" / "metrics.py"


def _load_metrics_module():
    spec = importlib.util.spec_from_file_location("eval_metrics_t62", EVAL_METRICS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


metrics = _load_metrics_module()


def test_extraction_metrics_perfect_all_wrong_and_empty():
    perfect = metrics.compute_extraction_metrics(
        {"D1": {("user", "name", "甲"), ("user", "likes", "香蕉")}},
        {"D1": {("user", "name", "甲"), ("user", "likes", "香蕉")}},
    )
    assert perfect["micro"]["precision"] == 1.0
    assert perfect["micro"]["recall"] == 1.0
    assert perfect["tp"] == 2 and perfect["fp"] == 0 and perfect["fn"] == 0

    wrong = metrics.compute_extraction_metrics(
        {"D1": {("user", "name", "甲")}},
        {"D1": {("user", "name", "乙")}},
    )
    assert wrong["micro"]["precision"] == 0.0
    assert wrong["micro"]["recall"] == 0.0
    assert wrong["fp"] == 1 and wrong["fn"] == 1

    empty = metrics.compute_extraction_metrics({}, {})
    assert empty["n_dialogues"] == 0
    assert empty["micro"] == {
        "precision": 0.0,
        "recall": 0.0,
        "n_expected": 0,
        "n_actual": 0,
    }

    macro = metrics.compute_extraction_metrics(
        {"D1": {("a", "b", "c")}, "D2": {("x", "y", "z")}, "D3": set()},
        {"D1": {("a", "b", "c")}, "D2": set(), "D3": set()},
    )
    assert macro["macro"]["precision"] == pytest.approx(2 / 3)
    assert macro["macro"]["recall"] == pytest.approx(2 / 3)
    assert macro["macro"]["n"] == 3


def test_false_memory_rate():
    assert metrics.compute_false_memory_rate(0, 10)["rate"] == 0.0
    assert metrics.compute_false_memory_rate(2, 4)["rate"] == 0.5
    empty = metrics.compute_false_memory_rate(0, 0)
    assert empty["rate"] == 0.0 and empty["n"] == 0


def test_retrieval_metrics_hit1_hitk_empty_and_duplicates():
    result = metrics.compute_retrieval_metrics([1, 1, 5, 6, None], k=5)
    assert result["n"] == 5
    assert result["hit@1_count"] == 2
    assert result["hit@k_count"] == 3
    assert result["hit@1"] == pytest.approx(0.4)
    assert result["hit@k"] == pytest.approx(0.6)

    empty = metrics.compute_retrieval_metrics([])
    assert empty["n"] == 0 and empty["hit@1"] == 0.0 and empty["hit@k"] == 0.0

    boundary = metrics.compute_retrieval_metrics([5, 6], k=5)
    assert boundary["hit@1"] == 0.0
    assert boundary["hit@k"] == 0.5


def test_dead_code_diff_ratio_and_report():
    assert metrics.dead_code_diff_ratio(["a", "b"], ["a", "c"]) == 0.5
    assert metrics.dead_code_diff_ratio(["a"], ["a"]) == 0.0
    assert metrics.dead_code_diff_ratio([], []) == 0.0
    assert (
        metrics.dead_code_diff_ratio(
            {"q1": (1, 2), "q2": (3,)}, {"q1": (1, 2), "q2": (4,)}
        )
        == 0.5
    )
    with pytest.raises(ValueError):
        metrics.dead_code_diff_ratio(["a"], ["a", "b"])

    report = metrics.dead_code_report(
        "demo", {"q1": "x", "q2": "y"}, {"q1": "x", "q2": "z"}
    )
    assert report["n"] == 2
    assert report["changed"] == 1
    assert report["ratio"] == 0.5
    assert report["changed_ids"] == ["q2"]


def test_chunk_rank_prefers_dialogue_turn_index():
    # 线上 recall.turn_id 是全局 turns.id，必须用 turn_index 与标注比对
    query = {
        "expected_turn_ids": [2],
        "recalls": [
            {"kind": "chunk", "turn_id": 2, "turn_index": 5},
            {"kind": "chunk", "turn_id": 1002, "turn_index": 2},
        ],
    }
    assert metrics._chunk_rank(query) == 2
    target = metrics._recall_target_chunk(query)
    assert target is not None and target["turn_index"] == 2


def test_profile_helpers():
    sections = {
        "pinned_profile": "【常驻档案】\n- 用户 姓名 甲\n- 用户 过敏 猫毛",
        "profile": "【其余档案】\n- 用户 喜欢 香蕉",
    }
    assert metrics._profile_lines_from_sections(sections) == [
        "用户 姓名 甲",
        "用户 过敏 猫毛",
        "用户 喜欢 香蕉",
    ]
    assert metrics._profile_rank(sections, "用户 喜欢 香蕉") == 3
    assert metrics._profile_rank(sections, "用户 讨厌 香菜") is None
    assert metrics._profile_rank(sections, None) is None
    assert metrics._profile_lines_from_sections({}) == []


def _recall(
    kind: str,
    *,
    turn_id: int = 1,
    text: str = "片段",
    annotation: str | None = None,
    dense_cosine: float | None = 0.8,
    bm25: float | None = 1.0,
) -> dict:
    return {
        "kind": kind,
        "turn_id": turn_id,
        "text": text,
        "annotation": annotation,
        "dense_cosine": dense_cosine,
        "bm25": bm25,
        "paths": ["dense", "sparse"] if dense_cosine is not None else ["sparse"],
    }


def _pass_query_results() -> list[dict]:
    rendered_81 = metrics.predicates.render_fact("user.friend.阿甲", "likes", "下棋")
    return [
        {
            "query_id": "q_soft",
            "split": "dev",
            "dialogue_id": "D1",
            "query": "苹果",
            "target_kind": "chunk",
            "expected_turn_ids": [1],
            "expected_fact": None,
            "tags": ["soft_delete_chunk_annotation"],
            "time_range": None,
            "recalls": [_recall("chunk", turn_id=1, annotation="stale")],
            "profile_present": False,
            "profile_rank": None,
        },
        {
            "query_id": "q_stale",
            "split": "dev",
            "dialogue_id": "D3",
            "query": "草莓",
            "target_kind": "chunk",
            "expected_turn_ids": [1],
            "expected_fact": None,
            "tags": ["stale_summary_reflection"],
            "time_range": None,
            "recalls": [_recall("chunk", turn_id=1)],
            "profile_present": False,
            "profile_rank": None,
        },
        {
            "query_id": "q_time",
            "split": "dev",
            "dialogue_id": "D5",
            "query": "昨天电影",
            "target_kind": "chunk",
            "expected_turn_ids": [10],
            "expected_fact": None,
            "tags": ["time_chat_regression"],
            "time_range": [1, 2],
            "recalls": [_recall("chunk", turn_id=10)],
            "profile_present": False,
            "profile_rank": None,
        },
        {
            "query_id": "q_mid",
            "split": "dev",
            "dialogue_id": "D6",
            "query": "旧书店地图",
            "target_kind": "chunk",
            "expected_turn_ids": [5],
            "expected_fact": None,
            "tags": ["dual_channel_midrank"],
            "time_range": None,
            "recalls": [_recall("chunk", turn_id=5, dense_cosine=0.7, bm25=2.0)],
            "profile_present": False,
            "profile_rank": None,
        },
        {
            "query_id": "q_81",
            "split": "dev",
            "dialogue_id": "D4",
            "query": "朋友阿甲喜欢什么",
            "target_kind": "fact",
            "expected_turn_ids": [1],
            "expected_fact": {
                "subject": "user.friend.阿甲",
                "predicate": "likes",
                "object": "下棋",
            },
            "tags": ["fact_81"],
            "time_range": None,
            "recalls": [_recall("fact", turn_id=1, text=rendered_81)],
            "profile_present": False,
            "profile_rank": None,
        },
        {
            "query_id": "q_scene",
            "split": "dev",
            "dialogue_id": "D7",
            "query": "那家火锅店",
            "target_kind": "chunk",
            "expected_turn_ids": [10],
            "expected_fact": None,
            "tags": ["scenario_chunk_quota"],
            "time_range": None,
            "recalls": [_recall("chunk", turn_id=10)],
            "profile_present": False,
            "profile_rank": None,
        },
        {
            "query_id": "q_sku",
            "split": "dev",
            "dialogue_id": "D8",
            "query": "SKU-20261208-A7",
            "target_kind": "chunk",
            "expected_turn_ids": [2],
            "expected_fact": None,
            "tags": ["identifier_sparse_raw"],
            "time_range": None,
            "recalls": [_recall("chunk", turn_id=2)],
            "profile_present": False,
            "profile_rank": None,
        },
        {
            "query_id": "q_bal",
            "split": "dev",
            "dialogue_id": "D8",
            "query": "Balatro",
            "target_kind": "chunk",
            "expected_turn_ids": [5],
            "expected_fact": None,
            "tags": ["identifier_sparse_raw"],
            "time_range": None,
            "recalls": [
                _recall("fact", turn_id=5, text="用户 喜欢 balatro"),
                _recall("chunk", turn_id=5, dense_cosine=None),
            ],
            "profile_present": False,
            "profile_rank": None,
        },
    ]


def _pass_dialogue_states() -> dict[str, dict]:
    return {
        "D3": {
            "summary_versions": 2,
            "reflection_versions": 2,
            "latest_summary_stale": False,
            "latest_reflection_stale": False,
            "active_facts": [["user", "likes", "蓝莓"]],
            "forbidden_facts": [["user", "likes", "草莓"]],
        }
    }


def test_regression_assertions_all_pass():
    report = metrics.evaluate_regression_assertions(
        _pass_query_results(), _pass_dialogue_states()
    )
    assert set(report) == {
        "soft_delete_chunk_annotation",
        "stale_summary_reflection",
        "time_chat_regression",
        "dual_channel_midrank",
        "fact_81",
        "scenario_chunk_quota",
        "identifier_sparse_raw",
    }
    for tag, payload in report.items():
        assert payload["passed"], f"{tag}: {payload['details']}"
        assert payload["n"] >= 1


def _mutated_query(query_id: str, **changes) -> list[dict]:
    items = _pass_query_results()
    return [
        {**item, **changes} if item["query_id"] == query_id else item for item in items
    ]


def test_regression_assertions_fail_cases():
    # soft delete annotation missing
    report = metrics.evaluate_regression_assertions(
        _mutated_query("q_soft", recalls=[_recall("chunk", turn_id=1)]),
        _pass_dialogue_states(),
    )
    assert not report["soft_delete_chunk_annotation"]["passed"]

    # stale summary never recomputed
    states = _pass_dialogue_states()
    states["D3"] = {**states["D3"], "summary_versions": 1}
    report = metrics.evaluate_regression_assertions(_pass_query_results(), states)
    assert not report["stale_summary_reflection"]["passed"]

    # time regression: target not top1
    report = metrics.evaluate_regression_assertions(
        _mutated_query(
            "q_time",
            recalls=[_recall("fact", turn_id=1), _recall("chunk", turn_id=10)],
        ),
        _pass_dialogue_states(),
    )
    assert not report["time_chat_regression"]["passed"]

    # dual channel requires both dense and bm25
    report = metrics.evaluate_regression_assertions(
        _mutated_query(
            "q_mid",
            recalls=[_recall("chunk", turn_id=5, dense_cosine=0.7, bm25=None)],
        ),
        _pass_dialogue_states(),
    )
    assert not report["dual_channel_midrank"]["passed"]

    # fact_81 must not be injected into profile
    report = metrics.evaluate_regression_assertions(
        _mutated_query("q_81", profile_present=True, profile_rank=2),
        _pass_dialogue_states(),
    )
    assert not report["fact_81"]["passed"]

    # scenario: no chunk in top-k
    report = metrics.evaluate_regression_assertions(
        _mutated_query("q_scene", recalls=[_recall("fact", turn_id=10)]),
        _pass_dialogue_states(),
    )
    assert not report["scenario_chunk_quota"]["passed"]

    # identifier: order number must be hit@1
    report = metrics.evaluate_regression_assertions(
        _mutated_query(
            "q_sku",
            recalls=[_recall("fact", turn_id=2), _recall("chunk", turn_id=2)],
        ),
        _pass_dialogue_states(),
    )
    assert not report["identifier_sparse_raw"]["passed"]


def test_regression_assertions_missing_dev_queries_fail():
    heldout_only = [{**item, "split": "heldout"} for item in _pass_query_results()]
    report = metrics.evaluate_regression_assertions(
        heldout_only, _pass_dialogue_states()
    )
    assert all(not payload["passed"] for payload in report.values())


def test_v42_parse_hit_rate():
    corpus = metrics.load_corpus()
    fact_labels = metrics.load_fact_labels()
    query_labels = metrics.load_query_labels()
    assert metrics.validate_dataset(corpus, fact_labels, query_labels) == []
    result = metrics.compute_v42_parse_hit_rate(
        query_labels, datetime(2026, 12, 16, 12, 0)
    )
    assert result["n"] == 5
    assert result["rule_hits"] == 4
    assert result["rate"] == pytest.approx(0.8)
    assert result["rule_tagged"] == 4
    assert result["llm_tagged"] == 1


def test_metrics_are_json_serializable():
    payload = {
        "extraction": metrics.compute_extraction_metrics(
            {"D1": {("user", "name", "甲")}}, {"D1": set()}
        ),
        "false_memory": metrics.compute_false_memory_rate(1, 3),
        "retrieval": metrics.compute_retrieval_metrics([1, None]),
        "dead_code": metrics.dead_code_report("demo", {"q": 1}, {"q": 2}),
    }
    encoded = json.dumps(payload, ensure_ascii=False)
    assert "extraction" in encoded
    assert json.loads(encoded)["dead_code"]["ratio"] == 1.0


def test_false_memory_violations_only_count_active():
    rows = [
        (1, "user", "likes", "苹果", "active", 10),
        (2, "user", "dislikes", "苹果相关甜点", "active", 11),
        (3, "user", "likes", "旧物", "retracted", 12),
        (4, "user", "likes", "已替代", "superseded", 13),
        (5, "user", "city", "旧城", "active", 10),
    ]
    result = metrics.compute_false_memory_violations(
        rows,
        chitchat_turn_ids={11, 12, 13},
        forbidden_triples={("user", "likes", "苹果"), ("user", "city", "旧城")},
        active_facts={
            ("user", "likes", "苹果"),
            ("user", "dislikes", "苹果相关甜点"),
            ("user", "city", "旧城"),
        },
    )
    # 苹果来自空预期轮且同时是 forbidden：total 去重后为 甜点/苹果/旧城 = 3
    assert result == {"chitchat_active": 1, "forbidden_active": 2, "total": 3}


class _FakeCursor:
    def __init__(self, db):
        self.db = db
        self._rows: list = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def execute(self, sql, params=None):
        self.db.executed.append((sql, params))
        for marker, rows in self.db.rows_by_marker.items():
            if marker in sql:
                self._rows = list(rows(params) if callable(rows) else rows)
                return
        if "count(*)" in sql:
            self._rows = [(0,)]
        else:
            self._rows = []

    async def fetchall(self):
        return list(self._rows)

    async def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeConnection:
    def __init__(self, db):
        self.db = db

    def cursor(self):
        return _FakeCursor(self.db)


class _FakeDb:
    def __init__(self, rows_by_marker=None):
        self.executed: list[tuple[str, object]] = []
        self.rows_by_marker = rows_by_marker or {}


class _FakeMilvus:
    def __init__(self, query_results=None):
        self.deleted: list[list[int]] = []
        self.query_results = list(query_results or [])

    def delete(self, collection_name, ids=None):
        self.deleted.append(list(ids or []))

    def query(self, **kwargs):
        return self.query_results.pop(0) if self.query_results else []

    def close(self):
        return None


def _patch_db(monkeypatch, db):
    import app.clients
    import app.db

    conn = _FakeConnection(db)

    @asynccontextmanager
    async def fake_connection():
        yield conn

    @asynccontextmanager
    async def fake_transaction(_conn):
        yield _conn

    monkeypatch.setattr(app.db, "connection", fake_connection)
    monkeypatch.setattr(app.db, "transaction", fake_transaction)
    fake_milvus_holder = {}

    def fake_make_milvus_client(_cfg):
        client = fake_milvus_holder["client"]
        return client

    monkeypatch.setattr(app.clients, "make_milvus_client", fake_make_milvus_client)
    return fake_milvus_holder


def test_cleanup_eval_session_deletes_pg_and_milvus(monkeypatch):
    db = _FakeDb(
        {
            "SELECT id FROM turns WHERE session_id": [(11,)],
            "SELECT id FROM chunks WHERE session_id": [(101,)],
            "SELECT id FROM facts WHERE evidence_turn_id": [(201,)],
        }
    )
    holder = _patch_db(monkeypatch, db)
    milvus = _FakeMilvus()
    holder["client"] = milvus
    residue = asyncio.run(
        metrics.cleanup_eval_session(
            SimpleNamespace(milvus_collection="col"), session_id=7
        )
    )
    assert all(value == 0 for value in residue.values())
    assert milvus.deleted == [[101, 201]]
    executed_sql = [sql for sql, _ in db.executed]
    assert any(
        "UPDATE summaries SET stale_reason = NULL" in sql for sql in executed_sql
    )
    assert any("DELETE FROM facts WHERE id = ANY" in sql for sql in executed_sql)
    assert any("DELETE FROM sessions WHERE id" in sql for sql in executed_sql)


def test_cleanup_eval_session_retries_leftover_milvus(monkeypatch):
    db = _FakeDb(
        {
            "SELECT id FROM turns WHERE session_id": [(11,)],
            "SELECT id FROM chunks WHERE session_id": [(101,)],
            "SELECT id FROM facts WHERE evidence_turn_id": [(201,)],
        }
    )
    holder = _patch_db(monkeypatch, db)
    milvus = _FakeMilvus(query_results=[[{"pk": 999}], []])
    holder["client"] = milvus
    residue = asyncio.run(
        metrics.cleanup_eval_session(
            SimpleNamespace(milvus_collection="col"), session_id=7
        )
    )
    assert residue["milvus"] == 0
    assert milvus.deleted == [[101, 201], [999]]


def test_prepare_eval_state_uses_starts_with_not_like(monkeypatch):
    db = _FakeDb({"starts_with(title": []})
    holder = _patch_db(monkeypatch, db)
    holder["client"] = _FakeMilvus()
    result = asyncio.run(
        metrics._prepare_eval_state(SimpleNamespace(milvus_collection="col"))
    )
    executed_sql = [sql for sql, _ in db.executed]
    assert any("starts_with(title" in sql for sql in executed_sql)
    assert not any("LIKE" in sql for sql in executed_sql)
    assert result["cleaned_leftover_sessions"] == []


def test_assert_jobs_drained_pending_raises_and_failed_reported(monkeypatch):
    db_pending = _FakeDb({"FROM memory_jobs": [("turn", "extract", "pending", None)]})
    _patch_db(monkeypatch, db_pending)
    with pytest.raises(RuntimeError, match="未排空"):
        asyncio.run(metrics._assert_jobs_drained(1))

    db_failed = _FakeDb(
        {"FROM memory_jobs": [("turn", "resolve", "partial", "ExtractError: x")]}
    )
    _patch_db(monkeypatch, db_failed)
    result = asyncio.run(metrics._assert_jobs_drained(1))
    assert result["failed"] == [
        {
            "task_type": "turn",
            "stage": "resolve",
            "status": "partial",
            "error": "ExtractError: x",
        }
    ]
