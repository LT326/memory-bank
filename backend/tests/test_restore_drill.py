"""restore_drill.py 纯单测（T6.6：命名/dump 选择/行数与 diff/清理编排/正式零改动守卫）。

全部 mock 外部依赖，不读 `.env`、不连服务。
"""

from __future__ import annotations

import contextlib
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import restore_drill


def _touch(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_bytes(b"x")
    return path


def test_make_temp_names_uses_required_prefixes_and_unique_suffixes():
    names = restore_drill.make_temp_names("20261217-120000")
    assert names == {
        "source_db": "memory_bank_drill_20261217120000_src",
        "target_db": "memory_bank_drill_20261217120000_dst",
        "baseline_collection": "memory_bank_chunks_drill_20261217120000_base",
        "target_collection": "memory_bank_chunks_drill_20261217120000_rest",
    }
    other = restore_drill.make_temp_names("20261217-120001")
    assert set(names.values()).isdisjoint(set(other.values()))


def test_select_latest_dump_ignores_other_files_and_invalid_names(tmp_path):
    assert restore_drill.select_latest_dump(tmp_path / "missing") is None
    older = _touch(tmp_path, "memory-bank-20261216-235959.dump")
    newer = _touch(tmp_path, "memory-bank-20261217-010000.dump")
    _touch(tmp_path, "memory-bank-20261217-020000.json")
    _touch(tmp_path, "memory-bank-20261399-000000.dump")
    _touch(tmp_path, "notes.txt")
    assert restore_drill.select_latest_dump(tmp_path) == newer
    assert newer != older
    empty = tmp_path / "empty"
    empty.mkdir()
    assert restore_drill.select_latest_dump(empty) is None


def test_compare_table_counts_reports_only_mismatches():
    counts = {"sessions": 12, "turns": 111, "facts": 100}
    assert restore_drill.compare_table_counts(counts, dict(counts)) == []
    diffs = restore_drill.compare_table_counts(
        counts, {"sessions": 12, "turns": 110, "chunks": 5}
    )
    assert any("chunks" in diff and "None" in diff for diff in diffs)
    assert any("turns" in diff and "111" in diff and "110" in diff for diff in diffs)
    assert any("facts" in diff and "100" in diff and "None" in diff for diff in diffs)
    assert len(diffs) == 3


def test_diff_json_equal_and_detects_type_list_dict_scalar_changes():
    baseline = {
        "counts": {"turns": 111},
        "query_results": [{"query_id": "q1", "rank": 1, "score": 0.5}],
    }
    restored = {
        "counts": {"turns": 111},
        "query_results": [{"query_id": "q1", "rank": 1, "score": 0.5}],
    }
    assert restore_drill.diff_json(baseline, restored) == []
    assert restore_drill.diff_json(1, "1")
    assert restore_drill.diff_json({"a": [1, 2]}, {"a": [1]}) == ["a: 长度不同 2 != 1"]
    changed = {
        "counts": {"turns": 110},
        "query_results": [{"query_id": "q1", "rank": 2, "score": 0.5}],
    }
    diffs = restore_drill.diff_json(baseline, changed)
    assert "counts.turns: 111 != 110" in diffs
    assert "query_results[0].rank: 1 != 2" in diffs
    assert len(diffs) == 2
    assert restore_drill.diff_json({"a": 1}, {}) == ["a: 仅基线存在"]
    assert restore_drill.diff_json({}, {"a": 1}) == ["a: 仅恢复后存在"]


def test_cleanup_temp_resources_drops_collections_before_databases():
    events: list[str] = []

    def drop_collection(name: str) -> None:
        events.append(f"collection:{name}")

    def drop_database(name: str) -> None:
        events.append(f"db:{name}")

    result = restore_drill.cleanup_temp_resources(
        collections=["c1", "c2"],
        databases=["d1", "d2"],
        drop_collection_fn=drop_collection,
        drop_database_fn=drop_database,
    )
    assert events == ["collection:c1", "collection:c2", "db:d1", "db:d2"]
    assert result == {
        "collection:c1": "dropped",
        "collection:c2": "dropped",
        "db:d1": "dropped",
        "db:d2": "dropped",
    }


def test_cleanup_temp_resources_continues_after_failures():
    events: list[str] = []

    def drop_collection(name: str) -> None:
        events.append(f"collection:{name}")
        if name == "c1":
            raise restore_drill.DrillError("boom")

    def drop_database(name: str) -> None:
        events.append(f"db:{name}")

    result = restore_drill.cleanup_temp_resources(
        collections=["c1", "c2"],
        databases=["d1"],
        drop_collection_fn=drop_collection,
        drop_database_fn=drop_database,
    )
    assert events == ["collection:c1", "collection:c2", "db:d1"]
    assert result["collection:c1"] == "error:DrillError"
    assert result["collection:c2"] == "dropped"
    assert result["db:d1"] == "dropped"


def test_drop_collection_refuses_live_collection_and_drops_temp(monkeypatch):
    dropped: list[str] = []

    class FakeClient:
        def has_collection(self, name: str) -> bool:
            return True

        def drop_collection(self, name: str) -> None:
            dropped.append(name)

        def close(self) -> None:
            return None

    monkeypatch.setattr("app.clients.make_milvus_client", lambda _cfg: FakeClient())
    with pytest.raises(restore_drill.DrillError):
        restore_drill._drop_collection(
            SimpleNamespace(), "live_collection", "live_collection"
        )
    assert dropped == []
    restore_drill._drop_collection(
        SimpleNamespace(), "temp_collection", "live_collection"
    )
    assert dropped == ["temp_collection"]


def test_with_dbname_and_conninfo_for_url_preserve_credentials_and_scheme():
    url = (
        "postgresql+psycopg://mb_app:secret@127.0.0.1:15432/memory_bank?sslmode=disable"
    )
    changed = restore_drill._with_dbname(url, "memory_bank_drill_1")
    assert changed.startswith("postgresql+psycopg://mb_app:secret@127.0.0.1:15432/")
    assert "/memory_bank_drill_1?" in changed
    assert restore_drill._conninfo_for_url(url).startswith("postgresql://")


def test_snapshot_formal_counts_tables_and_live_collection(monkeypatch):
    executed: list[str] = []

    class FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str) -> None:
            executed.append(sql)

        def fetchone(self):
            if "sessions" in executed[-1] and "starts_with" in executed[-1]:
                return (0,)
            return (7,)

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return FakeCursor()

    class FakeClient:
        def query(self, **kwargs):
            return [{"pk": 1}, {"pk": 2}]

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        restore_drill, "_admin_connect", lambda _cfg, _db="postgres": FakeConn()
    )
    monkeypatch.setattr("app.clients.make_milvus_client", lambda _cfg: FakeClient())
    before = restore_drill._snapshot_formal(
        SimpleNamespace(milvus_collection="memory_bank_chunks")
    )
    assert before["counts"] == {table: 7 for table in restore_drill.DRILL_TABLES}
    assert before["live_collection_entities"] == 2
    assert before["eval_or_drill_sessions"] == 0
    assert any("starts_with" in sql for sql in executed)
    after = restore_drill._snapshot_formal(
        SimpleNamespace(milvus_collection="memory_bank_chunks")
    )
    assert after == before


def test_alembic_version_missing_returns_none_without_raising(monkeypatch):
    @contextlib.contextmanager
    def failing_connect(_url):
        raise RuntimeError("no db")
        yield  # pragma: no cover

    monkeypatch.setattr(restore_drill.psycopg, "connect", failing_connect)
    assert restore_drill._alembic_version_for_url("postgresql://u:p@h/db") is None


def test_drill_report_carries_milestone_checks_and_formats_summary(tmp_path):
    report = restore_drill.DrillReport(
        run_id="20261217-120000",
        dump_path=str(tmp_path / "memory-bank-20261217-120000.dump"),
        dump_bytes=123,
        synthetic_fixture=True,
        source_db="memory_bank_drill_1_src",
        target_db="memory_bank_drill_1_dst",
        baseline_collection="memory_bank_chunks_drill_1_base",
        target_collection="memory_bank_chunks_drill_1_rest",
        source_counts={"turns": 1},
        restored_counts={"turns": 1},
        alembic_head="head1",
        source_alembic_version="head1",
        target_alembic_version="head1",
        source_rebuild={"chunks": 1, "active_facts": 1, "milvus": {}},
        target_rebuild={"chunks": 1, "active_facts": 1, "milvus": {}},
        eval_baseline_path="data/eval/base.json",
        eval_restored_path="data/eval/restored.json",
        eval_diff=[],
        regressions={"fact_81": {"passed": True}},
        formal_before={"counts": {}},
        formal_after={"counts": {}},
        formal_unchanged=True,
        cleanup={"db:memory_bank_drill_1_src": "dropped"},
        kept_temp=False,
        passed=True,
        milestone_checks={"counts_equal": True, "alembic_head_equal": True},
        notes=[],
    )
    text = restore_drill.format_drill_report(report)
    assert "dump" in text
    assert "eval diff 条数：0" in text
    assert "fact_81=PASS" in text
    assert "counts_equal=True" in text
    assert "正式库/正式 collection 前后一致：True" in text
    assert "passed=True" in text


def test_parse_dump_timestamp_rejects_invalid_and_orders(monkeypatch, tmp_path):
    # 复用 backup 的命名解析规则：只接受合法时间戳
    valid = tmp_path / "memory-bank-20261217-120000.dump"
    valid.write_bytes(b"x")
    invalid = tmp_path / "memory-bank-20261217-250000.dump"
    invalid.write_bytes(b"x")
    assert restore_drill.select_latest_dump(tmp_path) == valid
    assert restore_drill.backup_module._parse_backup_timestamp(invalid) is None
    assert restore_drill.backup_module._parse_backup_timestamp(valid) == datetime(
        2026, 12, 17, 12, 0, 0
    )
