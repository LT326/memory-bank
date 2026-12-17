"""backup.py 纯单测（T6.5：命名/保留策略/原子写/dump/JSON/CLI/启动备份失败不影响启动）。

全部 mock 外部依赖（subprocess / psycopg / docker），不读 `.env`、不连服务。
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import backup


def _cfg(tmp_path: Path, **overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "backup_dir": str(tmp_path),
        "backup_keep_days": 14,
        "backup_keep_recent": 10,
        "database_url": "postgresql+psycopg://user:pass@127.0.0.1:15432/memory_bank",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _name(tmp_path: Path, name: str) -> Path:
    return tmp_path / name


def test_backup_filename_pattern_matches_only_own_files(tmp_path):
    valid_dump = _name(tmp_path, "memory-bank-20261217-120000.dump")
    valid_json = _name(tmp_path, "memory-bank-20261217-120000.json")
    invalid = _name(tmp_path, "memory-bank-20261399-120000.dump")
    other = _name(tmp_path, "notes.txt")
    assert backup._is_managed_backup_file(valid_dump)
    assert backup._is_managed_backup_file(valid_json)
    assert not backup._is_managed_backup_file(invalid)
    assert not backup._is_managed_backup_file(other)


def test_select_retention_daily_and_recent_union_with_pairs(tmp_path):
    files = [
        _name(tmp_path, "memory-bank-20261210-090000.dump"),
        _name(tmp_path, "memory-bank-20261210-090000.json"),
        _name(tmp_path, "memory-bank-20261215-080000.dump"),
        _name(tmp_path, "memory-bank-20261215-080000.json"),
        _name(tmp_path, "memory-bank-20261215-180000.dump"),
        _name(tmp_path, "memory-bank-20261215-180000.json"),
        _name(tmp_path, "memory-bank-20261216-120000.json"),
        _name(tmp_path, "memory-bank-20261217-090000.dump"),
        _name(tmp_path, "memory-bank-20261217-090000.json"),
        _name(tmp_path, "memory-bank-20261217-150000.dump"),
        _name(tmp_path, "memory-bank-20261217-150000.json"),
        _name(tmp_path, "memory-bank-20261101-010000.dump"),
        _name(tmp_path, "notes.txt"),
        _name(tmp_path, "memory-bank-20261399-000000.dump"),
    ]
    now = datetime(2026, 12, 17, 16, 0)
    plan = backup.select_retention(files, now, keep_days=3, keep_recent=2)
    # 最近 3 天每天最后一份：15 日 180000、16 日 120000、17 日 150000；最近 2 次：17 日 150000、17 日 090000
    keep = set(plan.keep_names)
    delete = set(plan.delete_names)
    assert keep == {
        "memory-bank-20261215-180000.dump",
        "memory-bank-20261215-180000.json",
        "memory-bank-20261216-120000.json",
        "memory-bank-20261217-090000.dump",
        "memory-bank-20261217-090000.json",
        "memory-bank-20261217-150000.dump",
        "memory-bank-20261217-150000.json",
    }
    assert delete == {
        "memory-bank-20261101-010000.dump",
        "memory-bank-20261210-090000.dump",
        "memory-bank-20261210-090000.json",
        "memory-bank-20261215-080000.dump",
        "memory-bank-20261215-080000.json",
    }
    assert "notes.txt" not in keep | delete
    assert "memory-bank-20261399-000000.dump" not in keep | delete


def test_select_retention_same_day_and_keep_recent_smaller_than_days(tmp_path):
    files = [
        _name(tmp_path, f"memory-bank-2026121{day}-100000.dump") for day in (4, 5, 6, 7)
    ] + [
        _name(tmp_path, "memory-bank-20261217-090000.dump"),
        _name(tmp_path, "memory-bank-20261217-110000.dump"),
        _name(tmp_path, "memory-bank-20261217-130000.dump"),
    ]
    now = datetime(2026, 12, 17, 14, 0)
    plan = backup.select_retention(files, now, keep_days=5, keep_recent=1)
    assert plan.keep_names == (
        "memory-bank-20261214-100000.dump",
        "memory-bank-20261215-100000.dump",
        "memory-bank-20261216-100000.dump",
        "memory-bank-20261217-130000.dump",
    )
    assert plan.delete_names == (
        "memory-bank-20261217-090000.dump",
        "memory-bank-20261217-100000.dump",
        "memory-bank-20261217-110000.dump",
    )
    with pytest.raises(ValueError):
        backup.select_retention(files, now, keep_days=-1, keep_recent=1)
    with pytest.raises(ValueError):
        backup.select_retention(files, now, keep_days=1, keep_recent=-1)


def test_atomic_write_success_and_failure_cleanup(tmp_path, monkeypatch):
    dest = tmp_path / "memory-bank-20261217-120000.dump"
    backup._atomic_write_bytes(dest, b"payload")
    assert dest.read_bytes() == b"payload"
    assert [path.name for path in tmp_path.iterdir()] == [dest.name]

    failed_dest = tmp_path / "memory-bank-20261217-130000.dump"

    def fail_replace(_src, _dst):
        raise OSError("replace failed")

    monkeypatch.setattr(backup.os, "replace", fail_replace)
    with pytest.raises(OSError):
        backup._atomic_write_bytes(failed_dest, b"data")
    assert not failed_dest.exists()
    assert not any(
        path.name.startswith(f".{failed_dest.name}") for path in tmp_path.iterdir()
    )

    monkeypatch.undo()
    backup._atomic_write_text(failed_dest, "你好")
    assert failed_dest.read_text(encoding="utf-8") == "你好"


def test_dump_postgres_success_command_and_atomic_write(tmp_path, monkeypatch):
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(list(command))
        return SimpleNamespace(returncode=0, stdout=b"PGDMP-DATA", stderr=b"")

    monkeypatch.setattr(backup.subprocess, "run", fake_run)
    dest = tmp_path / "memory-bank-20261217-120000.dump"
    size = backup.dump_postgres(dest, _cfg(tmp_path))
    assert size == len(b"PGDMP-DATA")
    assert dest.read_bytes() == b"PGDMP-DATA"
    assert calls == [
        [
            "docker",
            "exec",
            "mb-postgres",
            "pg_dump",
            "-U",
            "memory_bank",
            "-Fc",
            "memory_bank",
        ]
    ]
    assert not any(
        name.startswith(".memory-bank") for name in [p.name for p in tmp_path.iterdir()]
    )


def test_dump_postgres_failure_paths(tmp_path, monkeypatch):
    dest = tmp_path / "memory-bank-20261217-120000.dump"

    monkeypatch.setattr(
        backup.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout=b"", stderr=b"boom"),
    )
    with pytest.raises(backup.BackupError):
        backup.dump_postgres(dest, _cfg(tmp_path))
    assert not dest.exists()

    def missing_docker(*args, **kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(backup.subprocess, "run", missing_docker)
    with pytest.raises(backup.BackupError):
        backup.dump_postgres(dest, _cfg(tmp_path))
    assert not dest.exists()

    monkeypatch.setattr(
        backup.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout=b"", stderr=b""),
    )
    with pytest.raises(backup.BackupError):
        backup.dump_postgres(dest, _cfg(tmp_path))
    assert not dest.exists()


class _FakeCursor:
    def __init__(self, rows_by_table, executed=None):
        self.rows_by_table = rows_by_table
        self.current = []
        self.executed = executed if executed is not None else []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql):
        self.executed.append(sql)
        for marker, rows in self.rows_by_table.items():
            if marker in sql:
                self.current = list(rows)
                return
        self.current = []

    def fetchall(self):
        return list(self.current)


class _FakeConn:
    def __init__(self, rows_by_table):
        self.rows_by_table = rows_by_table
        self.closed = False
        self.executed: list[str] = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self):
        return _FakeCursor(self.rows_by_table, self.executed)

    def close(self):
        self.closed = True


def _export_fixture_rows():
    stamp = datetime(2026, 12, 17, 12, 0)
    return {
        "FROM facts": [
            (
                1,
                "user",
                "likes",
                "香蕉",
                "active",
                None,
                None,
                10,
                "我喜欢香蕉",
                stamp,
                stamp,
                stamp,
                1,
                None,
                0,
            ),
            (
                2,
                "user",
                "likes",
                "苹果",
                "retracted",
                stamp,
                None,
                11,
                "我不吃苹果",
                stamp,
                stamp,
                stamp,
                0,
                stamp,
                0,
            ),
        ],
        "FROM turns": [(10, 5, 1, stamp)],
        "FROM messages": [
            (100, 10, "user", "你好", None, stamp),
            (101, 10, "assistant", "你好呀", None, stamp),
        ],
        "FROM summaries": [(1, 5, 1, 1, 4, "话题", "未决", "轻松", False, None, stamp)],
        "FROM reflections": [(1, 5, 1, 1, 10, "画像内容", False, None, stamp)],
    }


def test_export_json_writes_four_keys_and_nested_messages(tmp_path, monkeypatch):
    fake_conn = _FakeConn(_export_fixture_rows())
    connect_calls: list[tuple[str, dict]] = []

    def fake_connect(dns, **kwargs):
        connect_calls.append((dns, kwargs))
        return fake_conn

    monkeypatch.setattr(backup.psycopg, "connect", fake_connect)
    dest = tmp_path / "memory-bank-20261217-120000.json"
    counts = backup.export_json(dest, _cfg(tmp_path))
    assert connect_calls and connect_calls[0][1].get("connect_timeout") == 10
    assert fake_conn.executed[0] == (
        "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"
    )
    assert fake_conn.executed[1].startswith("SELECT id, subject, predicate")
    assert counts == {"facts": 2, "turns": 1, "summaries": 1, "reflections": 1}
    payload = json.loads(dest.read_text(encoding="utf-8"))
    assert set(payload) == {
        "schema_version",
        "exported_at",
        "facts",
        "turns",
        "summaries",
        "reflections",
    }
    assert payload["schema_version"] == 1
    assert payload["facts"][1]["status"] == "retracted"
    assert len(payload["turns"][0]["messages"]) == 2
    assert payload["turns"][0]["messages"][0]["role"] == "user"
    assert payload["summaries"][0]["topic"] == "话题"
    assert payload["reflections"][0]["content"] == "画像内容"
    assert "T12:00:00" in payload["facts"][0]["created_at"]
    assert not any(path.name.endswith(".tmp") for path in tmp_path.iterdir())


def test_export_json_connection_or_query_failure_raises(tmp_path, monkeypatch):
    dest = tmp_path / "memory-bank-20261217-120000.json"

    def fail_connect(_dns):
        raise RuntimeError("pg down")

    monkeypatch.setattr(backup.psycopg, "connect", fail_connect)
    with pytest.raises(backup.BackupError):
        backup.export_json(dest, _cfg(tmp_path))
    assert not dest.exists()

    class BrokenCursor(_FakeCursor):
        def execute(self, sql):
            raise RuntimeError("query failed")

    fake_conn = _FakeConn({})
    monkeypatch.setattr(backup.psycopg, "connect", lambda _dns, **_kwargs: fake_conn)
    monkeypatch.setattr(fake_conn, "cursor", lambda: BrokenCursor({}))
    with pytest.raises(backup.BackupError):
        backup.export_json(dest, _cfg(tmp_path))
    assert not dest.exists()


def test_run_backup_normal_dryrun_and_skip_flags(tmp_path, monkeypatch):
    calls: list[str] = []

    def fake_dump(dest, cfg):
        calls.append("dump")
        dest.write_bytes(b"DUMP")
        return 4

    def fake_json(dest, cfg):
        calls.append("json")
        dest.write_text('{"facts": []}', encoding="utf-8")
        return {"facts": 0, "turns": 0, "summaries": 0, "reflections": 0}

    monkeypatch.setattr(backup, "dump_postgres", fake_dump)
    monkeypatch.setattr(backup, "export_json", fake_json)
    cfg = _cfg(tmp_path)

    report = asyncio.run(backup.run_backup(cfg=cfg, trigger="manual"))
    assert calls == ["dump", "json"]
    assert len(report.created_files) == 2
    assert report.dump_bytes == 4
    assert report.json_counts["facts"] == 0
    assert report.dump_path is not None and report.dump_path.exists()
    assert report.json_path is not None and report.json_path.exists()
    assert set(report.retention.keep_names) == {
        report.dump_path.name,
        report.json_path.name,
    }
    assert report.deleted_files == ()

    calls.clear()
    dry = asyncio.run(backup.run_backup(cfg=cfg, trigger="startup", dry_run=True))
    assert calls == []
    assert dry.dry_run and dry.created_files == ()
    assert len(dry.planned_files) == 2
    assert all(not path.exists() for path in dry.planned_files)
    assert set(dry.retention.keep_names) >= {path.name for path in dry.planned_files}

    calls.clear()
    only_json = asyncio.run(backup.run_backup(cfg=cfg, skip_dump=True))
    assert calls == ["json"]
    assert only_json.dump_path is None and only_json.json_path is not None
    assert only_json.skipped_dump and not only_json.skipped_json

    calls.clear()
    only_dump = asyncio.run(backup.run_backup(cfg=cfg, skip_json=True))
    assert calls == ["dump"]
    assert only_dump.json_path is None and only_dump.dump_path is not None
    assert only_dump.skipped_json

    with pytest.raises(ValueError):
        asyncio.run(backup.run_backup(cfg=cfg, trigger="bogus"))


def test_run_backup_applies_retention_and_preserves_unknown_files(
    tmp_path, monkeypatch
):
    old_dump = _name(tmp_path, "memory-bank-20250101-010000.dump")
    old_json = _name(tmp_path, "memory-bank-20250101-010000.json")
    unknown = _name(tmp_path, "manual-notes.txt")
    old_dump.write_bytes(b"old")
    old_json.write_text("{}", encoding="utf-8")
    unknown.write_text("keep me", encoding="utf-8")
    monkeypatch.setattr(
        backup,
        "dump_postgres",
        lambda dest, cfg: (dest.write_bytes(b"new"), 3)[1],
    )
    monkeypatch.setattr(
        backup,
        "export_json",
        lambda dest, cfg: (
            dest.write_text("{}", encoding="utf-8"),
            {"facts": 0, "turns": 0, "summaries": 0, "reflections": 0},
        )[1],
    )
    cfg = _cfg(tmp_path, backup_keep_days=1, backup_keep_recent=1)
    dry = asyncio.run(backup.run_backup(cfg=cfg, dry_run=True))
    assert old_dump.exists() and old_json.exists()
    assert {old_dump.name, old_json.name} <= set(dry.retention.delete_names)
    assert dry.deleted_files == ()

    report = asyncio.run(backup.run_backup(cfg=cfg))
    assert old_dump not in [path for path in tmp_path.iterdir()]
    assert old_json not in [path for path in tmp_path.iterdir()]
    assert unknown.exists()
    assert {old_dump.name, old_json.name} <= {
        path.name for path in report.deleted_files
    }
    with pytest.raises(ValueError):
        asyncio.run(
            backup.run_backup(
                cfg=_cfg(tmp_path, backup_keep_days=0, backup_keep_recent=0)
            )
        )


def test_cli_parser_and_failure_exit(monkeypatch, capsys):
    args = backup.build_parser().parse_args(
        ["--trigger", "manual", "--skip-dump", "--dry-run"]
    )
    assert args.trigger == "manual"
    assert args.skip_dump and not args.skip_json and args.dry_run

    async def boom(**kwargs):
        raise backup.BackupError("disk full")

    monkeypatch.setattr(backup, "run_backup", boom)
    assert backup.main(["--dry-run"]) == 1
    output = capsys.readouterr().out
    assert "备份失败" in output and "disk full" in output


def test_startup_backup_failure_only_logs_warning(monkeypatch, caplog):
    from app import main as main_module

    async def boom(**kwargs):
        raise RuntimeError("backup broken")

    monkeypatch.setattr(backup, "run_backup", boom)
    with caplog.at_level(logging.WARNING, logger="app.main"):
        asyncio.run(main_module._run_startup_backup(SimpleNamespace()))
    assert any(
        "startup backup failed" in record.getMessage() for record in caplog.records
    )


def test_startup_backup_success_logs_info(monkeypatch, caplog):
    from app import main as main_module

    calls: list[dict[str, object]] = []

    async def ok(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(created_files=(Path("a"), Path("b")), deleted_files=())

    monkeypatch.setattr(backup, "run_backup", ok)
    with caplog.at_level(logging.INFO, logger="app.main"):
        asyncio.run(main_module._run_startup_backup(SimpleNamespace()))
    assert calls and calls[0]["trigger"] == "startup"
    assert any("startup backup" in record.getMessage() for record in caplog.records)
