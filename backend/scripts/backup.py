"""PostgreSQL 备份：pg_dump -Fc + 四表 JSON 导出 + 按天与最近 N 次保留（方案 §10.3，V76）。

用法（工作目录 `backend/`）：

    uv run python scripts/backup.py --trigger manual
    uv run python scripts/backup.py --trigger manual --dry-run
    uv run python scripts/backup.py --skip-dump
    uv run python scripts/backup.py --skip-json

- 主备份：在 `mb-postgres` 容器内以管理员 `memory_bank` 执行 `pg_dump -U memory_bank -Fc memory_bank`
  （镜像内 pg_dump 16.16 与库版本一致），原子写入
  `BACKUP_DIR/memory-bank-<YYYYmmdd-HHMMSS>.dump`；
- JSON 导出：同时间戳 `memory-bank-<YYYYmmdd-HHMMSS>.json`，顶层含 `schema_version` / `exported_at` /
  `facts`（全 status）/ `turns`（含嵌套 messages）/ `summaries` / `reflections`，原子写入；
- 保留策略：最近 `BACKUP_KEEP_DAYS` 天内每天最后一份 ∪ 最近 `BACKUP_KEEP_RECENT` 次运行；
  同时间戳 dump/json 成对同进退；只处理自有命名模式文件，不删目录内其它文件；
- 启动自动备份由 `app.main` lifespan 以 `trigger="startup"` 调度为后台任务，异常只告警。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg

from app.config import REPO_ROOT, Settings, get_settings

logger = logging.getLogger(__name__)

BACKUP_CONTAINER = "mb-postgres"
BACKUP_ADMIN_USER = "memory_bank"
BACKUP_DB = "memory_bank"
BACKUP_TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S"
BACKUP_FILE_RE = re.compile(r"^memory-bank-(\d{8}-\d{6})\.(dump|json)$")
BACKUP_SCHEMA_VERSION = 1

FACT_COLUMNS = (
    "id",
    "subject",
    "predicate",
    "object",
    "status",
    "retracted_at",
    "supersedes_id",
    "evidence_turn_id",
    "evidence_quote",
    "created_at",
    "updated_at",
    "last_confirmed_at",
    "confirm_count",
    "last_recalled_at",
    "recall_count",
)
TURN_COLUMNS = ("id", "session_id", "turn_index", "created_at")
MESSAGE_COLUMNS = (
    "id",
    "turn_id",
    "role",
    "content",
    "reasoning_content",
    "created_at",
)
SUMMARY_COLUMNS = (
    "id",
    "session_id",
    "version",
    "range_start",
    "range_end",
    "topic",
    "open_items",
    "tone",
    "stale",
    "stale_reason",
    "created_at",
)
REFLECTION_COLUMNS = (
    "id",
    "session_id",
    "version",
    "range_start",
    "range_end",
    "content",
    "stale",
    "stale_reason",
    "created_at",
)


class BackupError(RuntimeError):
    """备份失败（docker/pg_dump 不可用或导出/写入失败）。"""


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Path, ...]
    delete: tuple[Path, ...]

    @property
    def keep_names(self) -> tuple[str, ...]:
        return tuple(path.name for path in self.keep)

    @property
    def delete_names(self) -> tuple[str, ...]:
        return tuple(path.name for path in self.delete)


@dataclass(frozen=True)
class BackupReport:
    trigger: str
    timestamp: str
    backup_dir: Path
    dry_run: bool
    dump_path: Path | None
    json_path: Path | None
    planned_files: tuple[Path, ...]
    created_files: tuple[Path, ...]
    deleted_files: tuple[Path, ...]
    dump_bytes: int
    json_counts: dict[str, int]
    skipped_dump: bool
    skipped_json: bool
    retention: RetentionPlan


def _parse_backup_timestamp(path: Path) -> datetime | None:
    match = BACKUP_FILE_RE.match(path.name)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), BACKUP_TIMESTAMP_FORMAT)
    except ValueError:
        return None


def _is_managed_backup_file(path: Path) -> bool:
    return _parse_backup_timestamp(path) is not None


def select_retention(
    files: Sequence[Path],
    now: datetime,
    keep_days: int,
    keep_recent: int,
) -> RetentionPlan:
    """V76 保留策略：最近 keep_days 天每天最后一份 ∪ 最近 keep_recent 次运行。

    只处理命名匹配 `memory-bank-<YYYYmmdd-HHMMSS>.(dump|json)` 的文件；同一时间戳的
    dump/json 视为同一次运行、同进退；目录内其它文件不出现在 plan 中（不会被删）。
    """
    if keep_days < 0 or keep_recent < 0:
        raise ValueError("keep_days 与 keep_recent 必须 >= 0")
    runs: dict[str, list[Path]] = {}
    timestamps: dict[str, datetime] = {}
    for path in files:
        parsed = _parse_backup_timestamp(path)
        if parsed is None:
            continue
        match = BACKUP_FILE_RE.match(path.name)
        assert match is not None
        stamp = match.group(1)
        runs.setdefault(stamp, []).append(path)
        timestamps[stamp] = parsed

    daily_keep: set[str] = set()
    if keep_days > 0 and timestamps:
        cutoff = now.date() - timedelta(days=keep_days - 1)
        by_day: dict[Any, list[str]] = {}
        for stamp, stamp_dt in timestamps.items():
            stamp_day = stamp_dt.date()
            if cutoff <= stamp_day <= now.date():
                by_day.setdefault(stamp_day, []).append(stamp)
        for day_stamps in by_day.values():
            daily_keep.add(max(day_stamps, key=lambda item: timestamps[item]))

    recent_keep: set[str] = set()
    if keep_recent > 0:
        ordered = sorted(timestamps, key=lambda item: timestamps[item], reverse=True)
        recent_keep = set(ordered[:keep_recent])

    keep_stamps = daily_keep | recent_keep
    keep_files: list[Path] = []
    delete_files: list[Path] = []
    for stamp, stamp_files in runs.items():
        target = keep_files if stamp in keep_stamps else delete_files
        target.extend(stamp_files)
    return RetentionPlan(
        keep=tuple(sorted(keep_files, key=lambda path: path.name)),
        delete=tuple(sorted(delete_files, key=lambda path: path.name)),
    )


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(f".{dest.name}.tmp-{os.getpid()}")
    try:
        with temp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, dest)
    except BaseException:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_text(dest: Path, text: str) -> None:
    _atomic_write_bytes(dest, text.encode("utf-8"))


def _safe_stderr(value: bytes | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = value
    return " ".join(text.split())[:300]


def dump_postgres(dest: Path, cfg: Settings) -> int:
    """在 mb-postgres 容器内执行 pg_dump -Fc，原子写入 dest，返回字节数。"""
    del (
        cfg
    )  # V76：备份固定使用容器内管理员 memory_bank（本地 socket 信任），不读应用连接
    command = [
        "docker",
        "exec",
        BACKUP_CONTAINER,
        "pg_dump",
        "-U",
        BACKUP_ADMIN_USER,
        "-Fc",
        BACKUP_DB,
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            check=False,
            timeout=300,
        )
    except FileNotFoundError as exc:
        logger.warning("pg_dump 失败：docker 不可用")
        raise BackupError("docker 不可用，无法执行 pg_dump") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("pg_dump 执行失败：%s", type(exc).__name__)
        raise BackupError(f"pg_dump 执行失败：{type(exc).__name__}") from exc
    if result.returncode != 0:
        detail = _safe_stderr(result.stderr)
        logger.warning("pg_dump 返回码 %s：%s", result.returncode, detail)
        raise BackupError(f"pg_dump 失败（returncode={result.returncode}）：{detail}")
    data = result.stdout or b""
    if not data:
        logger.warning("pg_dump 输出为空")
        raise BackupError("pg_dump 输出为空")
    try:
        _atomic_write_bytes(dest, data)
    except OSError as exc:
        logger.warning("备份写入失败：%s", type(exc).__name__)
        raise BackupError(f"备份写入失败：{type(exc).__name__}") from exc
    return len(data)


def _conninfo(url: str) -> str:
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


def _json_default(value: Any) -> Any:
    if isinstance(value, (datetime,)):
        return value.isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _rows_as_dicts(
    rows: Sequence[Sequence[Any]], columns: Sequence[str]
) -> list[dict[str, Any]]:
    return [dict(zip(columns, row, strict=True)) for row in rows]


def _fetch_export_tables(cfg: Settings) -> dict[str, list[dict[str, Any]]]:
    try:
        conn = psycopg.connect(_conninfo(cfg.database_url), connect_timeout=10)
    except Exception as exc:
        logger.warning("JSON 导出连接失败：%s", type(exc).__name__)
        raise BackupError(f"JSON 导出连接失败：{type(exc).__name__}") from exc
    try:
        with conn, conn.cursor() as cur:
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            cur.execute(f"SELECT {', '.join(FACT_COLUMNS)} FROM facts ORDER BY id")
            facts = _rows_as_dicts(cur.fetchall(), FACT_COLUMNS)
            cur.execute(f"SELECT {', '.join(TURN_COLUMNS)} FROM turns ORDER BY id")
            turns = _rows_as_dicts(cur.fetchall(), TURN_COLUMNS)
            cur.execute(
                f"SELECT {', '.join(MESSAGE_COLUMNS)} FROM messages "
                "ORDER BY turn_id, id"
            )
            messages = _rows_as_dicts(cur.fetchall(), MESSAGE_COLUMNS)
            cur.execute(
                f"SELECT {', '.join(SUMMARY_COLUMNS)} FROM summaries ORDER BY id"
            )
            summaries = _rows_as_dicts(cur.fetchall(), SUMMARY_COLUMNS)
            cur.execute(
                f"SELECT {', '.join(REFLECTION_COLUMNS)} FROM reflections ORDER BY id"
            )
            reflections = _rows_as_dicts(cur.fetchall(), REFLECTION_COLUMNS)
    except BackupError:
        raise
    except Exception as exc:
        logger.warning("JSON 导出查询失败：%s", type(exc).__name__)
        raise BackupError(f"JSON 导出查询失败：{type(exc).__name__}") from exc
    finally:
        close = getattr(conn, "close", None)
        if callable(close):
            close()
    messages_by_turn: dict[Any, list[dict[str, Any]]] = {}
    for message in messages:
        messages_by_turn.setdefault(message["turn_id"], []).append(message)
    for turn in turns:
        turn["messages"] = messages_by_turn.get(turn["id"], [])
    return {
        "facts": facts,
        "turns": turns,
        "summaries": summaries,
        "reflections": reflections,
    }


def export_json(dest: Path, cfg: Settings) -> dict[str, int]:
    """导出 facts / turns（含 messages）/ summaries / reflections 到 JSON，返回各表行数。"""
    tables = _fetch_export_tables(cfg)
    exported_at = datetime.now().astimezone().isoformat(timespec="seconds")
    payload: dict[str, Any] = {
        "schema_version": BACKUP_SCHEMA_VERSION,
        "exported_at": exported_at,
        **tables,
    }
    try:
        text = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=_json_default,
        )
        _atomic_write_text(dest, text + "\n")
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("JSON 导出写入失败：%s", type(exc).__name__)
        raise BackupError(f"JSON 导出写入失败：{type(exc).__name__}") from exc
    return {
        key: len(tables[key]) for key in ("facts", "turns", "summaries", "reflections")
    }


def _resolve_backup_dir(raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def _run_backup_sync(
    cfg: Settings,
    *,
    trigger: str,
    skip_dump: bool,
    skip_json: bool,
    dry_run: bool,
) -> BackupReport:
    if trigger not in ("manual", "startup"):
        raise ValueError(f"未知 trigger：{trigger}")
    if cfg.backup_keep_days < 0 or cfg.backup_keep_recent < 0:
        raise ValueError("BACKUP_KEEP_DAYS 与 BACKUP_KEEP_RECENT 必须 >= 0")
    if cfg.backup_keep_days == 0 and cfg.backup_keep_recent == 0:
        raise ValueError("保留策略不能同时为 0（会立即删除新备份）")
    backup_dir = _resolve_backup_dir(cfg.backup_dir)
    now = datetime.now()
    timestamp = now.strftime(BACKUP_TIMESTAMP_FORMAT)
    while (backup_dir / f"memory-bank-{timestamp}.dump").exists() or (
        backup_dir / f"memory-bank-{timestamp}.json"
    ).exists():
        now += timedelta(seconds=1)
        timestamp = now.strftime(BACKUP_TIMESTAMP_FORMAT)
    dump_path = None if skip_dump else backup_dir / f"memory-bank-{timestamp}.dump"
    json_path = None if skip_json else backup_dir / f"memory-bank-{timestamp}.json"
    planned_files = tuple(path for path in (dump_path, json_path) if path is not None)

    if not dry_run:
        backup_dir.mkdir(parents=True, exist_ok=True)
    dump_bytes = 0
    json_counts: dict[str, int] = {}
    created_files: list[Path] = []
    if not dry_run:
        if dump_path is not None:
            dump_bytes = dump_postgres(dump_path, cfg)
            created_files.append(dump_path)
        if json_path is not None:
            json_counts = export_json(json_path, cfg)
            created_files.append(json_path)

    managed_files = set()
    if backup_dir.exists():
        for child in backup_dir.iterdir():
            if child.is_file() and _is_managed_backup_file(child):
                managed_files.add(child)
    if dry_run:
        managed_files.update(planned_files)
    retention = select_retention(
        sorted(managed_files, key=lambda path: path.name),
        now,
        cfg.backup_keep_days,
        cfg.backup_keep_recent,
    )
    deleted_files: list[Path] = []
    if not dry_run:
        for path in retention.delete:
            try:
                path.unlink(missing_ok=True)
                deleted_files.append(path)
            except OSError as exc:
                logger.warning("删除过期备份失败 %s：%s", path.name, type(exc).__name__)
    report = BackupReport(
        trigger=trigger,
        timestamp=timestamp,
        backup_dir=backup_dir,
        dry_run=dry_run,
        dump_path=dump_path,
        json_path=json_path,
        planned_files=planned_files,
        created_files=tuple(created_files),
        deleted_files=tuple(deleted_files),
        dump_bytes=dump_bytes,
        json_counts=json_counts,
        skipped_dump=skip_dump,
        skipped_json=skip_json,
        retention=retention,
    )
    logger.info(
        "backup trigger=%s dry_run=%s dump_bytes=%d json_counts=%s keep=%d delete=%d",
        trigger,
        dry_run,
        dump_bytes,
        json_counts,
        len(retention.keep),
        len(retention.delete),
    )
    return report


async def run_backup(
    cfg: Settings | None = None,
    *,
    trigger: str = "manual",
    skip_dump: bool = False,
    skip_json: bool = False,
    dry_run: bool = False,
) -> BackupReport:
    settings = cfg or get_settings()
    return await asyncio.to_thread(
        _run_backup_sync,
        settings,
        trigger=trigger,
        skip_dump=skip_dump,
        skip_json=skip_json,
        dry_run=dry_run,
    )


def format_backup_report(report: BackupReport) -> str:
    mode = "DRY-RUN（未写入）" if report.dry_run else "manual/startup"
    lines = [
        f"=== 备份报告（trigger={report.trigger}, {mode}, timestamp={report.timestamp}）===",
        f"备份目录：{report.backup_dir}",
    ]
    if report.dry_run:
        for path in report.planned_files:
            lines.append(f"  将创建：{path.name}")
    else:
        for path in report.created_files:
            if path == report.dump_path:
                lines.append(f"  dump：{path}（{report.dump_bytes} bytes）")
            else:
                lines.append(f"  json：{path}（四键计数 {report.json_counts}）")
        if not report.created_files:
            lines.append("  未创建文件（skip_dump/skip_json）")
    lines.append(
        "保留计划："
        f"keep={[path.name for path in report.retention.keep]} "
        f"delete={[path.name for path in report.retention.delete]}"
    )
    if report.dry_run:
        lines.append("dry-run：未删除任何文件")
    else:
        lines.append(f"已删除：{[path.name for path in report.deleted_files]}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Memory Bank PostgreSQL 备份")
    parser.add_argument(
        "--trigger",
        choices=("manual", "startup"),
        default="manual",
        help="备份触发来源（默认 manual）",
    )
    parser.add_argument("--skip-dump", action="store_true", help="跳过 pg_dump")
    parser.add_argument("--skip-json", action="store_true", help="跳过 JSON 导出")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不写不删")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        report = asyncio.run(
            run_backup(
                trigger=args.trigger,
                skip_dump=args.skip_dump,
                skip_json=args.skip_json,
                dry_run=args.dry_run,
            )
        )
    except Exception as exc:  # noqa: BLE001 - CLI 友好退出
        print(f"备份失败：{type(exc).__name__}: {exc}")
        return 1
    print(format_backup_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
