"""T6.6 恢复演练：临时库 pg_restore + 确定性 eval 一致 + Milvus 从 PG 重建（§10.3，V77）。

用法（工作目录 `backend/`）：

    uv run python scripts/restore_drill.py [--dump <path>] [--keep-temp]

演练流程（默认不触碰正式库 memory_bank 与正式 Milvus collection）：
1. 若未指定 `--dump`：在临时源库 `memory_bank_drill_<ts>_src` 中灌入 T6.1 dev 语料的
   确定性夹具（无 LLM：turns/messages/facts/summaries/reflections），用容器内 `pg_dump -Fc`
   导出为 `BACKUP_DIR/drill/memory-bank-drill-<ts>.dump`；记录各表行数为“备份前记录”；
   （若指定 `--dump`：把该 dump 恢复到源副本库作为“备份对应的数据状态”。）
2. 用临时 collection 从源库重建索引并跑确定性 eval 产出基线（存 `data/eval/`）。
3. 创建临时目标库 `memory_bank_drill_<ts>_dst`，`pg_restore` 恢复 dump；校验
   `alembic_version=head`、各表行数与备份前记录一致。
4. 用 `DATABASE_URL`/`MILVUS_COLLECTION` 环境变量覆盖复用 `scripts/rebuild.py --only index`
   在临时 collection 中重建 chunks + active facts；校验实体数与临时库一致
   （chunk=全部原文、fact=仅 active）；在临时库+临时 collection 上跑同一确定性 eval，与基线 diff=0。
5. `finally` 删除临时 collection 与临时库（临时连接强制断开）；`--keep-temp` 可保留排查。
   前后快照断言正式库各表行数与正式 collection 实体数未变。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import psycopg

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "eval"
for path in (str(BACKEND_DIR), str(EVAL_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import metrics as eval_metrics

from app.config import REPO_ROOT as CONFIG_REPO_ROOT
from scripts import backup as backup_module

logger = logging.getLogger(__name__)

ADMIN_ROLE = "memory_bank"
APP_ROLE = "mb_app"
CONTAINER = "mb-postgres"
DRILL_TITLE_PREFIX = "__drill__"
DRILL_TABLES = (
    "sessions",
    "turns",
    "messages",
    "chunks",
    "facts",
    "summaries",
    "reflections",
    "memory_jobs",
    "persona",
)


class DrillError(RuntimeError):
    """恢复演练失败。"""


@dataclass(frozen=True)
class DrillReport:
    run_id: str
    dump_path: str
    dump_bytes: int
    synthetic_fixture: bool
    source_db: str
    target_db: str
    baseline_collection: str
    target_collection: str
    source_counts: dict[str, int]
    restored_counts: dict[str, int]
    alembic_head: str
    source_alembic_version: str | None
    target_alembic_version: str | None
    source_rebuild: dict[str, int]
    target_rebuild: dict[str, int]
    eval_baseline_path: str
    eval_restored_path: str
    eval_diff: list[str]
    regressions: dict[str, Any]
    formal_before: dict[str, Any]
    formal_after: dict[str, Any]
    formal_unchanged: bool
    cleanup: dict[str, str]
    kept_temp: bool
    passed: bool
    milestone_checks: dict[str, bool] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _read_env_value(key: str) -> str:
    env_path = CONFIG_REPO_ROOT / ".env"
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        if name.strip() == key:
            return value.strip().strip('"').strip("'")
    raise DrillError(f".env 缺少 {key}")


def _admin_conninfo(cfg: Any, dbname: str = "postgres") -> dict[str, Any]:
    parts = urlsplit(
        cfg.database_url.replace("postgresql+psycopg://", "postgresql://", 1)
    )
    return {
        "host": parts.hostname or "127.0.0.1",
        "port": parts.port or 5432,
        "dbname": dbname,
        "user": ADMIN_ROLE,
        "password": _read_env_value("POSTGRES_PASSWORD"),
    }


def _admin_connect(cfg: Any, dbname: str = "postgres") -> psycopg.Connection:
    return psycopg.connect(**_admin_conninfo(cfg, dbname), autocommit=True)


def _conninfo_for_url(url: str) -> str:
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


def _with_dbname(url: str, dbname: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, dbname, parts.query, parts.fragment))


def _database_name_from_url(url: str) -> str:
    path = urlsplit(url).path.lstrip("/")
    return path.split("/")[0] or "memory_bank"


def make_temp_names(run_id: str) -> dict[str, str]:
    compact = run_id.replace("-", "")
    return {
        "source_db": f"memory_bank_drill_{compact}_src",
        "target_db": f"memory_bank_drill_{compact}_dst",
        "baseline_collection": f"memory_bank_chunks_drill_{compact}_base",
        "target_collection": f"memory_bank_chunks_drill_{compact}_rest",
    }


def select_latest_dump(backup_dir: Path) -> Path | None:
    """按文件名时间戳选最新 `memory-bank-<YYYYmmdd-HHMMSS>.dump`（忽略 json/非法名）。"""
    if not backup_dir.exists():
        return None
    candidates: list[tuple[datetime, Path]] = []
    for path in backup_dir.iterdir():
        if not path.is_file() or not path.name.endswith(".dump"):
            continue
        parsed = backup_module._parse_backup_timestamp(path)
        if parsed is not None:
            candidates.append((parsed, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1].name))
    return candidates[-1][1]


def compare_table_counts(expected: dict[str, int], actual: dict[str, int]) -> list[str]:
    diffs: list[str] = []
    for table in sorted(set(expected) | set(actual)):
        left = expected.get(table)
        right = actual.get(table)
        if left != right:
            diffs.append(f"{table}: 备份前={left} 恢复后={right}")
    return diffs


def diff_json(left: Any, right: Any, path: str = "") -> list[str]:
    """递归逐字段比较两份 eval 结果；返回差异路径列表（空列表即一致）。"""
    if type(left) is not type(right):
        return [
            f"{path or '$'}: 类型不同 {type(left).__name__} != {type(right).__name__}"
        ]
    if isinstance(left, dict):
        diffs: list[str] = []
        for key in sorted(set(left) | set(right)):
            child = f"{path}.{key}" if path else str(key)
            if key not in left:
                diffs.append(f"{child}: 仅恢复后存在")
            elif key not in right:
                diffs.append(f"{child}: 仅基线存在")
            else:
                diffs.extend(diff_json(left[key], right[key], child))
        return diffs
    if isinstance(left, list):
        if len(left) != len(right):
            return [f"{path or '$'}: 长度不同 {len(left)} != {len(right)}"]
        diffs = []
        for index, (a_item, b_item) in enumerate(zip(left, right, strict=True)):
            diffs.extend(diff_json(a_item, b_item, f"{path}[{index}]"))
        return diffs
    if left != right:
        return [f"{path or '$'}: {left!r} != {right!r}"]
    return []


def cleanup_temp_resources(
    *,
    collections: Sequence[str],
    databases: Sequence[str],
    drop_collection_fn: Callable[[str], None],
    drop_database_fn: Callable[[str], None],
) -> dict[str, str]:
    """清理编排：先删临时 collection 再删临时库；单项失败不阻断其余清理。"""
    results: dict[str, str] = {}
    for name in collections:
        try:
            drop_collection_fn(name)
            results[f"collection:{name}"] = "dropped"
        except Exception as exc:  # noqa: BLE001
            results[f"collection:{name}"] = f"error:{type(exc).__name__}"
    for name in databases:
        try:
            drop_database_fn(name)
            results[f"db:{name}"] = "dropped"
        except Exception as exc:  # noqa: BLE001
            results[f"db:{name}"] = f"error:{type(exc).__name__}"
    return results


def _alembic_head() -> str:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config(str(BACKEND_DIR / "alembic.ini"))
    head = ScriptDirectory.from_config(config).get_current_head()
    if head is None:
        raise DrillError("alembic 无 head revision")
    return str(head)


def cleanup_failures(cleanup: dict[str, str]) -> dict[str, str]:
    return {
        key: value for key, value in cleanup.items() if value not in ("dropped", "kept")
    }


def _ensure_temp_database_name(dbname: str, *, live_db: str | None = None) -> None:
    if not dbname.startswith("memory_bank_drill_"):
        raise DrillError(f"拒绝操作非演练临时库：{dbname}")
    if live_db is not None and dbname == live_db:
        raise DrillError(f"拒绝操作正式库：{dbname}")


def _create_database(cfg: Any, dbname: str) -> None:
    _ensure_temp_database_name(
        dbname, live_db=_database_name_from_url(cfg.database_url)
    )
    with _admin_connect(cfg) as conn, conn.cursor() as cur:
        cur.execute(
            psycopg.sql.SQL("CREATE DATABASE {} OWNER {}").format(
                psycopg.sql.Identifier(dbname), psycopg.sql.Identifier(APP_ROLE)
            )
        )


def _drop_database(cfg: Any, dbname: str, *, live_db: str | None = None) -> None:
    protected = live_db or _database_name_from_url(cfg.database_url)
    _ensure_temp_database_name(dbname, live_db=protected)
    with _admin_connect(cfg) as conn, conn.cursor() as cur:
        cur.execute(
            psycopg.sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(
                psycopg.sql.Identifier(dbname)
            )
        )


def _table_counts_for_url(db_url: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    with psycopg.connect(_conninfo_for_url(db_url)) as conn, conn.cursor() as cur:
        for table in DRILL_TABLES:
            cur.execute(f"SELECT count(*) FROM {table}")
            counts[table] = int((cur.fetchone() or (0,))[0])
    return counts


def _active_facts_count(db_url: str) -> int:
    with psycopg.connect(_conninfo_for_url(db_url)) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM facts WHERE status = 'active'")
        return int((cur.fetchone() or (0,))[0])


def _alembic_version_for_url(db_url: str) -> str | None:
    try:
        with psycopg.connect(_conninfo_for_url(db_url)) as conn, conn.cursor() as cur:
            cur.execute("SELECT version_num FROM alembic_version LIMIT 1")
            row = cur.fetchone()
            return str(row[0]) if row is not None else None
    except Exception:  # noqa: BLE001
        return None


def _run_subprocess(
    command: Sequence[str],
    *,
    env_overrides: dict[str, str] | None = None,
    timeout_sec: float = 600.0,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    try:
        return subprocess.run(
            list(command),
            cwd=str(BACKEND_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise DrillError(f"子进程执行失败 {command[0]}：{type(exc).__name__}") from exc


def _run_alembic_upgrade(db_url: str) -> None:
    result = _run_subprocess(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env_overrides={"DATABASE_URL": db_url},
        timeout_sec=180,
    )
    if result.returncode != 0:
        raise DrillError(
            f"alembic upgrade 失败：{(result.stderr or result.stdout)[-500:]}"
        )


def _dump_database(cfg: Any, dbname: str, dest: Path) -> int:
    result = subprocess.run(
        [
            "docker",
            "exec",
            CONTAINER,
            "pg_dump",
            "-U",
            ADMIN_ROLE,
            "-Fc",
            dbname,
        ],
        capture_output=True,
        timeout=300,
        check=False,
    )
    if result.returncode != 0 or not result.stdout:
        detail = (result.stderr or b"")[:300].decode("utf-8", errors="replace")
        raise DrillError(f"pg_dump {dbname} 失败：{detail}")
    backup_module._atomic_write_bytes(dest, result.stdout)
    return len(result.stdout)


def _restore_database(cfg: Any, dbname: str, dump_bytes: bytes) -> None:
    result = subprocess.run(
        [
            "docker",
            "exec",
            "-i",
            CONTAINER,
            "pg_restore",
            "-U",
            ADMIN_ROLE,
            "-d",
            dbname,
            "--exit-on-error",
        ],
        input=dump_bytes,
        capture_output=True,
        timeout=600,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or b"")[:500].decode("utf-8", errors="replace")
        raise DrillError(f"pg_restore {dbname} 失败：{detail}")


def _create_collection(cfg: Any, collection_name: str) -> None:
    from app.clients import make_milvus_client
    from scripts import init_milvus

    client = make_milvus_client(cfg)
    try:
        if client.has_collection(collection_name):
            client.drop_collection(collection_name)
        init_milvus.init_collection(client, collection_name)
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


def _drop_collection(cfg: Any, collection_name: str, live_collection: str) -> None:
    from app.clients import make_milvus_client

    if collection_name == live_collection:
        raise DrillError(f"拒绝删除正式 collection：{collection_name}")
    client = make_milvus_client(cfg)
    try:
        if client.has_collection(collection_name):
            client.drop_collection(collection_name)
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


def _collection_counts(cfg: Any, collection_name: str) -> dict[str, int]:
    from app.clients import make_milvus_client

    client = make_milvus_client(cfg)
    try:
        rows = list(
            client.query(
                collection_name=collection_name,
                filter="pk >= 0",
                output_fields=["pk", "kind"],
                limit=16384,
                consistency_level="Strong",
            )
        )
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()
    chunks = sum(1 for row in rows if row.get("kind") == "chunk")
    facts = sum(1 for row in rows if row.get("kind") == "fact")
    return {"chunks": chunks, "facts": facts, "total": len(rows)}


def _run_rebuild(db_url: str, collection_name: str) -> subprocess.CompletedProcess:
    result = _run_subprocess(
        [sys.executable, "scripts/rebuild.py", "--only", "index"],
        env_overrides={
            "DATABASE_URL": db_url,
            "MILVUS_COLLECTION": collection_name,
        },
        timeout_sec=900,
    )
    if result.returncode != 0:
        raise DrillError(
            f"rebuild 失败（{collection_name}）：{(result.stderr or result.stdout)[-500:]}"
        )
    return result


def _snapshot_formal(cfg: Any) -> dict[str, Any]:
    from app.clients import make_milvus_client

    counts: dict[str, int] = {}
    with (
        _admin_connect(cfg, _database_name_from_url(cfg.database_url)) as conn,
        conn.cursor() as cur,
    ):
        for table in DRILL_TABLES:
            cur.execute(f"SELECT count(*) FROM {table}")
            counts[table] = int((cur.fetchone() or (0,))[0])
        cur.execute(
            "SELECT count(*) FROM sessions "
            "WHERE starts_with(title, '__drill__:') OR starts_with(title, '__eval__:')"
        )
        eval_or_drill_sessions = int((cur.fetchone() or (0,))[0])
    client = make_milvus_client(cfg)
    try:
        rows = list(
            client.query(
                collection_name=cfg.milvus_collection,
                filter="pk >= 0",
                output_fields=["pk"],
                limit=16384,
                consistency_level="Strong",
            )
        )
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()
    return {
        "counts": counts,
        "live_collection_entities": len(rows),
        "eval_or_drill_sessions": eval_or_drill_sessions,
    }


def _seed_fixture(
    db_url: str,
    corpus: Sequence[Any],
    fact_labels: Sequence[Any],
    eval_now: datetime,
    drill_id: str,
) -> None:
    """确定性夹具：从 T6.1 dev 语料与标注直接灌 PG（无 LLM 抽取）。"""
    labels_by: dict[tuple[str, int], Any] = {
        (label.dialogue_id, label.turn_index): label for label in fact_labels
    }
    dev_dialogues = [dialogue for dialogue in corpus if dialogue.split == "dev"]
    active: dict[tuple[str, str, str], int] = {}
    with psycopg.connect(_conninfo_for_url(db_url)) as conn, conn.cursor() as cur:
        for dialogue in dev_dialogues:
            cur.execute(
                "INSERT INTO sessions (title) VALUES (%s) RETURNING id",
                (f"{DRILL_TITLE_PREFIX}:{dialogue.dialogue_id}:{drill_id}",),
            )
            session_id = int((cur.fetchone() or (0,))[0])
            turn_ids: dict[int, int] = {}
            turn_times: dict[int, datetime] = {}
            offsets = dialogue.turn_day_offsets
            for turn in dialogue.turns:
                offset = offsets[turn.turn_index - 1] if offsets is not None else 0
                created_at = datetime.combine(
                    eval_now.date() + timedelta(days=offset), time(12, 0)
                ).astimezone() + timedelta(minutes=turn.turn_index)
                cur.execute(
                    "INSERT INTO turns (session_id, turn_index, created_at) "
                    "VALUES (%s, %s, %s) RETURNING id",
                    (session_id, turn.turn_index, created_at),
                )
                turn_id = int((cur.fetchone() or (0,))[0])
                turn_ids[turn.turn_index] = turn_id
                turn_times[turn.turn_index] = created_at
                cur.execute(
                    "INSERT INTO messages (turn_id, role, content) "
                    "VALUES (%s, 'user', %s), (%s, 'assistant', %s)",
                    (turn_id, turn.user, turn_id, turn.assistant),
                )

            def insert_fact(
                subject: str,
                predicate: str,
                obj: str,
                turn_id: int,
                stamp: datetime,
                *,
                supersedes_id: int | None = None,
            ) -> int:
                cur.execute(
                    "INSERT INTO facts (subject, predicate, object, status, "
                    "supersedes_id, evidence_turn_id, evidence_quote, created_at, "
                    "updated_at, last_confirmed_at, confirm_count) "
                    "VALUES (%s, %s, %s, 'active', %s, %s, %s, %s, %s, %s, 0) "
                    "RETURNING id",
                    (
                        subject,
                        predicate,
                        obj,
                        supersedes_id,
                        turn_id,
                        f"drill evidence: {obj}",
                        stamp,
                        stamp,
                        stamp,
                    ),
                )
                return int((cur.fetchone() or (0,))[0])

            for turn_index in sorted(turn_ids):
                label = labels_by.get((dialogue.dialogue_id, turn_index))
                if label is None:
                    continue
                stamp = turn_times[turn_index]
                turn_id = turn_ids[turn_index]
                for fact in label.expected_facts:
                    key = (fact.subject, fact.predicate, fact.object)
                    if fact.action == "add":
                        if key in active:
                            cur.execute(
                                "UPDATE facts SET confirm_count = confirm_count + 1, "
                                "last_confirmed_at = %s, updated_at = %s WHERE id = %s",
                                (stamp, stamp, active[key]),
                            )
                        else:
                            active[key] = insert_fact(
                                fact.subject,
                                fact.predicate,
                                fact.object,
                                turn_id,
                                stamp,
                            )
                    elif fact.action == "confirm":
                        fact_id = active.get(key)
                        if fact_id is not None:
                            cur.execute(
                                "UPDATE facts SET confirm_count = confirm_count + 1, "
                                "last_confirmed_at = %s, updated_at = %s WHERE id = %s",
                                (stamp, stamp, fact_id),
                            )
                    elif fact.action == "update":
                        old_keys = [
                            existing
                            for existing in active
                            if existing[0] == fact.subject
                            and existing[1] == fact.predicate
                        ]
                        old_id = active[old_keys[0]] if old_keys else None
                        for old_key in old_keys:
                            cur.execute(
                                "UPDATE facts SET status = 'superseded', "
                                "updated_at = %s WHERE id = %s",
                                (stamp, active.pop(old_key)),
                            )
                        active[key] = insert_fact(
                            fact.subject,
                            fact.predicate,
                            fact.object,
                            turn_id,
                            stamp,
                            supersedes_id=old_id,
                        )
                    elif fact.action == "retract":
                        fact_id = active.pop(key, None)
                        if fact_id is not None:
                            cur.execute(
                                "UPDATE facts SET status = 'retracted', "
                                "retracted_at = %s, updated_at = %s WHERE id = %s",
                                (stamp, stamp, fact_id),
                            )
            if dialogue.dialogue_id == "D03":
                for version in (1, 2):
                    cur.execute(
                        "INSERT INTO summaries (session_id, version, range_start, "
                        "range_end, topic, open_items, tone, stale) "
                        "VALUES (%s, %s, 1, 4, %s, %s, %s, false)",
                        (
                            session_id,
                            version,
                            f"drill 话题 v{version}",
                            "无",
                            "平静",
                        ),
                    )
                    cur.execute(
                        "INSERT INTO reflections (session_id, version, range_start, "
                        "range_end, content, stale) VALUES (%s, %s, 1, 10, %s, false)",
                        (session_id, version, f"drill 反思画像 v{version}"),
                    )


def _run_eval_subprocess(
    db_url: str,
    collection_name: str,
    eval_now_iso: str,
    out_path: Path,
) -> dict[str, Any]:
    result = _run_subprocess(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--eval-only",
            "--eval-now",
            eval_now_iso,
            "--output",
            str(out_path),
        ],
        env_overrides={
            "DATABASE_URL": db_url,
            "MILVUS_COLLECTION": collection_name,
        },
        timeout_sec=600,
    )
    if result.returncode != 0:
        raise DrillError(f"确定性 eval 失败：{(result.stderr or result.stdout)[-800:]}")
    if not out_path.exists():
        raise DrillError("确定性 eval 未产出结果文件")
    return json.loads(out_path.read_text(encoding="utf-8"))


def _round_float(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    return value


async def _deterministic_eval(eval_now_iso: str) -> dict[str, Any]:
    """无 LLM 的固定状态评测：读当前 env 指向的 DB/Milvus，输出可逐字段比较的 JSON。"""
    from app import prompt
    from app.clients import close_app_clients, make_app_clients, set_shared_clients
    from app.config import get_settings
    from app.db import close_pool, connection
    from app.memory import episodic

    cfg = get_settings()
    eval_now = datetime.fromisoformat(eval_now_iso)
    corpus = eval_metrics.load_corpus()
    fact_labels = eval_metrics.load_fact_labels()
    query_labels = eval_metrics.load_query_labels()
    clients = make_app_clients(cfg)
    set_shared_clients(clients)
    try:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id, title FROM sessions "
                "WHERE starts_with(title, %s) ORDER BY id",
                (f"{DRILL_TITLE_PREFIX}:",),
            )
            session_rows = await cur.fetchall()
            session_by_dialogue: dict[str, int] = {}
            for row in session_rows:
                parts = str(row[1]).split(":")
                if len(parts) >= 2:
                    session_by_dialogue[parts[1]] = int(row[0])
            session_ids = sorted(session_by_dialogue.values())
            turn_rows: list[tuple] = []
            if session_ids:
                await cur.execute(
                    "SELECT id, session_id, turn_index FROM turns "
                    "WHERE session_id = ANY(%s) ORDER BY id",
                    (session_ids,),
                )
                turn_rows = list(await cur.fetchall())
            await cur.execute(
                "SELECT id, subject, predicate, object, status, evidence_turn_id, "
                "supersedes_id, evidence_quote, confirm_count, recall_count "
                "FROM facts ORDER BY id"
            )
            facts_rows = [list(row) for row in await cur.fetchall()]
            await cur.execute(
                "SELECT id, turn_id, session_id, seq, text FROM chunks ORDER BY id"
            )
            chunks_rows = [list(row) for row in await cur.fetchall()]
            await cur.execute(
                "SELECT id, session_id, version, range_start, range_end, topic, "
                "open_items, tone, stale, stale_reason FROM summaries ORDER BY id"
            )
            summaries_rows = [list(row) for row in await cur.fetchall()]
            await cur.execute(
                "SELECT id, session_id, version, range_start, range_end, content, "
                "stale, stale_reason FROM reflections ORDER BY id"
            )
            reflections_rows = [list(row) for row in await cur.fetchall()]
            counts: dict[str, int] = {}
            for table in DRILL_TABLES:
                await cur.execute(f"SELECT count(*) FROM {table}")
                counts[table] = int((await cur.fetchone())[0])

        session_to_dialogue = {
            session_id: dialogue_id
            for dialogue_id, session_id in session_by_dialogue.items()
        }
        dialogue_to_turn_indices: dict[str, dict[int, int]] = {}
        turn_to_dialogue: dict[int, str] = {}
        for turn_id, session_id, turn_index in turn_rows:
            dialogue_id = session_to_dialogue.get(int(session_id))
            if dialogue_id is None:
                continue
            dialogue_to_turn_indices.setdefault(dialogue_id, {})[int(turn_id)] = int(
                turn_index
            )
            turn_to_dialogue[int(turn_id)] = dialogue_id

        _, _, _, final_active, _ = eval_metrics._simulate_facts(corpus, fact_labels)
        expected_by_dialogue = {
            dialogue.dialogue_id: {
                (item[2], item[3], item[4])
                for item in final_active.get(dialogue.dialogue_id, [])
            }
            for dialogue in corpus
            if dialogue.split == "dev"
        }
        active_by_dialogue: dict[str, set[tuple[str, str, str]]] = {
            dialogue_id: set() for dialogue_id in expected_by_dialogue
        }
        for row in facts_rows:
            if row[4] != "active":
                continue
            triple = (row[1], row[2], row[3])
            dialogue_id = turn_to_dialogue.get(int(row[5]))
            if dialogue_id is not None:
                active_by_dialogue.setdefault(dialogue_id, set()).add(triple)

        dialogue_states: dict[str, dict[str, Any]] = {}
        labels_by_dialogue: dict[str, list[Any]] = {}
        for label in fact_labels:
            labels_by_dialogue.setdefault(label.dialogue_id, []).append(label)
        for dialogue in corpus:
            if dialogue.split != "dev":
                continue
            session_id = session_by_dialogue.get(dialogue.dialogue_id)
            summary_rows = [
                row
                for row in summaries_rows
                if session_id is not None and int(row[1]) == session_id
            ]
            reflection_rows = [
                row
                for row in reflections_rows
                if session_id is not None and int(row[1]) == session_id
            ]
            forbidden = {
                (fact.subject, fact.predicate, fact.object)
                for label in labels_by_dialogue.get(dialogue.dialogue_id, [])
                for fact in label.forbidden_facts
            }
            dialogue_states[dialogue.dialogue_id] = {
                "dialogue_id": dialogue.dialogue_id,
                "session_id": session_id,
                "active_facts": [
                    list(t)
                    for t in sorted(active_by_dialogue.get(dialogue.dialogue_id, set()))
                ],
                "forbidden_facts": [list(t) for t in sorted(forbidden)],
                "summary_versions": max((int(r[2]) for r in summary_rows), default=0),
                "latest_summary_stale": bool(summary_rows[-1][8])
                if summary_rows
                else False,
                "reflection_versions": max(
                    (int(r[2]) for r in reflection_rows), default=0
                ),
                "latest_reflection_stale": bool(reflection_rows[-1][6])
                if reflection_rows
                else False,
                "job_failures": [],
            }

        persona = await prompt.load_persona()
        persona_text = prompt.render_persona(persona)
        query_results: list[dict[str, Any]] = []
        for query in query_labels:
            if query.split != "dev":
                continue
            session_id = session_by_dialogue.get(query.dialogue_id)
            if session_id is None:
                continue
            time_range = eval_metrics.parse_time_window(query.query, eval_now)
            original_search_path = episodic._search_path

            def scoped_search_path(
                client: Any,
                search_cfg: Any,
                path: str,
                data: object,
                kind: str,
                limit: int,
                *,
                _sid: int = session_id,
            ) -> list[Any]:
                result = client.search(
                    collection_name=search_cfg.milvus_collection,
                    data=[data],
                    anns_field=path,
                    limit=limit,
                    filter=f"kind == '{kind}' and session_id == {_sid}",
                    output_fields=[
                        "kind",
                        "text",
                        "session_id",
                        "turn_id",
                        "created_at",
                    ],
                    consistency_level="Strong",
                )
                hits = []
                for row in result[0]:
                    entity = row["entity"]
                    hits.append(
                        episodic.Hit(
                            pk=row["pk"],
                            kind=entity["kind"],
                            text=entity["text"],
                            session_id=entity["session_id"],
                            turn_id=entity["turn_id"],
                            created_at=entity["created_at"],
                            score=row["distance"],
                        )
                    )
                return hits

            episodic._search_path = scoped_search_path
            try:
                debug = await episodic.debug_search(
                    query.query, time_range=time_range, cfg=cfg
                )
            finally:
                episodic._search_path = original_search_path
            selected = [
                item
                for item in debug.get("items", [])
                if isinstance(item, dict) and item.get("selected")
            ]
            turn_map = dialogue_to_turn_indices.get(query.dialogue_id, {})
            recalls: list[dict[str, Any]] = []
            for item in selected:
                recalls.append(
                    {
                        "pk": int(item.get("pk", 0)),
                        "kind": str(item.get("kind")),
                        "turn_id": int(item.get("turn_id", 0)),
                        "turn_index": turn_map.get(int(item.get("turn_id", 0))),
                        "text": str(item.get("text", "")),
                        "annotation": item.get("annotation"),
                        "dense_cosine": _round_float(item.get("dense_cosine")),
                        "bm25": _round_float(item.get("bm25")),
                        "bm25_raw": _round_float(item.get("bm25_raw")),
                        "paths": sorted(item.get("paths") or []),
                        "best_rank": item.get("best_rank"),
                        "rrf": _round_float(item.get("rrf")),
                        "final": _round_float(item.get("final")),
                        "in_time_range": bool(item.get("in_time_range")),
                        "kept_by_floor": bool(item.get("kept_by_floor")),
                    }
                )
            expected_fact = (
                {
                    "subject": query.expected_fact.subject,
                    "predicate": query.expected_fact.predicate,
                    "object": query.expected_fact.object,
                }
                if query.expected_fact is not None
                else None
            )
            expected_rendered = (
                eval_metrics.predicates.render_fact(
                    expected_fact["subject"],
                    expected_fact["predicate"],
                    expected_fact["object"],
                )
                if expected_fact
                else None
            )
            pr = await prompt.build_prompt(
                session_id,
                0,
                query.query,
                recalls=[],
                persona_text=persona_text,
                now=eval_now,
                cfg=cfg,
            )
            profile_rank = eval_metrics._profile_rank(pr.sections, expected_rendered)
            query_results.append(
                {
                    "query_id": query.query_id,
                    "dialogue_id": query.dialogue_id,
                    "split": query.split,
                    "query": query.query,
                    "target_kind": query.target_kind,
                    "expected_turn_ids": list(query.expected_turn_ids),
                    "expected_fact": expected_fact,
                    "tags": list(query.tags),
                    "time_range": (
                        list(time_range) if time_range is not None else None
                    ),
                    "recalls": recalls,
                    "profile_rank": profile_rank,
                    "profile_present": profile_rank is not None,
                }
            )
        regressions = eval_metrics.evaluate_regression_assertions(
            query_results, dialogue_states
        )
        extraction = eval_metrics.compute_extraction_metrics(
            expected_by_dialogue, active_by_dialogue
        )
        fact_queries = [q for q in query_results if q["target_kind"] == "fact"]
        chunk_queries = [q for q in query_results if q["target_kind"] == "chunk"]
        profile_path = eval_metrics.compute_retrieval_metrics(
            [q["profile_rank"] for q in fact_queries]
        )
        chunk_path = eval_metrics.compute_retrieval_metrics(
            [eval_metrics._chunk_rank(q) for q in chunk_queries]
        )
        selected_recalls = [recall for q in query_results for recall in q["recalls"]]
        dense_miss = sum(
            1 for recall in selected_recalls if recall.get("dense_cosine") is None
        )
        return {
            "counts": counts,
            "facts_state": facts_rows,
            "chunks_state": chunks_rows,
            "summaries_state": summaries_rows,
            "reflections_state": reflections_rows,
            "active_facts_by_dialogue": {
                dialogue_id: [list(t) for t in sorted(triples)]
                for dialogue_id, triples in sorted(active_by_dialogue.items())
            },
            "query_results": query_results,
            "regressions": regressions,
            "metrics": {
                "extraction": extraction,
                "profile_path": profile_path,
                "chunk_path": chunk_path,
                "v40_dense_miss": {
                    "dense_miss": dense_miss,
                    "n": len(selected_recalls),
                },
                "v42_time_parse": eval_metrics.compute_v42_parse_hit_rate(
                    query_labels, eval_now, split="dev"
                ),
            },
        }
    finally:
        set_shared_clients(None)
        await close_app_clients(clients)
        await close_pool()


def evaluate_passed(
    *,
    milestone_checks: dict[str, bool],
    eval_diff: Sequence[str],
    regressions: dict[str, Any],
    formal_unchanged: bool,
    cleanup_ok: bool,
    formal_eval_or_drill_sessions: Any,
) -> bool:
    return (
        bool(milestone_checks.get("counts_equal"))
        and bool(milestone_checks.get("alembic_head_equal"))
        and bool(milestone_checks.get("chunks_milvus_equal_pg"))
        and bool(milestone_checks.get("facts_milvus_equal_active"))
        and bool(milestone_checks.get("facts_only_active_subset"))
        and not eval_diff
        and bool(regressions)
        and all(bool(payload.get("passed")) for payload in regressions.values())
        and formal_unchanged
        and cleanup_ok
        and formal_eval_or_drill_sessions == 0
    )


async def run_restore_drill(
    dump_path: Path | None = None, *, keep_temp: bool = False
) -> DrillReport:
    from app.config import get_settings

    cfg = get_settings()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    names = make_temp_names(run_id)
    source_db = names["source_db"]
    target_db = names["target_db"]
    baseline_collection = names["baseline_collection"]
    target_collection = names["target_collection"]
    live_collection = cfg.milvus_collection
    eval_now = datetime.now().astimezone()
    eval_now_iso = eval_now.isoformat()
    synthetic_fixture = dump_path is None
    backup_dir = backup_module._resolve_backup_dir(cfg.backup_dir)
    result_files = eval_metrics.EVAL_RESULTS_DIR
    result_files.mkdir(parents=True, exist_ok=True)
    baseline_path = result_files / f"{run_id}-restore-drill-baseline.json"
    restored_path = result_files / f"{run_id}-restore-drill-restored.json"
    created_databases: list[str] = []
    created_collections: list[str] = []
    cleanup: dict[str, str] = {}
    formal_before = _snapshot_formal(cfg)
    formal_after = formal_before
    notes: list[str] = []
    report: DrillReport | None = None

    def drop_collection(name: str) -> None:
        _drop_collection(cfg, name, live_collection)

    live_db = _database_name_from_url(cfg.database_url)

    def drop_database(name: str) -> None:
        _drop_database(cfg, name, live_db=live_db)

    try:
        if dump_path is None:
            source_url = _with_dbname(cfg.database_url, source_db)
            _create_database(cfg, source_db)
            created_databases.append(source_db)
            _run_alembic_upgrade(source_url)
            corpus = eval_metrics.load_corpus()
            fact_labels = eval_metrics.load_fact_labels()
            _seed_fixture(source_url, corpus, fact_labels, eval_now, run_id)
            _create_collection(cfg, baseline_collection)
            created_collections.append(baseline_collection)
            _run_rebuild(source_url, baseline_collection)
            source_counts = _table_counts_for_url(source_url)
            active_source = _active_facts_count(source_url)
            source_alembic = _alembic_version_for_url(source_url)
            baseline_eval = _run_eval_subprocess(
                source_url, baseline_collection, eval_now_iso, baseline_path
            )
            drill_backup_dir = backup_dir / "drill"
            drill_backup_dir.mkdir(parents=True, exist_ok=True)
            dump_file = drill_backup_dir / f"memory-bank-drill-{run_id}.dump"
            dump_bytes_count = _dump_database(cfg, source_db, dump_file)
            dump_bytes = dump_file.read_bytes()
            used_dump_path = dump_file
        else:
            used_dump_path = Path(dump_path)
            if not used_dump_path.exists():
                raise DrillError(f"dump 不存在：{used_dump_path}")
            dump_bytes = used_dump_path.read_bytes()
            dump_bytes_count = len(dump_bytes)
            source_url = _with_dbname(cfg.database_url, source_db)
            _create_database(cfg, source_db)
            created_databases.append(source_db)
            _restore_database(cfg, source_db, dump_bytes)
            _create_collection(cfg, baseline_collection)
            created_collections.append(baseline_collection)
            _run_rebuild(source_url, baseline_collection)
            source_counts = _table_counts_for_url(source_url)
            active_source = _active_facts_count(source_url)
            source_alembic = _alembic_version_for_url(source_url)
            baseline_eval = _run_eval_subprocess(
                source_url, baseline_collection, eval_now_iso, baseline_path
            )

        target_url = _with_dbname(cfg.database_url, target_db)
        _create_database(cfg, target_db)
        created_databases.append(target_db)
        _restore_database(cfg, target_db, dump_bytes)
        restored_counts = _table_counts_for_url(target_url)
        target_alembic = _alembic_version_for_url(target_url)
        active_target = _active_facts_count(target_url)
        _create_collection(cfg, target_collection)
        created_collections.append(target_collection)
        _run_rebuild(target_url, target_collection)
        restored_counts_after = _table_counts_for_url(target_url)
        baseline_milvus = _collection_counts(cfg, baseline_collection)
        target_milvus = _collection_counts(cfg, target_collection)
        restored_eval = _run_eval_subprocess(
            target_url, target_collection, eval_now_iso, restored_path
        )
        eval_diff = diff_json(baseline_eval, restored_eval)
        alembic_head = _alembic_head()
        count_diffs = compare_table_counts(source_counts, restored_counts)
        count_diffs += compare_table_counts(restored_counts, restored_counts_after)
        milestone_checks = {
            "counts_equal": not count_diffs,
            "alembic_head_equal": (
                source_alembic == alembic_head
                and target_alembic == alembic_head
                and source_alembic == target_alembic
            ),
            "chunks_milvus_equal_pg": (
                target_milvus["chunks"] == restored_counts_after["chunks"]
                and baseline_milvus["chunks"] == source_counts["chunks"]
            ),
            "facts_milvus_equal_active": (
                target_milvus["facts"] == active_target
                and baseline_milvus["facts"] == active_source
            ),
            "facts_only_active_subset": (
                active_target <= restored_counts_after["facts"]
                and active_source <= source_counts["facts"]
            ),
        }
        if count_diffs:
            notes.extend(count_diffs)
        source_rebuild = {
            "chunks": source_counts["chunks"],
            "active_facts": active_source,
            "milvus": baseline_milvus,
        }
        target_rebuild = {
            "chunks": restored_counts_after["chunks"],
            "active_facts": active_target,
            "milvus": target_milvus,
        }
        regressions = restored_eval.get("regressions", {})
        report = DrillReport(
            run_id=run_id,
            dump_path=str(used_dump_path),
            dump_bytes=dump_bytes_count,
            synthetic_fixture=synthetic_fixture,
            source_db=source_db,
            target_db=target_db,
            baseline_collection=baseline_collection,
            target_collection=target_collection,
            source_counts=source_counts,
            restored_counts=restored_counts_after,
            alembic_head=alembic_head,
            source_alembic_version=source_alembic,
            target_alembic_version=target_alembic,
            source_rebuild=source_rebuild,
            target_rebuild=target_rebuild,
            eval_baseline_path=str(baseline_path.relative_to(CONFIG_REPO_ROOT)),
            eval_restored_path=str(restored_path.relative_to(CONFIG_REPO_ROOT)),
            eval_diff=eval_diff,
            regressions=regressions,
            formal_before=formal_before,
            formal_after=formal_before,
            formal_unchanged=False,
            cleanup={},
            kept_temp=keep_temp,
            passed=False,
            milestone_checks=milestone_checks,
            notes=notes,
        )
    finally:
        if keep_temp:
            cleanup = {
                **{f"collection:{name}": "kept" for name in created_collections},
                **{f"db:{name}": "kept" for name in created_databases},
            }
        else:
            cleanup = cleanup_temp_resources(
                collections=created_collections,
                databases=created_databases,
                drop_collection_fn=drop_collection,
                drop_database_fn=drop_database,
            )
        try:
            formal_after = _snapshot_formal(cfg)
        except Exception as exc:  # noqa: BLE001
            formal_after = {"error": type(exc).__name__}
        kept_cleanup_ok = keep_temp or all(
            value == "dropped" for value in cleanup.values()
        )
        formal_unchanged = formal_after == formal_before
        if not formal_unchanged:
            notes.append("正式库/正式 collection 前后快照不一致")
        failures = cleanup_failures(cleanup)
        if failures:
            logger.warning("恢复演练临时资源清理失败：%s", failures)
        if report is None:
            print(f"异常路径清理结果：{cleanup}", file=sys.stderr)
            if failures:
                print(f"异常路径清理失败：{failures}", file=sys.stderr)
            print(
                f"异常路径正式库/正式 collection 前后一致：{formal_unchanged}；"
                f"before={formal_before} after={formal_after}",
                file=sys.stderr,
            )
        else:
            passed = evaluate_passed(
                milestone_checks=report.milestone_checks,
                eval_diff=report.eval_diff,
                regressions=report.regressions,
                formal_unchanged=formal_unchanged,
                cleanup_ok=kept_cleanup_ok,
                formal_eval_or_drill_sessions=formal_before.get(
                    "eval_or_drill_sessions"
                ),
            )
            report = replace(
                report,
                formal_after=formal_after,
                formal_unchanged=formal_unchanged,
                cleanup=cleanup,
                passed=passed,
                notes=notes,
            )
    if report is None:
        raise DrillError("演练未生成报告")
    return report


def format_drill_report(
    report: DrillReport, *, milestone_checks: dict[str, bool] | None = None
) -> str:
    checks = milestone_checks or getattr(report, "milestone_checks", {})
    lines = [
        f"=== T6.6 恢复演练（run_id={report.run_id}）===",
        (
            f"dump：{report.dump_path}（{report.dump_bytes} bytes；"
            f"合成夹具备份={report.synthetic_fixture}）"
        ),
        (
            f"临时源库={report.source_db}；临时目标库={report.target_db}；"
            f"临时 collection：{report.baseline_collection} / {report.target_collection}"
        ),
        f"备份前各表行数：{report.source_counts}",
        f"恢复后各表行数：{report.restored_counts}",
        (
            f"alembic：head={report.alembic_head}, "
            f"源={report.source_alembic_version}, 恢复={report.target_alembic_version}"
        ),
        f"重建（源）：{report.source_rebuild}",
        f"重建（恢复）：{report.target_rebuild}",
        f"eval 基线：{report.eval_baseline_path}",
        f"eval 恢复：{report.eval_restored_path}",
        f"eval diff 条数：{len(report.eval_diff)}",
    ]
    for diff in report.eval_diff[:10]:
        lines.append(f"  DIFF {diff}")
    if report.regressions:
        lines.append(
            "回归断言："
            + "，".join(
                f"{tag}={'PASS' if payload.get('passed') else 'FAIL'}"
                for tag, payload in report.regressions.items()
            )
        )
    lines.append(
        "里程碑检查：" + "，".join(f"{key}={value}" for key, value in checks.items())
    )
    lines.append(
        f"正式库/正式 collection 前后一致：{report.formal_unchanged}；"
        f"before={report.formal_before} after={report.formal_after}"
    )
    lines.append(f"清理（kept_temp={report.kept_temp}）：{report.cleanup}")
    for note in report.notes:
        lines.append(f"  NOTE {note}")
    lines.append(f"passed={report.passed}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="T6.6 恢复演练")
    parser.add_argument(
        "--dump",
        default=None,
        help="指定备份 dump（默认合成夹具 dump 至 BACKUP_DIR/drill/）",
    )
    parser.add_argument(
        "--keep-temp", action="store_true", help="保留临时库/临时 collection"
    )
    parser.add_argument("--eval-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--eval-now", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--output", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    from app.event_loop import use_selector_event_loop

    use_selector_event_loop()
    if args.eval_only:
        if not args.eval_now or not args.output:
            parser.error("--eval-only 需要 --eval-now 与 --output")
        try:
            result = asyncio.run(_deterministic_eval(args.eval_now))
        except Exception as exc:  # noqa: BLE001
            print(f"确定性 eval 失败：{type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        Path(args.output).write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return 0
    try:
        report = asyncio.run(
            run_restore_drill(
                Path(args.dump) if args.dump else None,
                keep_temp=args.keep_temp,
            )
        )
    except Exception as exc:  # noqa: BLE001
        print(f"恢复演练失败：{type(exc).__name__}: {exc}")
        return 1
    print(format_drill_report(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
