"""派生视图重建：Milvus 索引 / 事实 / 摘要与反思（方案 §5.6 / §5.3 / §C V30）。

用法（工作目录 backend）：
  uv run python scripts/rebuild.py [--from-turn N] [--only facts|summary|index]

- `--only index`：按 PG 原文重建 chunks（先按 turn 删 Milvus 旧 chunk 再 upsert）并重灌
  active facts；把 stale 标记清零（T3.11 验收口径）。
- `--only facts`：对 turn 范围重新抽取 + 消解 facts，并重灌 active fact 索引。
- `--only summary`：对已有最新 summary/reflection 强制原文重算，生成新版本。
- 不传 `--only`：facts → summary/reflection → Milvus 索引全量重跑。
- `--from-turn N` 按全局 `turns.id >= N` 限定重建范围（facts/summary 也作用于该范围
  涉及的会话；index 的 facts 仍按全库 active 重灌以保证一致）。
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from dataclasses import asdict, dataclass

from app.clients import make_milvus_client
from app.config import Settings, get_settings
from app.db import close_pool, connection, transaction
from app.embedding import embed_texts
from app.event_loop import use_selector_event_loop
from app.memory import pipeline, profile, reflection, short_term
from app.text_norm import build_text_raw

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RebuildReport:
    from_turn: int | None = None
    only: str | None = None
    sessions: int = 0
    turns: int = 0
    chunks: int = 0
    active_facts: int = 0
    summaries: int = 0
    reflections: int = 0
    stale_cleared: int = 0


async def _clear_stale() -> int:
    async with connection() as conn, transaction(conn), conn.cursor() as cur:
        await cur.execute(
            "UPDATE summaries SET stale = false, stale_reason = NULL "
            "WHERE stale = true RETURNING id"
        )
        summary_rows = list(await cur.fetchall())
        await cur.execute(
            "UPDATE reflections SET stale = false, stale_reason = NULL "
            "WHERE stale = true RETURNING id"
        )
        reflection_rows = list(await cur.fetchall())
    return len(summary_rows) + len(reflection_rows)


async def _rebuild_chunks(
    cfg: Settings, client, from_turn: int | None
) -> tuple[int, int, int]:
    """从 raw messages 重建 chunks 表并重灌 Milvus；返回 (turns, sessions, chunks)。"""
    params: tuple = ()
    where = ""
    if from_turn is not None:
        where = "WHERE id >= %s"
        params = (from_turn,)
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT id, session_id, FLOOR(EXTRACT(EPOCH FROM created_at))::BIGINT "
            f"FROM turns {where} ORDER BY id",
            params,
        )
        turns = [
            (int(row[0]), int(row[1]), int(row[2])) for row in await cur.fetchall()
        ]
        if not turns:
            return 0, 0, 0
        records: list[tuple[int, str, int, int, int]] = []
        async with transaction(conn):
            for turn_id, session_id, created_at in turns:
                await cur.execute(
                    "SELECT role, content FROM messages WHERE turn_id = %s ORDER BY id",
                    (turn_id,),
                )
                messages = tuple((r[0], r[1]) for r in await cur.fetchall())
                text = "\n".join(content for _, content in messages)
                chunks = pipeline._split_turn_chunks(text)
                chunk_ids: list[int] = []
                for seq, chunk_text in enumerate(chunks):
                    await cur.execute(
                        "INSERT INTO chunks (turn_id, session_id, seq, text) "
                        "VALUES (%s, %s, %s, %s) "
                        "ON CONFLICT (turn_id, seq) DO UPDATE "
                        "SET text = EXCLUDED.text RETURNING id",
                        (turn_id, session_id, seq, chunk_text),
                    )
                    chunk_ids.append(int((await cur.fetchone())[0]))
                await cur.execute(
                    "DELETE FROM chunks WHERE turn_id = %s AND seq >= %s",
                    (turn_id, len(chunks)),
                )
                for chunk_id, chunk_text in zip(chunk_ids, chunks, strict=True):
                    records.append(
                        (chunk_id, chunk_text, session_id, turn_id, created_at)
                    )
    vectors = await embed_texts([record[1] for record in records]) if records else []
    turn_ids = [turn[0] for turn in turns]
    old_pks: list[int] = []
    for turn_id in turn_ids:
        existing = client.query(
            collection_name=cfg.milvus_collection,
            filter=f"kind == 'chunk' and turn_id == {turn_id}",
            output_fields=["pk"],
            consistency_level="Strong",
        )
        old_pks.extend(int(row["pk"]) for row in existing)
    if old_pks:
        client.delete(cfg.milvus_collection, ids=sorted(set(old_pks)))
    if records:
        rows = [
            {
                "pk": chunk_id,
                "kind": "chunk",
                "text": chunk_text,
                "text_raw": build_text_raw(chunk_text),
                "dense": vector,
                "session_id": session_id,
                "turn_id": turn_id,
                "created_at": created_at,
            }
            for (chunk_id, chunk_text, session_id, turn_id, created_at), vector in zip(
                records, vectors, strict=True
            )
        ]
        client.upsert(cfg.milvus_collection, rows)
    session_count = len({turn[1] for turn in turns})
    return len(turns), session_count, len(records)


async def _rebuild_fact_index(cfg: Settings, client) -> tuple[int, int]:
    """重灌 active facts 到 Milvus，清掉非 active/孤立 fact 行；返回 (active, indexed)。"""
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT id FROM facts ORDER BY id")
        all_ids = [int(row[0]) for row in await cur.fetchall()]
        await cur.execute("SELECT id FROM facts WHERE status = 'active' ORDER BY id")
        active_ids = [int(row[0]) for row in await cur.fetchall()]
    indexed = await profile.index_facts(all_ids) if all_ids else 0
    existing = client.query(
        collection_name=cfg.milvus_collection,
        filter="kind == 'fact'",
        output_fields=["pk"],
        consistency_level="Strong",
    )
    active_set = set(active_ids)
    obsolete = sorted({int(row["pk"]) for row in existing} - active_set)
    if obsolete:
        client.delete(cfg.milvus_collection, ids=obsolete)
    return len(active_ids), indexed


async def _rebuild_facts_from_turns(from_turn: int | None) -> int:
    params: tuple = ()
    where = ""
    if from_turn is not None:
        where = "WHERE id >= %s"
        params = (from_turn,)
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(f"SELECT id FROM turns {where} ORDER BY id", params)
        turn_ids = [int(row[0]) for row in await cur.fetchall()]
    processed = 0
    for turn_id in turn_ids:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT role, content FROM messages WHERE turn_id = %s ORDER BY id",
                (turn_id,),
            )
            messages = tuple((r[0], r[1]) for r in await cur.fetchall())
        text = pipeline._turn_text_for_extract(messages)
        if not text:
            continue
        candidates = await profile.extract_facts(text, turn_id, raise_on_failure=True)
        prepared = await profile.prepare_resolve(candidates)
        async with connection() as conn, transaction(conn):
            await profile.apply_resolve(conn, prepared)
        processed += 1
    return processed


async def _rebuild_summaries(from_turn: int | None) -> tuple[int, int, int]:
    params: tuple = ()
    where = ""
    if from_turn is not None:
        where = "WHERE id >= %s"
        params = (from_turn,)
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            f"SELECT DISTINCT session_id FROM turns {where} ORDER BY session_id",
            params,
        )
        session_ids = [int(row[0]) for row in await cur.fetchall()]
    summaries = 0
    reflections = 0
    for session_id in session_ids:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT range_end FROM summaries WHERE session_id = %s "
                "ORDER BY version DESC LIMIT 1",
                (session_id,),
            )
            summary_row = await cur.fetchone()
            await cur.execute(
                "SELECT range_end FROM reflections WHERE session_id = %s "
                "ORDER BY version DESC LIMIT 1",
                (session_id,),
            )
            reflection_row = await cur.fetchone()
        if summary_row is not None:
            draft = await short_term.prepare_summary(
                session_id,
                force=True,
                range_end=int(summary_row[0]),
            )
            if draft is not None:
                async with connection() as conn:
                    await short_term.persist_summary(conn, draft)
                summaries += 1
        else:
            result = await short_term.maybe_summarize(session_id)
            if result is not None:
                summaries += 1
        if reflection_row is not None:
            draft_r = await reflection.prepare_reflection(
                session_id,
                force=True,
                range_end=int(reflection_row[0]),
            )
            if draft_r is not None:
                async with connection() as conn:
                    await reflection.persist_reflection(conn, draft_r)
                reflections += 1
        else:
            result_r = await reflection.maybe_reflect(session_id)
            if result_r is not None:
                reflections += 1
    return len(session_ids), summaries, reflections


async def rebuild(
    from_turn: int | None = None, only: str | None = None
) -> RebuildReport:
    """重建派生视图；`only` ∈ {None, 'facts', 'summary', 'index'}。"""
    if only not in (None, "facts", "summary", "index"):
        raise ValueError(f"未知 only：{only}")
    if from_turn is not None and from_turn < 1:
        raise ValueError("from_turn 必须 >= 1")
    cfg = get_settings()
    client = make_milvus_client(cfg)
    sessions = turns = chunks = active_facts = summaries = reflections = 0
    do_facts = only in (None, "facts")
    do_summary = only in (None, "summary")
    do_index = only in (None, "index")

    if do_facts:
        await _rebuild_facts_from_turns(from_turn)
    if do_summary:
        sessions, summaries, reflections = await _rebuild_summaries(from_turn)
    if do_index:
        turns, chunk_sessions, chunks = await _rebuild_chunks(cfg, client, from_turn)
        active_facts, _ = await _rebuild_fact_index(cfg, client)
        sessions = max(sessions, chunk_sessions)
    elif do_facts:
        active_facts, _ = await _rebuild_fact_index(cfg, client)
    stale_cleared = await _clear_stale()
    return RebuildReport(
        from_turn=from_turn,
        only=only,
        sessions=sessions,
        turns=turns,
        chunks=chunks,
        active_facts=active_facts,
        summaries=summaries,
        reflections=reflections,
        stale_cleared=stale_cleared,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="重建 Memory Bank 派生视图与索引")
    parser.add_argument("--from-turn", type=int, default=None, help="起始 turns.id")
    parser.add_argument(
        "--only",
        choices=("facts", "summary", "index"),
        default=None,
        help="只重建某一类派生视图",
    )
    args = parser.parse_args(argv)
    use_selector_event_loop()

    async def _run() -> RebuildReport:
        try:
            return await rebuild(args.from_turn, args.only)
        finally:
            await close_pool()

    report = asyncio.run(_run())
    print(asdict(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
