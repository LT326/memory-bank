"""情景记忆检索（方案 §5.3）。

三路召回（dense / sparse / sparse_raw）→ 按 kind 分路配额 → 加权 RRF →
dense 余弦下限（唯一承重门槛）→ 时间有界加分 → top-k → 召回标注与加固。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.clients import make_milvus_client
from app.config import get_settings
from app.db import connection
from app.embedding import embed_texts

logger = logging.getLogger(__name__)

CHUNK_ANNOTATION = "⚠️ 该轮部分信息已被用户后续否认/更新，以当前档案为准"
PATHS = ("dense", "sparse", "sparse_raw")


@dataclass
class Hit:
    pk: int
    kind: str
    text: str
    session_id: int
    turn_id: int
    created_at: int
    score: float


@dataclass
class Recall:
    pk: int
    kind: str
    text: str
    session_id: int
    turn_id: int
    created_at: int
    dense_cosine: float | None = None
    bm25: float | None = None
    bm25_raw: float | None = None
    paths: tuple[str, ...] = ()
    best_rank: int | None = None
    rrf: float = 0.0
    final: float = 0.0
    in_time_range: bool = False
    kept_by_floor: bool = True
    annotation: str | None = None


def _search_path(
    client, anns_field: str, data: object, kind: str, limit: int
) -> list[Hit]:
    result = client.search(
        collection_name=get_settings().milvus_collection,
        data=[data],
        anns_field=anns_field,
        limit=limit,
        filter=f"kind == '{kind}'",
        output_fields=["kind", "text", "session_id", "turn_id", "created_at"],
        consistency_level="Strong",
    )
    hits = []
    for row in result[0]:
        entity = row["entity"]
        hits.append(
            Hit(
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


async def recall_paths(query: str) -> dict[str, list[Hit]]:
    """三路召回；每一路都按 `kind` 分别召回（§5.3 第 3 步）。

    chunk 取 `RETRIEVE_CANDIDATES`、fact 只取 `RETRIEVE_FACT_CANDIDATES`——fact 配额小是防
    短文本霸榜（风险 30），分路召回本身就保证了候选池里 chunk 的下限（§C V4：合并后保底）。
    """
    cfg = get_settings()
    client = make_milvus_client(cfg)
    vector = (await embed_texts([query]))[0]

    hits: dict[str, list[Hit]] = {}
    for path, anns_field, data in (
        ("dense", "dense", vector),
        ("sparse", "sparse", query),
        ("sparse_raw", "sparse_raw", query),
    ):
        path_hits: list[Hit] = []
        for kind, limit in (
            ("chunk", cfg.retrieve_candidates),
            ("fact", cfg.retrieve_fact_candidates),
        ):
            path_hits.extend(_search_path(client, anns_field, data, kind, limit))
        hits[path] = path_hits
    return hits


def rrf_fuse(hits: dict[str, list[Hit]]) -> list[Recall]:
    """加权 RRF：`score = Σ w_i / (RRF_K + rank_i)`，rank 在每一路内部按分数降序。"""
    cfg = get_settings()
    weights = {"dense": cfg.w_vec, "sparse": cfg.w_bm25, "sparse_raw": cfg.w_bm25_raw}
    recalls: dict[int, Recall] = {}
    for path, path_hits in hits.items():
        for rank, hit in enumerate(
            sorted(path_hits, key=lambda h: h.score, reverse=True), start=1
        ):
            recall = recalls.get(hit.pk)
            if recall is None:
                recall = Recall(
                    pk=hit.pk,
                    kind=hit.kind,
                    text=hit.text,
                    session_id=hit.session_id,
                    turn_id=hit.turn_id,
                    created_at=hit.created_at,
                )
                recalls[hit.pk] = recall
            recall.rrf += weights[path] / (cfg.rrf_k + rank)
            recall.paths = (*recall.paths, path)
            if recall.best_rank is None or rank < recall.best_rank:
                recall.best_rank = rank
            if path == "dense":
                recall.dense_cosine = hit.score
            elif path == "sparse":
                recall.bm25 = hit.score
            else:
                recall.bm25_raw = hit.score
    return list(recalls.values())


def apply_time_boost(rrf: float, in_range: bool, alpha: float) -> float:
    """§5.3 第 6 步：有界乘性加分；α ≤ 0.5 时时间不可能篡位。"""
    return rrf * (1 + alpha * (1 if in_range else 0))


def _log_pool(pool: list[Recall]) -> None:
    """§5.3 第 7 步：原始分数落日志；"两路都命中""rank ≤ 3"只做标记，不参与过滤。"""
    for recall in pool:
        logger.info(
            "recall pk=%s kind=%s paths=%s best_rank=%s dense=%s bm25=%s bm25_raw=%s "
            "rrf=%.6f in_range=%s kept_by_floor=%s",
            recall.pk,
            recall.kind,
            ",".join(recall.paths),
            recall.best_rank,
            recall.dense_cosine,
            recall.bm25,
            recall.bm25_raw,
            recall.rrf,
            recall.in_time_range,
            recall.kept_by_floor,
        )


async def _drop_inactive_facts(recalls: list[Recall]) -> list[Recall]:
    """§5.3 第 8 步：fact-kind 回 PG 查 `status` 兜底，非 active（含查不到）直接丢弃。"""
    fact_ids = [recall.pk for recall in recalls if recall.kind == "fact"]
    if not fact_ids:
        return recalls
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT id, status FROM facts WHERE id = ANY(%s)", (fact_ids,)
        )
        active = {row[0] for row in await cur.fetchall() if row[1] == "active"}
    return [r for r in recalls if r.kind != "fact" or r.pk in active]


async def _annotate_and_reinforce(recalls: list[Recall]) -> None:
    """chunk 贴否认标注；fact 命中回写 `last_recalled_at` / `recall_count`（§5.3 第 8、9 步）。"""
    turn_ids = [recall.turn_id for recall in recalls if recall.kind == "chunk"]
    fact_ids = [recall.pk for recall in recalls if recall.kind == "fact"]
    async with connection() as conn, conn.cursor() as cur:
        if turn_ids:
            await cur.execute(
                "SELECT DISTINCT evidence_turn_id FROM facts "
                "WHERE evidence_turn_id = ANY(%s) AND status IN ('retracted', 'superseded')",
                (turn_ids,),
            )
            denied = {row[0] for row in await cur.fetchall()}
            for recall in recalls:
                if recall.kind == "chunk" and recall.turn_id in denied:
                    recall.annotation = CHUNK_ANNOTATION
        if fact_ids:
            await cur.execute(
                "UPDATE facts SET last_recalled_at = now(), recall_count = recall_count + 1 "
                "WHERE id = ANY(%s)",
                (fact_ids,),
            )


async def retrieve(
    query: str, time_range: tuple[int, int] | None = None
) -> list[Recall]:
    """检索主流程。

    `time_range` 是 epoch 秒的闭区间 `[start, end]`（墙钟时间窗，跨会话可比）；为 `None`
    表示解析不出时间表达式，α 项不生效、只做 recency 级 tie-break。
    """
    cfg = get_settings()
    pool = rrf_fuse(await recall_paths(query))
    _log_pool(pool)

    floor = cfg.retrieve_cosine_floor
    for recall in pool:
        # 唯一承重门槛是 dense 余弦下限；无 dense 命中的候选不参与门槛判定——
        # 否则等于把"两路都命中"重新拉回过滤，而 §5.3 明确把它降级为日志标记。
        recall.kept_by_floor = (
            floor is None or recall.dense_cosine is None or recall.dense_cosine >= floor
        )
    kept = [recall for recall in pool if recall.kept_by_floor]

    for recall in kept:
        recall.in_time_range = (
            time_range is not None
            and time_range[0] <= recall.created_at <= time_range[1]
        )
        recall.final = apply_time_boost(
            recall.rrf, recall.in_time_range, cfg.time_boost_alpha
        )

    kept = await _drop_inactive_facts(kept)

    if time_range is None:
        kept.sort(key=lambda recall: (-recall.final, -recall.created_at))
    else:
        center = (time_range[0] + time_range[1]) / 2
        kept.sort(key=lambda recall: (-recall.final, abs(recall.created_at - center)))

    top = kept[: cfg.retrieve_top_k]
    await _annotate_and_reinforce(top)
    return top
