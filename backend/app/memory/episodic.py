"""情景记忆检索（方案 §5.3）。

多检索式 × 三路召回（dense / sparse / sparse_raw）→ 按 kind 分路配额 → 加权 RRF →
dense 余弦下限（唯一承重门槛）→ 时间有界加分 → top-k → 召回标注与加固。
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from typing import Any

from openai import AsyncOpenAI

from app import usage_meter
from app.clients import (
    AppClients,
    async_client_ctx,
    get_shared_clients,
    make_deepseek_client,
    make_milvus_client,
    milvus_client_ctx,
)
from app.config import Settings, get_settings
from app.db import connection
from app.embedding import embed_texts
from app.text_norm import build_text_raw

logger = logging.getLogger(__name__)

CHUNK_ANNOTATION = "⚠️ 该轮部分信息已被用户后续否认/更新，以当前档案为准"
PATHS = ("dense", "sparse", "sparse_raw")
KINDS = ("chunk", "fact")
# §5.3 第 9 步要求 recall_count 设上限。方案没给数值；recall_count 在 §5.2 注入排序里只做
# tie-break（排在 pinned / priority / last_confirmed_at 之后，且该排序要到 T4.2 才实现），
# 所以上限当前不可观测——它的作用只是让计数有界。真正影响"防热门记忆霸榜"的是 §C V34 ①
# （chunk 侧没有加固字段），那一条仍开着。
RECALL_COUNT_CAP = 1000
MAX_REWRITE_QUERIES = 3
MAX_REWRITE_ATTEMPTS = 3
# 单条输入上限：超长粘贴会把 prompt 撑大（重试 3 次），下游 embedding 还有"每行 ≤8192 token"的硬限
MAX_REWRITE_INPUT_CHARS = 4000
MAX_REWRITE_QUERY_CHARS = 200

# 前后用 (?<![A-Za-z0-9_-]) / (?![A-Za-z0-9_-]) 锚定：订单号、编号里常有日期形状的串
# （本仓库 app/text_norm.py 就把这类串当标识符处理），不加锚定会把它们误当日期。
# CN 日期允许"年"与"月"之间有空白或"的"（"2025年的12月8日"）。
_ISO_DATE_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(\d{4})-(\d{1,2})-(\d{1,2})(?![A-Za-z0-9_-])"
)
_CN_DATE_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:(\d{4})年\s*的?\s*)?(\d{1,2})月(\d{1,2})[日号](?![A-Za-z0-9_-])"
)
# 无年份分支命中、但前面紧跟"XXXX年 / 去年 / 今年 / 明年 / 前年"时不能静默降级成当年
_YEAR_PREFIX_RE = re.compile(r"(?:\d{4}|[去今明前])年\s*的?\s*$")

# 不在六类词表里的变体：命中即返回 None 交给 LLM 兜底，不给"确定但错"的区间。
# 代价是"本周日程""上周日本客户"这类歧义串也会被判成变体（§C V42 登记的召回代价）。
_VARIANT_RE = re.compile(
    r"大前天|大上周|大上个月|上上周|上上个月|(?:上周|本周)(?:礼拜|星期)?[一二三四五六日天]"
)

# 解析结果必须落在 epoch 为正的区间：1972 留出时区余量（UTC+14 下 1970-01-01 仍是负 epoch），
# 既避开 Windows `.timestamp()` 的 OSError，也让契约跨平台一致——本系统的 created_at 只会是
# "最近"，更早的日期只可能是笔误或标识符。
_MIN_YEAR = 1972


def _range_bounds(start_day: date, end_day: date) -> tuple[int, int]:
    """闭区间 `[start_day 00:00:00, end_day 23:59:59]`，epoch 秒（本地时区）。

    末端用 `time(23, 59, 59)` 而不是 `time.max` + 截断：写入侧的取整方式不该由解析器隐式依赖
    （§C V38：写入侧必须 floor 到秒）。
    """
    return (
        int(datetime.combine(start_day, time.min).timestamp()),
        int(datetime.combine(end_day, time(23, 59, 59)).timestamp()),
    )


def _day_bounds(day: date) -> tuple[int, int]:
    return _range_bounds(day, day)


def _safe_day_bounds(
    year: int, month: int, day: int, today: date
) -> tuple[int, int] | None:
    """非法日期、越界年份与未来日期都返回 `None`（跨平台一致，不抛异常）。"""
    try:
        resolved = date(year, month, day)
        bounds = _day_bounds(resolved)
    except (ValueError, OverflowError, OSError):
        return None
    if resolved.year < _MIN_YEAR or resolved > today:
        # 未来日期不可能有记录；过早的日期只会是笔误或标识符。两种都宁可返回 None 交给 LLM 兜底
        return None
    return bounds


def _hit(rule: str, bounds: tuple[int, int]) -> tuple[int, int]:
    """只记规则名、不记原文。要统计命中率时把本模块 logger 调到 DEBUG。"""
    logger.debug("time_expr rule=%s", rule)
    return bounds


def parse_time_window(text: str, now: datetime) -> tuple[int, int] | None:
    """确定性规则解析时间表达式 → epoch 秒闭区间 `[start, end]`；解析不出返回 `None`。

    覆盖 §5.3 第 2 步列出的六类：昨天 / 前天 / 本周 / 上周 / 上个月 / 具体日期
    （`YYYY-MM-DD`、`M月D日`、`YYYY年M月D日`）。

    - **优先级：显式日期 > 变体 > 关键词**（显式日期最具体）。
    - 时区基准 = 服务器本地时区；`now` 传 tz-aware 时先转成本地墙钟（§C V5）。
      部署已确认服务器永远是中国时区 / 北京时间（UTC+8），本地墙钟即北京时间。
    - 不在六类词表里的变体（大前天 / 大上周 / 上上周 / 上周五 / 未来日期 …）一律返回
      `None`，交给 LLM 兜底——**不要返回"确定但错"的区间**。
    - 任何分支都不抛异常：越界年份、极端 `now` 都退化成 `None`。
    """
    if now.tzinfo is not None:
        now = now.astimezone().replace(tzinfo=None)
    today = now.date()

    for match in _ISO_DATE_RE.finditer(text):
        year, month, day = (int(part) for part in match.groups())
        bounds = _safe_day_bounds(year, month, day, today)
        if bounds is not None:
            return _hit("iso_date", bounds)
    for match in _CN_DATE_RE.finditer(text):
        year_text, month_text, day_text = match.groups()
        if year_text is None and _YEAR_PREFIX_RE.search(text[: match.start()]):
            # 前面有"2025年 / 去年"但没被识别成年份：不能静默降级成"当年"
            continue
        year = int(year_text) if year_text else today.year
        bounds = _safe_day_bounds(year, int(month_text), int(day_text), today)
        if bounds is not None:
            return _hit("cn_date", bounds)

    if _VARIANT_RE.search(text):
        return None

    try:
        if "昨天" in text:
            return _hit("yesterday", _day_bounds(today - timedelta(days=1)))
        if "前天" in text:
            return _hit("day_before_yesterday", _day_bounds(today - timedelta(days=2)))
        if "上个月" in text:
            last_day = today.replace(day=1) - timedelta(days=1)
            return _hit("last_month", _range_bounds(last_day.replace(day=1), last_day))
        if "上周" in text:
            monday = today - timedelta(days=today.weekday() + 7)
            return _hit("last_week", _range_bounds(monday, monday + timedelta(days=6)))
        if "本周" in text:
            monday = today - timedelta(days=today.weekday())
            return _hit("this_week", _range_bounds(monday, monday + timedelta(days=6)))
    except (OverflowError, OSError):
        return None
    return None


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
    client, cfg: Settings, path: str, data: object, kind: str, limit: int
) -> list[Hit]:
    if kind not in KINDS:
        raise ValueError(f"未知 kind：{kind}")
    result = client.search(
        collection_name=cfg.milvus_collection,
        data=[data],
        anns_field=path,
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


async def recall_paths(
    queries: Sequence[str],
    cfg: Settings | None = None,
    *,
    clients: AppClients | None = None,
) -> dict[tuple[int, str], list[Hit]]:
    """每个检索式 × 每一路召回；每一路都按 `kind` 分别召回（§5.3 第 3 步）。

    chunk 取 `max(RETRIEVE_CANDIDATES, RETRIEVE_CHUNK_MIN)`、fact 只取
    `RETRIEVE_FACT_CANDIDATES`——fact 配额小是防短文本霸榜（风险 30）；chunk 侧用 max 兜底，
    保证 `.env` 注释承诺的"候选池 chunk 保底"在调参后依然成立（§C V4：合并后保底）。
    `clients` 可注入共享实例（§C V41）；未注入时优先共享实例，否则临时新建并关闭。
    """
    cfg = cfg or get_settings()
    dashscope = clients.dashscope if clients is not None else None
    if dashscope is None:
        shared = get_shared_clients()
        dashscope = shared.dashscope if shared is not None else None
    chunk_limit = max(cfg.retrieve_candidates, cfg.retrieve_chunk_min)

    hits: dict[tuple[int, str], list[Hit]] = {}
    with milvus_client_ctx(cfg, clients, make_milvus_client) as client:
        if dashscope is not None:
            vectors = await embed_texts(list(queries), client=dashscope)
        else:
            vectors = await embed_texts(list(queries))
        for index, (query, vector) in enumerate(zip(queries, vectors, strict=True)):
            # §C V18：两路 sparse 喂"检索式 + 标识符去分隔符变体"，与写入侧 text_raw 对齐，
            # 使"文档无分隔符 + 查询带分隔符"也能命中（dense 路不拼，避免稀释语义）
            lexical = build_text_raw(query)
            for path in PATHS:
                data = vector if path == "dense" else lexical
                path_hits: list[Hit] = []
                for kind, limit in (
                    ("chunk", chunk_limit),
                    ("fact", cfg.retrieve_fact_candidates),
                ):
                    path_hits.extend(_search_path(client, cfg, path, data, kind, limit))
                hits[(index, path)] = path_hits
    return hits


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit]


def _parse_rewrite_payload(content: str) -> list[str] | None:
    """解析并校验改写结果；非法（JSON 坏了 / schema 不符 / 过滤后为空）返回 `None` 交给调用方重试。"""
    try:
        payload = json.loads(content)
    except (ValueError, RecursionError):
        # JSONDecodeError 是 ValueError 子类；超长整数串在 int() 时抛的也是 ValueError
        return None
    if not isinstance(payload, dict):
        return None
    queries = payload.get("queries")
    if not isinstance(queries, list) or not all(
        isinstance(item, str) for item in queries
    ):
        return None
    cleaned: list[str] = []
    for item in queries:
        text = _clip(item.strip(), MAX_REWRITE_QUERY_CHARS)
        if not text or text in cleaned:
            continue
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            continue  # 孤立代理项编码不了，送进 embedding 会炸
        cleaned.append(text)
    if not cleaned:
        return None
    return cleaned[:MAX_REWRITE_QUERIES]


async def rewrite_queries(
    message: str,
    recent_turns: list[str],
    *,
    client: AsyncOpenAI | None = None,
) -> list[str]:
    """§5.3 第 1 步：当前消息 + 最近 3~5 轮原文 → 1~3 个检索式（非思考 JSON）。

    强制关思考、`temperature=0`、`max_tokens` 显式设、prompt 含 `json` 字样与格式样例
    （§6.2 第 1、3、4 条）；content 只剩空格或 schema 不符时重试；`finish_reason != stop`
    视为 partial 不使用（第 5 条）。**任何失败都返回空列表**——辅助调用失败不能打断主聊天
    链路（§6.2 第 9 条、风险 13），降级由调用方决定。
    `client` 可注入共享客户端（§C V41）。
    """
    cfg = get_settings()
    recent = (
        "\n".join(
            _clip(turn, MAX_REWRITE_INPUT_CHARS)
            for turn in recent_turns[-cfg.rewrite_context_turns :]
        )
        or "（无）"
    )
    prompt = (
        "你在做检索式改写。只输出 json，不要解释。\n"
        '格式样例：{"queries": ["检索式一", "检索式二"]}\n'
        "要求：产出 1~3 个检索式；像“那个电影”这类指代要结合上文消解；"
        "每个检索式是独立的关键词组合。\n\n"
        "<<<最近几轮对话原文>>>\n"
        f"{recent}\n"
        "<<<本轮用户消息>>>\n"
        f"{_clip(message, MAX_REWRITE_INPUT_CHARS)}\n"
        "<<<结束>>>"
    )

    async with async_client_ctx(cfg, client, "deepseek", make_deepseek_client) as llm:
        for attempt in range(1, MAX_REWRITE_ATTEMPTS + 1):
            try:
                response = await llm.chat.completions.create(
                    model=cfg.deepseek_aux_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=1024,
                    response_format={"type": "json_object"},
                    extra_body={"thinking": {"type": "disabled"}},
                )
            except Exception as exc:  # noqa: BLE001 - 辅助调用失败不能打断主聊天链路
                # 只记异常类型，不记 prompt 原文（里面是用户对话）
                logger.warning("rewrite 调用失败：%s", type(exc).__name__)
                return []
            usage_meter.record_usage(
                "rewrite", cfg.deepseek_aux_model, getattr(response, "usage", None)
            )
            if not response.choices:
                continue
            choice = response.choices[0]
            content = choice.message.content or ""
            details = getattr(response.usage, "completion_tokens_details", None)
            reasoning_tokens = (
                getattr(details, "reasoning_tokens", None) if details else None
            )
            logger.info(
                "rewrite attempt=%d finish_reason=%s reasoning_tokens=%s "
                "content_blank=%s",
                attempt,
                choice.finish_reason,
                reasoning_tokens,
                not content.strip(),
            )
            if reasoning_tokens not in (None, 0):
                logger.error("rewrite 漏关思考：reasoning_tokens=%s", reasoning_tokens)
            if choice.finish_reason != "stop":
                logger.warning(
                    "rewrite partial：finish_reason=%s，不使用", choice.finish_reason
                )
                return []
            if not content.strip():
                continue
            queries = _parse_rewrite_payload(content)
            if queries is None:
                continue
            return queries
    logger.warning("rewrite 失败：%d 次尝试均未得到合法检索式", MAX_REWRITE_ATTEMPTS)
    return []


def rrf_fuse(
    hits: dict[tuple[int, str], list[Hit]], cfg: Settings | None = None
) -> list[Recall]:
    """加权 RRF：`score = Σ w_i / (RRF_K + rank_i)`。

    rank 在每个 `(检索式, 路)` 列表内部按分数降序；同一路内 chunk 与 fact 合并排序
    （§C V37 登记了由此产生的"fact 可能压住 chunk 名次"的后果）。
    """
    cfg = cfg or get_settings()
    weights = {"dense": cfg.w_vec, "sparse": cfg.w_bm25, "sparse_raw": cfg.w_bm25_raw}
    recalls: dict[int, Recall] = {}
    for (_query_index, path), path_hits in hits.items():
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
            if path not in recall.paths:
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


def passes_floor(recall: Recall, floor: float | None) -> bool:
    """唯一承重门槛：dense 余弦下限。

    无 dense 命中的候选拿不到余弦，**不参与判定**——否则等于把"两路都命中"重新拉回过滤，
    而 §5.3 明确把它降级为日志标记；`sparse_raw` 的标识符路径也依赖这条放行（§C V40）。
    """
    return floor is None or recall.dense_cosine is None or recall.dense_cosine >= floor


def _log_pool(pool: list[Recall]) -> None:
    """§5.3 第 7 步：原始分数落日志。

    必须在门槛与时间加分算完之后调用——否则 `kept_by_floor` / `in_time_range` 还是默认值，
    日志恒真，Step 6 标定 `COSINE_FLOOR` 与 §10.1 死代码检测就失去依据。
    "两路都命中""rank ≤ 3"只做标记，不参与过滤。
    """
    for recall in pool:
        logger.info(
            "recall pk=%s kind=%s paths=%s best_rank=%s dense=%s bm25=%s bm25_raw=%s "
            "rrf=%.6f in_range=%s kept_by_floor=%s",
            recall.pk,
            recall.kind,
            ",".join(recall.paths),
            recall.best_rank,
            "miss" if recall.dense_cosine is None else f"{recall.dense_cosine:.4f}",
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
    if not turn_ids and not fact_ids:
        return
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
            try:
                await cur.execute(
                    "UPDATE facts SET last_recalled_at = now(), "
                    "recall_count = LEAST(recall_count + 1, %s) WHERE id = ANY(%s)",
                    (RECALL_COUNT_CAP, fact_ids),
                )
            except Exception:
                logger.warning("reinforce 失败：facts=%s", fact_ids, exc_info=True)


async def retrieve(
    queries: str | Sequence[str],
    time_range: tuple[int, int] | None = None,
    cfg: Settings | None = None,
    *,
    clients: AppClients | None = None,
) -> list[Recall]:
    """检索主流程。

    `queries` 是第 1 步改写产出的 1~3 个检索式；`time_range` 是 epoch 秒的闭区间
    `[start, end]`（墙钟时间窗，跨会话可比，§C V33），为 `None` 表示解析不出时间表达式，
    α 项不生效、只做 recency 级 tie-break。
    `clients` 可注入共享客户端（§C V41）。
    """
    cfg = cfg or get_settings()
    query_list = [queries] if isinstance(queries, str) else list(queries)
    pool = rrf_fuse(await recall_paths(query_list, cfg, clients=clients), cfg)

    floor = cfg.retrieve_cosine_floor
    for recall in pool:
        recall.kept_by_floor = passes_floor(recall, floor)
    kept = [recall for recall in pool if recall.kept_by_floor]

    for recall in kept:
        recall.in_time_range = (
            time_range is not None
            and time_range[0] <= recall.created_at <= time_range[1]
        )
        recall.final = apply_time_boost(
            recall.rrf, recall.in_time_range, cfg.time_boost_alpha
        )

    _log_pool(pool)

    kept = await _drop_inactive_facts(kept)

    if time_range is None:
        kept.sort(key=lambda recall: (-recall.final, -recall.created_at))
    else:
        center = (time_range[0] + time_range[1]) / 2
        kept.sort(key=lambda recall: (-recall.final, abs(recall.created_at - center)))

    top = kept[: cfg.retrieve_top_k]
    await _annotate_and_reinforce(top)
    return top


async def _annotate_chunks_only(recalls: list[Recall]) -> None:
    """只贴 chunk 否认标注、不回写 `recall_count`（调试检索只读用）。"""
    turn_ids = [recall.turn_id for recall in recalls if recall.kind == "chunk"]
    if not turn_ids:
        return
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT DISTINCT evidence_turn_id FROM facts "
            "WHERE evidence_turn_id = ANY(%s) "
            "AND status IN ('retracted', 'superseded')",
            (turn_ids,),
        )
        denied = {row[0] for row in await cur.fetchall()}
    for recall in recalls:
        if recall.kind == "chunk" and recall.turn_id in denied:
            recall.annotation = CHUNK_ANNOTATION


def _debug_item(recall: Recall, *, selected: bool) -> dict[str, Any]:
    payload = asdict(recall)
    payload["paths"] = list(recall.paths)
    payload["selected"] = selected
    return payload


async def debug_search(
    queries: str | Sequence[str],
    time_range: tuple[int, int] | None = None,
    cfg: Settings | None = None,
    *,
    clients: AppClients | None = None,
) -> dict[str, Any]:
    """只读检索明细（`/api/memory/search` 用）：复现召回/RRF/门槛/时间加分全流程。

    不调改写 LLM、不写 `recall_count`；fact 非 active 仍丢弃；返回池中全部候选，
    `selected = kept_by_floor 且在 top-k 内`；被门槛拦掉的候选 `kept_by_floor=false`。
    """
    cfg = cfg or get_settings()
    query_list = [queries] if isinstance(queries, str) else list(queries)
    pool = rrf_fuse(await recall_paths(query_list, cfg, clients=clients), cfg)
    floor = cfg.retrieve_cosine_floor
    for recall in pool:
        recall.kept_by_floor = passes_floor(recall, floor)
        recall.in_time_range = (
            time_range is not None
            and time_range[0] <= recall.created_at <= time_range[1]
        )
        recall.final = apply_time_boost(
            recall.rrf, recall.in_time_range, cfg.time_boost_alpha
        )
    _log_pool(pool)

    kept = await _drop_inactive_facts(
        [recall for recall in pool if recall.kept_by_floor]
    )
    dropped = await _drop_inactive_facts(
        [recall for recall in pool if not recall.kept_by_floor]
    )

    if time_range is None:

        def sort_key(recall: Recall) -> tuple[float, int]:
            return (-recall.final, -recall.created_at)
    else:
        center = (time_range[0] + time_range[1]) / 2

        def sort_key(recall: Recall) -> tuple[float, float]:
            return (-recall.final, abs(recall.created_at - center))

    kept.sort(key=sort_key)
    dropped.sort(key=sort_key)
    top = kept[: cfg.retrieve_top_k]
    selected_ids = {id(recall) for recall in top}
    ordered = kept + dropped
    await _annotate_chunks_only(ordered)
    items = [
        _debug_item(recall, selected=id(recall) in selected_ids) for recall in ordered
    ]
    return {
        "queries": query_list,
        "time_range": list(time_range) if time_range is not None else None,
        "items": items,
    }
