"""短期记忆：8 轮窗口 + 滚动摘要（方案 §5.1 / §5.6 第 4 条 / §5.8 / §C V24）。

- 窗口：最近 `SHORT_TERM_WINDOW_TURNS` 轮完整原文（默认 8 轮）。
- 滚动摘要：溢出轮次攒够 `SUMMARY_BATCH_TURNS` 轮才触发；输入含被压缩轮次原文
  （增量合并上一版摘要）；每 `SUMMARY_FULL_REFRESH_EVERY` 次从原文全量重摘；
  三段结构化输出（topic / open_items / tone），总长受 `SUMMARY_MAX_TOKENS` 约束。
- 落库：`summaries` 的 range 是会话内 `turn_index` 闭区间（§C V24），version 单调递增。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from openai import AsyncOpenAI
from psycopg import AsyncConnection
from psycopg.errors import IntegrityError

from app import usage_meter
from app.clients import async_client_ctx, make_deepseek_client
from app.config import get_settings
from app.db import connection, transaction

logger = logging.getLogger(__name__)

MAX_SUMMARY_ATTEMPTS = 3


@dataclass(frozen=True)
class Message:
    id: int
    turn_id: int
    turn_index: int
    role: str
    content: str


@dataclass(frozen=True)
class Summary:
    id: int
    session_id: int
    version: int
    range_start: int
    range_end: int
    topic: str
    open_items: str
    tone: str
    stale: bool = False
    stale_reason: int | None = None


class SummarizeError(RuntimeError):
    """滚动摘要 LLM 调用失败或多次重试仍无合法 JSON，交调用方回滚/重试。"""


@dataclass(frozen=True)
class SummaryDraft:
    session_id: int
    version: int
    range_start: int
    range_end: int
    topic: str
    open_items: str
    tone: str
    full_refresh: bool
    # §C V51：prepare 时观测到的最新版 stale 状态，persist 事务内复查用于发现并发 retract
    observed_latest_stale: bool = False
    observed_stale_reason: int | None = None


@dataclass(frozen=True)
class _SummaryPlan:
    version: int
    range_start: int
    range_end: int
    full_refresh: bool
    raw_start: int


def _plan_summary(
    latest: Summary | None,
    *,
    first_overflow: int,
    overflow_end: int,
    new_turn_count: int,
    batch_turns: int,
    refresh_every: int,
    force: bool = False,
    target_end: int | None = None,
    max_turn_index: int | None = None,
) -> _SummaryPlan | None:
    """纯触发规则：攒够一批才出下一版；stale / force 强制原文全量重摘。"""
    if force or (latest is not None and latest.stale):
        if target_end is not None:
            target = target_end
        elif latest is not None:
            target = max(latest.range_end, overflow_end)
        else:
            target = overflow_end
        if latest is not None:
            target = max(target, latest.range_end)
        if max_turn_index is not None:
            target = min(target, max_turn_index)
        if target < 1:
            return None
        version = latest.version + 1 if latest is not None else 1
        range_start = latest.range_start if latest is not None else first_overflow
        if range_start < 1 or range_start > target:
            return None
        return _SummaryPlan(
            version=version,
            range_start=range_start,
            range_end=target,
            full_refresh=True,
            raw_start=range_start,
        )
    if new_turn_count < batch_turns:
        return None
    version = latest.version + 1 if latest is not None else 1
    range_start = latest.range_start if latest is not None else first_overflow
    full_refresh = refresh_every > 0 and version % refresh_every == 0
    raw_start = range_start if full_refresh or latest is None else latest.range_end + 1
    return _SummaryPlan(
        version=version,
        range_start=range_start,
        range_end=overflow_end,
        full_refresh=full_refresh,
        raw_start=raw_start,
    )


async def build_window(session_id: int) -> list[Message]:
    """返回该会话最近 `SHORT_TERM_WINDOW_TURNS` 轮的完整原文，按时间正序。"""
    cfg = get_settings()
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT m.id, m.turn_id, t.turn_index, m.role, m.content "
            "FROM messages m JOIN turns t ON t.id = m.turn_id "
            "JOIN ("
            "SELECT id FROM turns WHERE session_id = %s "
            "ORDER BY turn_index DESC LIMIT %s"
            ") recent ON recent.id = t.id "
            "ORDER BY t.turn_index ASC, m.id ASC",
            (session_id, cfg.short_term_window_turns),
        )
        rows = await cur.fetchall()
    return [
        Message(
            id=int(row[0]),
            turn_id=int(row[1]),
            turn_index=int(row[2]),
            role=row[3],
            content=row[4],
        )
        for row in rows
    ]


def _parse_summary_payload(content: str) -> tuple[str, str, str] | None:
    """解析三段结构化摘要；非法 JSON / 缺字段 / 空白字段返回 `None` 交调用方重试。"""
    try:
        payload = json.loads(content)
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    values: list[str] = []
    for key in ("topic", "open_items", "tone"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            return None
        values.append(value.strip())
    return values[0], values[1], values[2]


def _format_turns(rows: list[tuple]) -> str:
    lines: list[str] = []
    current_turn: int | None = None
    for turn_index, role, content in rows:
        if turn_index != current_turn:
            lines.append(f"[第{turn_index}轮]")
            current_turn = int(turn_index)
        lines.append(f"{role}: {content}")
    return "\n".join(lines) or "（无）"


def _build_summary_prompt(
    *,
    raw_turns: str,
    previous: Summary | None,
    full_refresh: bool,
    max_tokens: int,
) -> str:
    previous_block = ""
    if previous is not None and not full_refresh:
        previous_block = (
            "<<<上一版摘要（覆盖较早轮次，用于滚动合并）>>>\n"
            f"话题：{previous.topic}\n"
            f"未决事项：{previous.open_items}\n"
            f"情绪基调：{previous.tone}\n"
        )
    if full_refresh:
        mode = "这是全量重摘：只依据下面的全部原文重新生成，不要参考旧摘要。"
        basis = "3. 只依据下面给出的原文，不编造未出现的信息。\n"
        raw_label = "全部溢出轮次原文"
    elif previous is None:
        mode = "这是首次摘要：依据下面的溢出轮次原文生成摘要。"
        basis = "3. 只依据下面给出的原文，不编造未出现的信息。\n"
        raw_label = "溢出轮次原文"
    else:
        mode = "把上一版摘要与下面的新增原文合并成新的滚动摘要。"
        basis = "3. 只依据给定原文与已有摘要，不编造未出现的信息。\n"
        raw_label = "本轮新增溢出轮次原文"
    return (
        "你在做短期记忆滚动摘要。只输出 json，不要解释。\n"
        '格式样例：{"topic": "话题摘要", "open_items": "未决事项摘要", '
        '"tone": "情绪基调摘要"}\n'
        f"要求：{mode}\n"
        f"1. 输出 topic / open_items / tone 三个字段，总长度不超过 {max_tokens} token；"
        "没有未决事项就写“无”。\n"
        "2. 不重述长期档案 facts 中的事实；尤其不得重述已撤回（retracted）"
        "或已更新（superseded）的事实。\n"
        f"{basis}\n"
        f"{previous_block}"
        f"<<<{raw_label}>>>\n{raw_turns}\n<<<结束>>>"
    )


async def _generate_summary(
    prompt: str,
    *,
    version: int,
    range_start: int,
    range_end: int,
    full_refresh: bool,
    max_tokens: int,
    client: AsyncOpenAI | None = None,
) -> tuple[str, str, str]:
    cfg = get_settings()
    async with async_client_ctx(cfg, client, "deepseek", make_deepseek_client) as llm:
        for attempt in range(1, MAX_SUMMARY_ATTEMPTS + 1):
            try:
                response = await llm.chat.completions.create(
                    model=cfg.deepseek_aux_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                    extra_body={"thinking": {"type": "disabled"}},
                )
            except Exception as exc:
                logger.warning("summarize 调用失败：%s", type(exc).__name__)
                raise SummarizeError("summarize LLM call failed") from exc
            if not response.choices:
                usage_meter.record_usage(
                    "summarize",
                    cfg.deepseek_aux_model,
                    getattr(response, "usage", None),
                    meta={
                        "version": version,
                        "attempt": attempt,
                        "finish_reason": None,
                    },
                )
                continue
            choice = response.choices[0]
            content = choice.message.content or ""
            usage = getattr(response, "usage", None)
            usage_meter.record_usage(
                "summarize",
                cfg.deepseek_aux_model,
                usage,
                meta={
                    "version": version,
                    "attempt": attempt,
                    "finish_reason": choice.finish_reason,
                },
            )
            details = getattr(usage, "completion_tokens_details", None)
            reasoning_tokens = (
                getattr(details, "reasoning_tokens", None) if details else None
            )
            completion_tokens = getattr(usage, "completion_tokens", None)
            logger.info(
                "summarize attempt=%d version=%d range=%d-%d full_refresh=%s "
                "finish_reason=%s reasoning_tokens=%s completion_tokens=%s "
                "content_blank=%s",
                attempt,
                version,
                range_start,
                range_end,
                full_refresh,
                choice.finish_reason,
                reasoning_tokens,
                completion_tokens,
                not content.strip(),
            )
            if reasoning_tokens not in (None, 0):
                logger.error(
                    "summarize 漏关思考：reasoning_tokens=%s", reasoning_tokens
                )
            if choice.finish_reason != "stop":
                logger.warning(
                    "summarize partial：finish_reason=%s，不使用", choice.finish_reason
                )
                raise SummarizeError(f"summarize partial: {choice.finish_reason}")
            if isinstance(completion_tokens, int) and completion_tokens > max_tokens:
                logger.warning(
                    "summarize 超长：completion_tokens=%s > max_tokens=%s",
                    completion_tokens,
                    max_tokens,
                )
                continue
            if not content.strip():
                continue
            parsed = _parse_summary_payload(content)
            if parsed is None:
                continue
            return parsed
    logger.warning(
        "summarize 失败：%d 次尝试均未得到合法三段 JSON", MAX_SUMMARY_ATTEMPTS
    )
    raise SummarizeError("summarize LLM returned no valid summary")


async def prepare_summary(
    session_id: int,
    *,
    force: bool = False,
    range_end: int | None = None,
    client: AsyncOpenAI | None = None,
) -> SummaryDraft | None:
    """读 DB + 调 LLM 生成摘要草稿，不写库；未达阈值返回 `None`。

    `force=True, range_end=...` 供 T3.10 的 stale 重算 job 对齐入队区间；最新版为
    `stale=true` 时默认路径也会强制按原文全量重摘（即使新溢出不足一批）。
    LLM 调用期间不持有 PostgreSQL 事务（风险 11）；T3.9 在事务外调用本函数，
    再在调用方事务内用 `persist_summary(conn, draft)` 与 `stage=done` 一起提交。
    """
    cfg = get_settings()
    window_turns = cfg.short_term_window_turns
    batch_turns = cfg.summary_batch_turns
    refresh_every = cfg.summary_full_refresh_every
    max_tokens = cfg.summary_max_tokens

    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT max(turn_index) FROM turns WHERE session_id = %s",
            (session_id,),
        )
        row = await cur.fetchone()
        max_turn_index = row[0] if row else None
        if max_turn_index is None:
            return None
        max_turn_index = int(max_turn_index)

        await cur.execute(
            "SELECT id, session_id, version, range_start, range_end, topic, "
            "open_items, tone, stale, stale_reason FROM summaries "
            "WHERE session_id = %s ORDER BY version DESC LIMIT 1",
            (session_id,),
        )
        latest_row = await cur.fetchone()
        latest = (
            Summary(
                id=int(latest_row[0]),
                session_id=int(latest_row[1]),
                version=int(latest_row[2]),
                range_start=int(latest_row[3]),
                range_end=int(latest_row[4]),
                topic=latest_row[5],
                open_items=latest_row[6],
                tone=latest_row[7],
                stale=bool(latest_row[8]),
                stale_reason=latest_row[9],
            )
            if latest_row is not None
            else None
        )

        if force or (latest is not None and latest.stale):
            overflow_now = max_turn_index - window_turns
            if range_end is not None:
                target = range_end
            elif latest is not None:
                target = max(
                    latest.range_end,
                    overflow_now if overflow_now >= 1 else latest.range_end,
                )
            else:
                target = overflow_now if overflow_now >= 1 else max_turn_index
            target = min(int(target), max_turn_index)
            if target < 1:
                return None
            if latest is not None:
                first_overflow = latest.range_start
            else:
                await cur.execute(
                    "SELECT min(turn_index) FROM turns WHERE session_id = %s "
                    "AND turn_index <= %s",
                    (session_id, target),
                )
                min_row = await cur.fetchone()
                if min_row is None or min_row[0] is None:
                    return None
                first_overflow = int(min_row[0])
            plan = _plan_summary(
                latest,
                first_overflow=first_overflow,
                overflow_end=target,
                new_turn_count=batch_turns,
                batch_turns=batch_turns,
                refresh_every=refresh_every,
                force=force,
                target_end=target,
                max_turn_index=max_turn_index,
            )
        else:
            overflow_end = max_turn_index - window_turns
            if overflow_end < 1:
                return None
            last_end = latest.range_end if latest is not None else 0
            await cur.execute(
                "SELECT count(*) FROM turns WHERE session_id = %s "
                "AND turn_index > %s AND turn_index <= %s",
                (session_id, last_end, overflow_end),
            )
            new_turn_count = int((await cur.fetchone())[0])
            if new_turn_count < batch_turns:
                return None
            await cur.execute(
                "SELECT min(turn_index), max(turn_index) FROM turns "
                "WHERE session_id = %s AND turn_index <= %s",
                (session_id, overflow_end),
            )
            min_row = await cur.fetchone()
            first_overflow = int(min_row[0])
            actual_end = int(min_row[1])
            plan = _plan_summary(
                latest,
                first_overflow=first_overflow,
                overflow_end=actual_end,
                new_turn_count=new_turn_count,
                batch_turns=batch_turns,
                refresh_every=refresh_every,
            )
        if plan is None:
            return None

        await cur.execute(
            "SELECT t.turn_index, m.role, m.content FROM turns t "
            "JOIN messages m ON m.turn_id = t.id "
            "WHERE t.session_id = %s AND t.turn_index BETWEEN %s AND %s "
            "ORDER BY t.turn_index ASC, m.id ASC",
            (session_id, plan.raw_start, plan.range_end),
        )
        raw_rows = list(await cur.fetchall())

    prompt = _build_summary_prompt(
        raw_turns=_format_turns(raw_rows),
        previous=latest,
        full_refresh=plan.full_refresh,
        max_tokens=max_tokens,
    )
    topic, open_items, tone = await _generate_summary(
        prompt,
        version=plan.version,
        range_start=plan.range_start,
        range_end=plan.range_end,
        full_refresh=plan.full_refresh,
        max_tokens=max_tokens,
        client=client,
    )
    return SummaryDraft(
        session_id=session_id,
        version=plan.version,
        range_start=plan.range_start,
        range_end=plan.range_end,
        topic=topic,
        open_items=open_items,
        tone=tone,
        full_refresh=plan.full_refresh,
        observed_latest_stale=bool(latest.stale) if latest is not None else False,
        observed_stale_reason=latest.stale_reason if latest is not None else None,
    )


async def persist_summary(conn: AsyncConnection, draft: SummaryDraft) -> Summary:
    """把摘要草稿写入 `summaries`；传入调用方连接，外层已有事务时退化为 savepoint。

    §C V51：若 prepare 期间发生 retract/supersede（旧最新版出现/变化了 stale），
    新版本以 `stale=true` 继承原因落库且不清除旧 stale，由 pipeline 同事务补入队重算；
    正常或针对已观测 stale 的全量重算则插入 fresh 版本并清旧 stale。
    """
    try:
        async with transaction(conn), conn.cursor() as cur:
            await cur.execute(
                "SELECT version, stale, stale_reason FROM summaries "
                "WHERE session_id = %s AND version < %s "
                "ORDER BY version DESC LIMIT 1 FOR UPDATE",
                (draft.session_id, draft.version),
            )
            previous = await cur.fetchone()
            inherited_stale = False
            inherited_reason: int | None = None
            if previous is not None and bool(previous[1]):
                observed_stale = bool(getattr(draft, "observed_latest_stale", False))
                observed_reason = getattr(draft, "observed_stale_reason", None)
                if not observed_stale or previous[2] != observed_reason:
                    inherited_stale = True
                    inherited_reason = previous[2]
            await cur.execute(
                "INSERT INTO summaries (session_id, version, range_start, "
                "range_end, topic, open_items, tone, stale, stale_reason) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "RETURNING id, stale, stale_reason",
                (
                    draft.session_id,
                    draft.version,
                    draft.range_start,
                    draft.range_end,
                    draft.topic,
                    draft.open_items,
                    draft.tone,
                    inherited_stale,
                    inherited_reason,
                ),
            )
            inserted = await cur.fetchone()
            if not inherited_stale:
                # §5.8：新版本落库即完成重算，同一事务内清掉旧版本的 stale 标记
                await cur.execute(
                    "UPDATE summaries SET stale = false, stale_reason = NULL "
                    "WHERE session_id = %s AND version < %s AND stale = true",
                    (draft.session_id, draft.version),
                )
    except IntegrityError as exc:
        raise SummarizeError("summarize version conflict") from exc
    logger.info(
        "summary written session=%s version=%d range=%d-%d full_refresh=%s",
        draft.session_id,
        draft.version,
        draft.range_start,
        draft.range_end,
        draft.full_refresh,
    )
    return Summary(
        id=int(inserted[0]),
        session_id=draft.session_id,
        version=draft.version,
        range_start=draft.range_start,
        range_end=draft.range_end,
        topic=draft.topic,
        open_items=draft.open_items,
        tone=draft.tone,
        stale=bool(inserted[1]),
        stale_reason=inserted[2],
    )


async def maybe_summarize(
    session_id: int,
    *,
    client: AsyncOpenAI | None = None,
) -> Summary | None:
    """溢出轮次攒够一批才生成滚动摘要；未达阈值返回 `None`。

    LLM 生成（`prepare_summary`）与写库（`persist_summary`）分离，LLM 调用期间
    不持有数据库事务；T3.9 需要把摘要写入与 `stage=done` 放进同一事务时，在事务外
    调 `prepare_summary`，事务内调 `persist_summary(conn, draft)`（§5.6 第 4 条）。
    """
    draft = await prepare_summary(session_id, client=client)
    if draft is None:
        return None
    async with connection() as conn:
        return await persist_summary(conn, draft)
