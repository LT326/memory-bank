"""长期记忆反思画像（方案 §5.5 / §5.8 / §C V24）。

- 每 `REFLECTION_EVERY_TURNS` 轮触发一次；输入 = 上一版画像（增量）/ 原文（全量）
  + 最近若干轮原文 + 当前 active 档案快照；非思考 JSON 输出 `{"content": ...}`。
- 每 5 次（`REFLECTION_FULL_REFRESH_EVERY`）从会话全部原文全量重算，消除递归漂移。
- 上一版若 `stale=true` 强制全量重算，避免把可能含已撤回事实的旧画像滚入新版本。
- `reflections.range` 为会话内 `turn_index` 闭区间 `[first_turn, max_turn]`（§C V24），
  version 单调递增并保留历史版本；`prepare_reflection` 事务外生成、
  `persist_reflection(conn, draft)` 可加入调用方事务与 `stage=done` 同提交（§5.6 第 4 条）。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from openai import AsyncOpenAI
from psycopg import AsyncConnection
from psycopg.errors import IntegrityError

from app import predicates, usage_meter
from app.clients import async_client_ctx, make_deepseek_client
from app.config import get_settings
from app.db import connection, transaction

logger = logging.getLogger(__name__)

MAX_REFLECTION_ATTEMPTS = 3
REFLECTION_FULL_REFRESH_EVERY = 5
REFLECTION_MAX_TOKENS = 1024


@dataclass(frozen=True)
class Reflection:
    id: int
    session_id: int
    version: int
    range_start: int
    range_end: int
    content: str
    stale: bool = False
    stale_reason: int | None = None


@dataclass(frozen=True)
class ReflectionDraft:
    session_id: int
    version: int
    range_start: int
    range_end: int
    content: str
    full_recompute: bool
    # §C V51：prepare 时观测到的最新版 stale 状态，persist 事务内复查用于发现并发 retract
    observed_latest_stale: bool = False
    observed_stale_reason: int | None = None


class ReflectError(RuntimeError):
    """反思画像 LLM 调用失败或多次重试仍无合法 JSON，交调用方回滚/重试。"""


@dataclass(frozen=True)
class _ReflectionPlan:
    version: int
    range_start: int
    range_end: int
    full_recompute: bool
    raw_start: int


def _plan_reflection(
    latest: Reflection | None,
    *,
    first_turn: int,
    max_turn_index: int,
    every_turns: int,
    refresh_every: int,
    force: bool = False,
    target_end: int | None = None,
) -> _ReflectionPlan | None:
    """纯触发规则：跨过新的 every_turns 边界出一版；每 refresh_every 版全量重算。

    - 以 `boundary = floor(max_turn_index / every_turns) * every_turns` 为触发点：
      即使任务迟到（如 21 轮才执行），仍补上第 20 轮边界对应的版本，range_end=boundary。
    - 增量 raw_start 接在上一版 `range_end + 1`，不丢中间轮次；若落后超过一个边界
      或上一版 stale / 显式 force，则从原文全量重算。
    - stale 最新版或显式 force 时，即使尚未跨过新边界也会重算（T3.10 重算入口）。
    """
    if max_turn_index < first_turn:
        return None
    latest_stale = latest is not None and latest.stale

    if force or latest_stale:
        if target_end is not None:
            target = target_end
        elif latest is not None:
            boundary = (max_turn_index // every_turns) * every_turns
            target = max(latest.range_end, boundary)
        else:
            target = max_turn_index
        if latest is not None:
            target = max(target, latest.range_end)
        target = min(target, max_turn_index)
        if target < first_turn:
            return None
        version = latest.version + 1 if latest is not None else 1
        return _ReflectionPlan(
            version=version,
            range_start=first_turn,
            range_end=target,
            full_recompute=True,
            raw_start=first_turn,
        )

    boundary = (max_turn_index // every_turns) * every_turns
    if boundary < every_turns:
        return None
    if latest is not None and latest.range_end >= boundary:
        return None
    version = latest.version + 1 if latest is not None else 1
    skipped_boundaries = (
        latest is not None and boundary - latest.range_end > every_turns
    )
    full_recompute = skipped_boundaries or (
        refresh_every > 0 and version % refresh_every == 0
    )
    raw_start = first_turn if full_recompute or latest is None else latest.range_end + 1
    return _ReflectionPlan(
        version=version,
        range_start=first_turn,
        range_end=boundary,
        full_recompute=full_recompute,
        raw_start=raw_start,
    )


def _parse_reflection_payload(content: str) -> str | None:
    """解析反思画像 JSON；非法 JSON / 非字符串 / 空白返回 `None` 交调用方重试。"""
    try:
        payload = json.loads(content)
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    value = payload.get("content")
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _format_turns(rows: list[tuple]) -> str:
    lines: list[str] = []
    current_turn: int | None = None
    for turn_index, role, content in rows:
        if turn_index != current_turn:
            lines.append(f"[第{turn_index}轮]")
            current_turn = int(turn_index)
        lines.append(f"{role}: {content}")
    return "\n".join(lines) or "（无）"


def _format_active_facts(facts: list[str]) -> str:
    if not facts:
        return "（无）"
    return "\n".join(f"- {fact}" for fact in facts)


def _build_reflection_prompt(
    *,
    raw_turns: str,
    active_facts: list[str],
    previous: Reflection | None,
    full_recompute: bool,
    recent_turns: int,
) -> str:
    previous_block = ""
    if previous is not None and not full_recompute:
        previous_block = f"<<<上一版反思画像（用于滚动合并）>>>\n{previous.content}\n"
    if full_recompute:
        mode = (
            "本次从原文全量重算：只依据下面的全部历史原文与当前 active 档案快照，"
            "不要参考旧画像。"
        )
        raw_label = "会话全部历史原文"
    elif previous is None:
        mode = f"这是首次反思画像：依据下面最近 {recent_turns} 轮原文与当前 active 档案快照生成。"
        raw_label = f"最近 {recent_turns} 轮原文"
    else:
        mode = (
            f"把上一版反思画像与下面最近 {recent_turns} 轮原文合并更新，"
            "并参考当前 active 档案快照。"
        )
        raw_label = f"最近 {recent_turns} 轮原文"
    return (
        "你在做长期记忆的反思画像更新。只输出 json，不要解释。\n"
        '格式样例：{"content": "用户画像反思正文"}\n'
        f"要求：{mode}\n"
        "1. 输出 content 字段，写一段简洁的用户反思画像（关注点、沟通偏好、"
        "近期状态等），约 200 token 以内。\n"
        "2. 明确禁止重述档案 facts 中的事实（姓名 / 生日 / 职业 / 城市 / 家人 / "
        "过敏 / 喜欢 / 讨厌等条目）；尤其不得写入任何已撤回（retracted）或"
        "已更新（superseded）的事实。\n"
        "3. 只依据给定原文、已有画像与当前 active 档案快照，不编造未出现的信息。\n\n"
        f"{previous_block}"
        "<<<当前 active 档案快照（禁止在画像中重述这些事实）>>>\n"
        f"{_format_active_facts(active_facts)}\n"
        f"<<<{raw_label}>>>\n{raw_turns}\n<<<结束>>>"
    )


async def _generate_reflection(
    prompt: str,
    *,
    version: int,
    range_start: int,
    range_end: int,
    full_recompute: bool,
    client: AsyncOpenAI | None = None,
) -> str:
    cfg = get_settings()
    async with async_client_ctx(cfg, client, "deepseek", make_deepseek_client) as llm:
        for attempt in range(1, MAX_REFLECTION_ATTEMPTS + 1):
            try:
                response = await llm.chat.completions.create(
                    model=cfg.deepseek_aux_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=REFLECTION_MAX_TOKENS,
                    response_format={"type": "json_object"},
                    extra_body={"thinking": {"type": "disabled"}},
                )
            except Exception as exc:
                logger.warning("reflection 调用失败：%s", type(exc).__name__)
                raise ReflectError("reflection LLM call failed") from exc
            usage_meter.record_usage(
                "reflect", cfg.deepseek_aux_model, getattr(response, "usage", None)
            )
            if not response.choices:
                continue
            choice = response.choices[0]
            content = choice.message.content or ""
            usage = getattr(response, "usage", None)
            details = getattr(usage, "completion_tokens_details", None)
            reasoning_tokens = (
                getattr(details, "reasoning_tokens", None) if details else None
            )
            completion_tokens = getattr(usage, "completion_tokens", None)
            logger.info(
                "reflection attempt=%d version=%d range=%d-%d full_recompute=%s "
                "finish_reason=%s reasoning_tokens=%s completion_tokens=%s "
                "content_blank=%s",
                attempt,
                version,
                range_start,
                range_end,
                full_recompute,
                choice.finish_reason,
                reasoning_tokens,
                completion_tokens,
                not content.strip(),
            )
            if reasoning_tokens not in (None, 0):
                logger.error(
                    "reflection 漏关思考：reasoning_tokens=%s", reasoning_tokens
                )
            if choice.finish_reason != "stop":
                logger.warning(
                    "reflection partial：finish_reason=%s，不使用",
                    choice.finish_reason,
                )
                raise ReflectError(f"reflection partial: {choice.finish_reason}")
            if (
                isinstance(completion_tokens, int)
                and completion_tokens > REFLECTION_MAX_TOKENS
            ):
                logger.warning(
                    "reflection 超长：completion_tokens=%s > max_tokens=%s",
                    completion_tokens,
                    REFLECTION_MAX_TOKENS,
                )
                continue
            if not content.strip():
                continue
            parsed = _parse_reflection_payload(content)
            if parsed is None:
                continue
            return parsed
    logger.warning(
        "reflection 失败：%d 次尝试均未得到合法 JSON", MAX_REFLECTION_ATTEMPTS
    )
    raise ReflectError("reflection LLM returned no valid profile")


async def prepare_reflection(
    session_id: int,
    *,
    force: bool = False,
    range_end: int | None = None,
    client: AsyncOpenAI | None = None,
) -> ReflectionDraft | None:
    """读 DB + 调 LLM 生成反思画像草稿，不写库；未到触发轮次返回 `None`。

    `force=True, range_end=...` 供 T3.10 的 stale 重算 job 对齐入队区间；最新版为
    `stale=true` 时默认路径也会自动强制全量重算。LLM 调用期间不持有 PostgreSQL 事务；
    T3.9 可在事务外调用本函数，再在事务内用 `persist_reflection(conn, draft)` 与
    `stage=done` 一起提交。
    """
    cfg = get_settings()
    every_turns = cfg.reflection_every_turns

    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT max(turn_index), min(turn_index) FROM turns WHERE session_id = %s",
            (session_id,),
        )
        bounds = await cur.fetchone()
        if bounds is None or bounds[0] is None:
            return None
        max_turn_index = int(bounds[0])
        first_turn = int(bounds[1])

        await cur.execute(
            "SELECT id, session_id, version, range_start, range_end, content, "
            "stale, stale_reason FROM reflections WHERE session_id = %s "
            "ORDER BY version DESC LIMIT 1",
            (session_id,),
        )
        latest_row = await cur.fetchone()
        latest = (
            Reflection(
                id=int(latest_row[0]),
                session_id=int(latest_row[1]),
                version=int(latest_row[2]),
                range_start=int(latest_row[3]),
                range_end=int(latest_row[4]),
                content=latest_row[5],
                stale=bool(latest_row[6]),
                stale_reason=latest_row[7],
            )
            if latest_row is not None
            else None
        )
        plan = _plan_reflection(
            latest,
            first_turn=first_turn,
            max_turn_index=max_turn_index,
            every_turns=every_turns,
            refresh_every=REFLECTION_FULL_REFRESH_EVERY,
            force=force,
            target_end=range_end,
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

        await cur.execute(
            "SELECT subject, predicate, object FROM facts "
            "WHERE status = 'active' ORDER BY subject, predicate, object"
        )
        fact_rows = list(await cur.fetchall())

    active_facts = [
        predicates.render_fact(subject, predicate, obj)
        for subject, predicate, obj in fact_rows
    ]
    recent_turns = plan.range_end - plan.raw_start + 1
    prompt = _build_reflection_prompt(
        raw_turns=_format_turns(raw_rows),
        active_facts=active_facts,
        previous=latest,
        full_recompute=plan.full_recompute,
        recent_turns=recent_turns,
    )
    content = await _generate_reflection(
        prompt,
        version=plan.version,
        range_start=plan.range_start,
        range_end=plan.range_end,
        full_recompute=plan.full_recompute,
        client=client,
    )
    return ReflectionDraft(
        session_id=session_id,
        version=plan.version,
        range_start=plan.range_start,
        range_end=plan.range_end,
        content=content,
        full_recompute=plan.full_recompute,
        observed_latest_stale=bool(latest.stale) if latest is not None else False,
        observed_stale_reason=latest.stale_reason if latest is not None else None,
    )


async def persist_reflection(
    conn: AsyncConnection, draft: ReflectionDraft
) -> Reflection:
    """把画像草稿写入 `reflections`；外层已有事务时退化为 savepoint。

    §C V51：若 prepare 期间发生 retract/supersede（旧最新版出现/变化了 stale），
    新版本以 `stale=true` 继承原因落库且不清除旧 stale，由 pipeline 同事务补入队重算；
    正常或针对已观测 stale 的全量重算则插入 fresh 版本并清旧 stale。
    """
    try:
        async with transaction(conn), conn.cursor() as cur:
            await cur.execute(
                "SELECT version, stale, stale_reason FROM reflections "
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
                "INSERT INTO reflections (session_id, version, range_start, "
                "range_end, content, stale, stale_reason) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                "RETURNING id, stale, stale_reason",
                (
                    draft.session_id,
                    draft.version,
                    draft.range_start,
                    draft.range_end,
                    draft.content,
                    inherited_stale,
                    inherited_reason,
                ),
            )
            inserted = await cur.fetchone()
            if not inherited_stale:
                # §5.8：新版本落库即完成重算，同一事务内清掉旧版本的 stale 标记
                await cur.execute(
                    "UPDATE reflections SET stale = false, stale_reason = NULL "
                    "WHERE session_id = %s AND version < %s AND stale = true",
                    (draft.session_id, draft.version),
                )
    except IntegrityError as exc:
        raise ReflectError("reflection version conflict") from exc
    logger.info(
        "reflection written session=%s version=%d range=%d-%d full_recompute=%s",
        draft.session_id,
        draft.version,
        draft.range_start,
        draft.range_end,
        draft.full_recompute,
    )
    return Reflection(
        id=int(inserted[0]),
        session_id=draft.session_id,
        version=draft.version,
        range_start=draft.range_start,
        range_end=draft.range_end,
        content=draft.content,
        stale=bool(inserted[1]),
        stale_reason=inserted[2],
    )


async def maybe_reflect(
    session_id: int,
    *,
    force: bool = False,
    range_end: int | None = None,
    client: AsyncOpenAI | None = None,
) -> Reflection | None:
    """跨过新边界或最新版 stale 时生成/更新反思画像；否则返回 `None`。

    LLM 生成与落库分离（与 T3.7 摘要同构）：LLM 期间不持有数据库事务，
    T3.9 在事务内调用 `persist_reflection(conn, draft)` 可与 `stage=done` 同提交。
    T3.10 重算可传 `force=True, range_end=job.range_end` 强制对齐区间。
    """
    draft = await prepare_reflection(
        session_id, force=force, range_end=range_end, client=client
    )
    if draft is None:
        return None
    async with connection() as conn:
        return await persist_reflection(conn, draft)
