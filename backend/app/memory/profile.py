"""长期记忆档案：事实抽取 + 冲突消解 + fact 索引（方案 §5.2 / §5.4 / §5.6 / §C V27）。

- 抽取：非思考 JSON 抽取本轮候选事实；predicate 命中受控词表、subject 经注册表归一、
  object 确定性归一化、每条带证据字段。表外一律丢弃并记日志（只落 episodic 不落 facts）。
- 消解：cardinality 规则优先（single → superseded + supersedes_id 版本链；multi → ADD；
  重复确认走部分唯一索引 upsert）；高精度否定句式走软删除；复杂表达按轮批量交 LLM。
  写入由调用方事务兜底（resolve 内部用 savepoint 包住全部写入，不与外层事务冲突）。
- fact_index：active fact 渲染文本 → 百炼 embedding → Milvus upsert；非 active 按 pk
  delete（幂等）。调用方须先提交 PG，写入 Milvus 成功后再开单独事务标 `stage=done`。
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from openai import AsyncOpenAI
from psycopg import AsyncConnection

from app import predicates, usage_meter
from app.clients import (
    AppClients,
    async_client_ctx,
    get_shared_clients,
    make_deepseek_client,
    make_milvus_client,
    milvus_client_ctx,
)
from app.config import get_settings
from app.db import connection, transaction
from app.embedding import embed_texts
from app.memory import jobs
from app.text_norm import build_text_raw

logger = logging.getLogger(__name__)

MAX_EXTRACT_ATTEMPTS = 3
# 单条输入上限：超长粘贴会把 prompt 撑大（重试 3 次）
MAX_EXTRACT_INPUT_CHARS = 4000
MAX_RESOLVE_ATTEMPTS = 3

Action = Literal["ADD", "UPDATE", "DELETE", "NOOP"]
ACTIONS: tuple[str, ...] = ("ADD", "UPDATE", "DELETE", "NOOP")

# 高精度否定句式（§5.4 第 2 条）：只有这些才走规则 DELETE，宁可不删也不误删
# 覆盖设计 §1 验收 2 原句「我再也不吃苹果了」及「不再/再也不/不讨厌…了」词序；
# 谓词动词含 likes/dislikes 对应的「喜欢/讨厌」，其余模糊表达仍交 LLM 裁决。
_NEGATION_VERBS = r"(?:喜欢|讨厌|吃|喝|用|玩|看|去|做)"
_NEGATION_PATTERNS = (
    re.compile(rf"我(?:现在|目前|已经)?(?:不再|再也不){_NEGATION_VERBS}"),
    re.compile(
        rf"我(?:现在|目前|已经)?(?:再也|再)?不(?:再)?{_NEGATION_VERBS}"
        r"[^，。！？；,.!?;]+?了"
    ),
    re.compile(r"我(?:已经)?戒了"),
)
# 未命中高精度否定、但原文含否定/转折/历史对比线索的候选交 LLM 裁决
_COMPLEX_CUE_RE = re.compile(r"不|没|戒|以前|曾经|过去|原来")
_PREFERENCE_PREDICATES: tuple[str, ...] = ("likes", "dislikes")


@dataclass(frozen=True)
class FactCandidate:
    subject: str
    predicate: str
    object: str
    evidence_turn_id: int | None = None
    evidence_quote: str | None = None


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit]


def validate_candidate(candidate: FactCandidate) -> FactCandidate | None:
    """校验并归一单条候选；不合规返回 `None`。

    - predicate 必须经 `get_predicate()` 命中词表，并归一为 canonical name；
    - subject 必须经 `canonical_subject()` 归一为 canonical subject；
    - object 必须经 `normalize_object()` 归一且非空；
    - `evidence_turn_id` 与 `evidence_quote` 必填（DB 两列 NOT NULL）。
    表外 predicate / subject 的 `unknown_predicate` / `unknown_subject` 日志由
    `app.predicates` 记录；证据缺失等结构性丢弃由本模块记 `drop_candidate`。
    """
    if (
        not isinstance(candidate.evidence_turn_id, int)
        or isinstance(candidate.evidence_turn_id, bool)
        or candidate.evidence_turn_id <= 0
    ):
        logger.warning("drop_candidate: missing or invalid evidence_turn_id")
        return None
    if not isinstance(candidate.evidence_quote, str) or not (
        candidate.evidence_quote.strip()
    ):
        logger.warning(
            "drop_candidate: missing evidence_quote turn_id=%s",
            candidate.evidence_turn_id,
        )
        return None
    if not all(
        isinstance(value, str)
        for value in (candidate.subject, candidate.predicate, candidate.object)
    ):
        logger.warning(
            "drop_candidate: non-string field turn_id=%s", candidate.evidence_turn_id
        )
        return None

    predicate = predicates.get_predicate(candidate.predicate)
    if predicate is None:
        return None
    subject = predicates.canonical_subject(candidate.subject)
    if subject is None:
        return None
    obj = predicates.normalize_object(candidate.object)
    if not obj:
        logger.warning(
            "drop_candidate: empty object turn_id=%s", candidate.evidence_turn_id
        )
        return None
    return FactCandidate(
        subject=subject,
        predicate=predicate.name,
        object=obj,
        evidence_turn_id=candidate.evidence_turn_id,
        evidence_quote=candidate.evidence_quote.strip(),
    )


def _parse_extract_payload(content: str, turn_id: int) -> list[FactCandidate] | None:
    """解析抽取 JSON → 原始候选（尚未做词表/证据校验）。

    非法 JSON 或顶层 schema 不符返回 `None` 交给调用方重试；合法的空候选集
    （`{"facts": []}`）返回空列表——"本轮没有可抽取事实"是正常结果，**不重试**。
    `evidence_turn_id` 由调用方传入的 turn_id 填充，不信任模型输出。
    """
    try:
        payload = json.loads(content)
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    facts = payload.get("facts")
    if not isinstance(facts, list):
        return None
    candidates: list[FactCandidate] = []
    for item in facts:
        if not isinstance(item, dict):
            logger.warning("drop_candidate: payload item is not an object")
            continue
        subject = item.get("subject")
        predicate = item.get("predicate")
        obj = item.get("object")
        quote = item.get("evidence_quote")
        if not all(isinstance(value, str) for value in (subject, predicate, obj)):
            logger.warning("drop_candidate: malformed payload fields")
            continue
        candidates.append(
            FactCandidate(
                subject=subject,
                predicate=predicate,
                object=obj,
                evidence_turn_id=turn_id,
                evidence_quote=quote if isinstance(quote, str) else None,
            )
        )
    return candidates


def _build_prompt(turn_text: str) -> str:
    predicate_options = "、".join(
        f"{predicate.name}（{predicate.display_name}）"
        for predicate in predicates.PREDICATES.values()
    )
    return (
        "你在做长期记忆事实抽取。只输出 json，不要解释。\n"
        '格式样例：{"facts": [{"subject": "我", "predicate": "likes", '
        '"object": "香蕉", "evidence_quote": "我最喜欢的水果是香蕉"}]}\n'
        f"predicate 只能从这个词表里选：{predicate_options}。\n"
        "subject 只能写：我 / 用户 / 妹妹 / 我妹妹 / 小妹 / 妈妈 / 我妈 / 母亲 / "
        "朋友<名字>（例如 我朋友小明）；\n"
        "object 写最简短的客体值（如 香蕉、武汉、花生）；\n"
        "用户在否定、放弃或撤回过去的偏好/信息时也要输出候选（如“我再也不吃苹果了”"
        "“我现在不讨厌熬夜了”）：predicate 填被否定信息对应的谓词（不再吃→likes、"
        "不讨厌→dislikes、不再住→city），object 填被否定的事物，逐字摘录否定原句；\n"
        "evidence_quote 必须是本轮原文中的连续片段，逐字摘录；\n"
        '没有可抽取的事实时输出 {"facts": []}。\n\n'
        "<<<本轮用户消息>>>\n"
        f"{_clip(turn_text, MAX_EXTRACT_INPUT_CHARS)}\n"
        "<<<结束>>>"
    )


class ExtractError(RuntimeError):
    """严格模式下的抽取失败（pipeline 用于落 failed/partial 并允许重放）。"""


async def extract_facts(
    turn_text: str,
    turn_id: int,
    *,
    raise_on_failure: bool = False,
    client: AsyncOpenAI | None = None,
) -> list[FactCandidate]:
    """§5.4 第 5 条：本轮原文 → 候选事实（非思考 JSON，不写库）。

    强制关思考、`temperature=0`、`max_tokens` 显式设、prompt 含 json 字样与格式样例；
    content 空白或 schema 不符重试；`finish_reason != stop` 判 partial 不使用；
    默认调用失败返回空列表（辅助失败不打断主聊天链路）；`raise_on_failure=True`
    时改为抛 `ExtractError`（partial 消息含 `partial`），供 pipeline 记录状态并重放。
    输出逐条过 `validate_candidate()`，表外 predicate / subject 与缺证据字段的候选在此丢弃。
    `client` 可注入共享客户端（§C V41）。
    """
    if not isinstance(turn_id, int) or isinstance(turn_id, bool) or turn_id <= 0:
        logger.warning("extract 参数非法：turn_id=%r", turn_id)
        if raise_on_failure:
            raise ExtractError("extract invalid turn_id")
        return []
    if not turn_text.strip():
        return []
    cfg = get_settings()
    prompt = _build_prompt(turn_text)

    async with async_client_ctx(cfg, client, "deepseek", make_deepseek_client) as llm:
        for attempt in range(1, MAX_EXTRACT_ATTEMPTS + 1):
            try:
                response = await llm.chat.completions.create(
                    model=cfg.deepseek_aux_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=1024,
                    response_format={"type": "json_object"},
                    extra_body={"thinking": {"type": "disabled"}},
                )
            except Exception as exc:
                # 只记异常类型，不记 prompt / turn 原文（里面是用户对话）
                logger.warning("extract 调用失败：%s", type(exc).__name__)
                if raise_on_failure:
                    raise ExtractError("extract LLM call failed") from exc
                return []
            usage_meter.record_usage(
                "extract", cfg.deepseek_aux_model, getattr(response, "usage", None)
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
            logger.info(
                "extract attempt=%d finish_reason=%s reasoning_tokens=%s "
                "content_blank=%s",
                attempt,
                choice.finish_reason,
                reasoning_tokens,
                not content.strip(),
            )
            if reasoning_tokens not in (None, 0):
                logger.error("extract 漏关思考：reasoning_tokens=%s", reasoning_tokens)
            if choice.finish_reason != "stop":
                logger.warning(
                    "extract partial：finish_reason=%s，不使用", choice.finish_reason
                )
                if raise_on_failure:
                    raise ExtractError(f"extract partial: {choice.finish_reason}")
                return []
            if not content.strip():
                continue
            raw_candidates = _parse_extract_payload(content, turn_id)
            if raw_candidates is None:
                continue
            validated: list[FactCandidate] = []
            for raw in raw_candidates:
                candidate = validate_candidate(raw)
                if candidate is not None:
                    validated.append(candidate)
            return validated
    logger.warning("extract 失败：%d 次尝试均未得到合法 JSON", MAX_EXTRACT_ATTEMPTS)
    if raise_on_failure:
        raise ExtractError("extract LLM returned no valid facts JSON")
    return []


@dataclass(frozen=True)
class ResolvedAction:
    action: Action
    candidate: FactCandidate
    fact_id: int | None = None
    superseded_id: int | None = None
    source: Literal["rule", "llm"] = "rule"
    reason: str = ""
    retired_ids: tuple[int, ...] = ()


@dataclass
class ResolveResult:
    actions: list[ResolvedAction] = field(default_factory=list)

    @property
    def added_ids(self) -> list[int]:
        return [
            action.fact_id
            for action in self.actions
            if action.action == "ADD" and action.fact_id is not None
        ]

    @property
    def updated_ids(self) -> list[int]:
        return [
            action.fact_id
            for action in self.actions
            if action.action == "UPDATE" and action.fact_id is not None
        ]

    @property
    def deleted_ids(self) -> list[int]:
        return [
            action.fact_id
            for action in self.actions
            if action.action == "DELETE" and action.fact_id is not None
        ]

    @property
    def changed_fact_ids(self) -> list[int]:
        """所有新增/变更/删除及被 retire 的 fact id（去重，保持首次出现顺序）。"""
        ids: list[int] = []
        for action in self.actions:
            candidates = [
                action.fact_id,
                *action.retired_ids,
            ]
            for fact_id in candidates:
                if fact_id is not None and fact_id not in ids:
                    ids.append(fact_id)
        return ids


class ResolveError(RuntimeError):
    """复杂表达批量 LLM 裁决失败：不可静默跳过，交调用方回滚并重试 stage。"""


def action_counts(result: ResolveResult) -> dict[str, int]:
    """`memory_updated` 计数口径（§C V55）：新增 / 更新 / 撤回。"""
    added = 0
    updated = 0
    retracted = 0
    for action in result.actions:
        if action.action == "DELETE":
            retracted += 1
        elif action.action == "UPDATE":
            updated += 1
        elif action.action == "ADD":
            if action.reason == "confirm":
                updated += 1
            else:
                added += 1
    return {"added": added, "updated": updated, "retracted": retracted}


@dataclass(frozen=True)
class _LlmDecision:
    index: int
    action: Action
    target_id: int | None
    reason: str


@dataclass(frozen=True)
class PreparedResolve:
    items: tuple[tuple[FactCandidate, str], ...]
    complex_candidates: tuple[FactCandidate, ...]
    decisions: tuple[_LlmDecision, ...]


def classify_expression(quote: str | None) -> Literal["negation", "complex", "plain"]:
    """按证据原文分类：高精度否定 → `negation`；含模糊否定/转折线索 → `complex`。"""
    text = (quote or "").strip()
    if any(pattern.search(text) for pattern in _NEGATION_PATTERNS):
        return "negation"
    if _COMPLEX_CUE_RE.search(text):
        return "complex"
    return "plain"


def _parse_resolve_payload(content: str, count: int) -> list[_LlmDecision] | None:
    """解析批量裁决 JSON；非法/缺候选/重复 index 返回 `None` 交调用方重试。"""
    try:
        payload = json.loads(content)
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    raw = payload.get("decisions")
    if not isinstance(raw, list):
        return None
    decisions: dict[int, _LlmDecision] = {}
    for item in raw:
        if not isinstance(item, dict):
            return None
        index = item.get("index")
        action = item.get("action")
        target_id = item.get("target_id")
        reason = item.get("reason")
        if not isinstance(index, int) or isinstance(index, bool):
            return None
        if not 0 <= index < count or index in decisions:
            return None
        if action not in ACTIONS:
            return None
        if target_id is not None and (
            not isinstance(target_id, int)
            or isinstance(target_id, bool)
            or target_id <= 0
        ):
            return None
        if action in ("UPDATE", "DELETE") and target_id is None:
            return None
        if reason is not None and not isinstance(reason, str):
            return None
        decisions[index] = _LlmDecision(
            index=index,
            action=action,
            target_id=target_id,
            reason=(reason or "")[:200],
        )
    if len(decisions) != count:
        return None
    return [decisions[index] for index in range(count)]


def _build_resolve_prompt(
    candidates: Sequence[FactCandidate],
    active_rows: Sequence[tuple[int, str, str, str]],
) -> str:
    snapshot = (
        "\n".join(
            f"- id={row[0]} subject={row[1]} predicate={row[2]} object={row[3]}"
            for row in active_rows
        )
        or "（无）"
    )
    candidate_lines = "\n".join(
        f"[{index}] subject={candidate.subject} "
        f"predicate={candidate.predicate} object={candidate.object} "
        f"evidence_quote={json.dumps(candidate.evidence_quote, ensure_ascii=False)}"
        for index, candidate in enumerate(candidates)
    )
    return (
        "你在做长期记忆事实冲突裁决。只输出 json，不要解释。\n"
        '格式样例：{"decisions": [{"index": 0, "action": "NOOP", '
        '"target_id": null, "reason": "无需变更"}]}\n'
        "action 只能是 ADD / UPDATE / DELETE / NOOP：\n"
        "- ADD：新增候选事实（相同三元组已 active 时按重复确认处理）；\n"
        "- UPDATE：用候选事实替换 active 档案里 target_id 指向的那条"
        "（旧条 superseded，新条 supersedes_id 指向旧条）；\n"
        "- DELETE：把 target_id 指向的那条 active 事实置 retracted；\n"
        "- NOOP：不改变档案。\n"
        "UPDATE / DELETE 必须给出当前 active 快照里存在的 target_id；"
        "每个候选必须且只能给出一个决策。\n\n"
        f"<<<当前 active 档案快照>>>\n{snapshot}\n"
        f"<<<本轮候选事实>>>\n{candidate_lines}\n"
        "<<<结束>>>"
    )


async def _arbitrate_batch(
    candidates: Sequence[FactCandidate],
    active_rows: Sequence[tuple[int, str, str, str]],
    *,
    client: AsyncOpenAI | None = None,
) -> list[_LlmDecision]:
    """一次调用处理本轮全部复杂候选（§5.4 第 4 条：按轮批量，不一条一次）。"""
    cfg = get_settings()
    prompt = _build_resolve_prompt(candidates, active_rows)
    async with async_client_ctx(cfg, client, "deepseek", make_deepseek_client) as llm:
        for attempt in range(1, MAX_RESOLVE_ATTEMPTS + 1):
            try:
                response = await llm.chat.completions.create(
                    model=cfg.deepseek_aux_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=1024,
                    response_format={"type": "json_object"},
                    extra_body={"thinking": {"type": "disabled"}},
                )
            except Exception as exc:
                logger.warning("resolve 裁决调用失败：%s", type(exc).__name__)
                raise ResolveError("resolve LLM arbitration call failed") from exc
            usage_meter.record_usage(
                "resolve", cfg.deepseek_aux_model, getattr(response, "usage", None)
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
            logger.info(
                "resolve attempt=%d finish_reason=%s reasoning_tokens=%s "
                "content_blank=%s candidates=%d",
                attempt,
                choice.finish_reason,
                reasoning_tokens,
                not content.strip(),
                len(candidates),
            )
            if reasoning_tokens not in (None, 0):
                logger.error("resolve 漏关思考：reasoning_tokens=%s", reasoning_tokens)
            if choice.finish_reason != "stop":
                logger.warning(
                    "resolve partial：finish_reason=%s，不使用", choice.finish_reason
                )
                raise ResolveError(f"resolve partial: {choice.finish_reason}")
            if not content.strip():
                continue
            decisions = _parse_resolve_payload(content, len(candidates))
            if decisions is None:
                continue
            return decisions
    logger.warning("resolve 失败：%d 次尝试均未得到合法裁决 JSON", MAX_RESOLVE_ATTEMPTS)
    raise ResolveError("resolve LLM arbitration returned no valid decisions")


async def _confirm_active(conn: AsyncConnection, candidate: FactCandidate) -> int:
    """§5.2 重复确认 upsert：刷新 updated_at / last_confirmed_at 并 confirm_count += 1。"""
    async with conn.cursor() as cur:
        await cur.execute(
            "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
            "evidence_quote) VALUES (%s, %s, %s, 'active', %s, %s) "
            "ON CONFLICT (subject, predicate, object) WHERE status = 'active' "
            "DO UPDATE SET updated_at = now(), last_confirmed_at = now(), "
            "confirm_count = facts.confirm_count + 1 RETURNING id",
            (
                candidate.subject,
                candidate.predicate,
                candidate.object,
                candidate.evidence_turn_id,
                candidate.evidence_quote,
            ),
        )
        return int((await cur.fetchone())[0])


async def _insert_active(
    conn: AsyncConnection, candidate: FactCandidate, supersedes_id: int | None
) -> int:
    async with conn.cursor() as cur:
        await cur.execute(
            "INSERT INTO facts (subject, predicate, object, status, evidence_turn_id, "
            "evidence_quote, supersedes_id) VALUES (%s, %s, %s, 'active', %s, %s, %s) "
            "RETURNING id",
            (
                candidate.subject,
                candidate.predicate,
                candidate.object,
                candidate.evidence_turn_id,
                candidate.evidence_quote,
                supersedes_id,
            ),
        )
        return int((await cur.fetchone())[0])


async def _supersede(conn: AsyncConnection, fact_ids: Sequence[int]) -> None:
    async with conn.cursor() as cur:
        await cur.execute(
            "UPDATE facts SET status = 'superseded', updated_at = now() "
            "WHERE id = ANY(%s) AND status = 'active'",
            (list(fact_ids),),
        )


async def _retract(conn: AsyncConnection, fact_ids: Sequence[int]) -> None:
    async with conn.cursor() as cur:
        await cur.execute(
            "UPDATE facts SET status = 'retracted', retracted_at = now(), "
            "updated_at = now() WHERE id = ANY(%s) AND status = 'active'",
            (list(fact_ids),),
        )


async def _apply_plain_rule(
    conn: AsyncConnection,
    candidate: FactCandidate,
    result: ResolveResult,
    source: Literal["rule", "llm"] = "rule",
) -> None:
    """普通候选的确定性规则：重复确认 / single 版本链 / multi 追加。"""
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT id FROM facts WHERE subject = %s AND predicate = %s "
            "AND object = %s AND status = 'active'",
            (candidate.subject, candidate.predicate, candidate.object),
        )
        exact = await cur.fetchone()
    if exact is not None:
        fact_id = await _confirm_active(conn, candidate)
        result.actions.append(
            ResolvedAction(
                action="ADD",
                candidate=candidate,
                fact_id=fact_id,
                source=source,
                reason="confirm",
            )
        )
        return
    predicate = predicates.get_predicate(candidate.predicate)
    if predicate is None or predicate.cardinality == "multi":
        fact_id = await _insert_active(conn, candidate, None)
        result.actions.append(
            ResolvedAction(
                action="ADD", candidate=candidate, fact_id=fact_id, source=source
            )
        )
        return

    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT id FROM facts WHERE subject = %s AND predicate = %s "
            "AND status = 'active' ORDER BY last_confirmed_at DESC, id DESC",
            (candidate.subject, candidate.predicate),
        )
        active_ids = [int(row[0]) for row in await cur.fetchall()]
    if not active_ids:
        fact_id = await _insert_active(conn, candidate, None)
        result.actions.append(
            ResolvedAction(
                action="ADD", candidate=candidate, fact_id=fact_id, source=source
            )
        )
        return
    latest_id = active_ids[0]
    await _supersede(conn, active_ids)
    fact_id = await _insert_active(conn, candidate, latest_id)
    result.actions.append(
        ResolvedAction(
            action="UPDATE",
            candidate=candidate,
            fact_id=fact_id,
            superseded_id=latest_id,
            source=source,
            reason="single conflict",
            retired_ids=tuple(active_ids),
        )
    )


async def _apply_negation_delete(
    conn: AsyncConnection, candidate: FactCandidate, result: ResolveResult
) -> None:
    """高精度否定 → DELETE 软删除；偏好类谓词按 subject+object 跨 likes/dislikes 找目标。"""
    targets = (
        _PREFERENCE_PREDICATES
        if candidate.predicate in _PREFERENCE_PREDICATES
        else (candidate.predicate,)
    )
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT id FROM facts WHERE status = 'active' AND subject = %s "
            "AND object = %s AND predicate = ANY(%s) ORDER BY id",
            (candidate.subject, candidate.object, list(targets)),
        )
        fact_ids = [int(row[0]) for row in await cur.fetchall()]
    if not fact_ids:
        result.actions.append(
            ResolvedAction(
                action="NOOP",
                candidate=candidate,
                source="rule",
                reason="negation without active target",
            )
        )
        return
    await _retract(conn, fact_ids)
    for fact_id in fact_ids:
        result.actions.append(
            ResolvedAction(
                action="DELETE",
                candidate=candidate,
                fact_id=fact_id,
                source="rule",
                reason="negation",
            )
        )


async def _apply_llm_decisions(
    conn: AsyncConnection,
    candidates: Sequence[FactCandidate],
    decisions: Sequence[_LlmDecision],
    result: ResolveResult,
) -> None:
    for candidate, decision in zip(candidates, decisions, strict=True):
        if decision.action == "NOOP":
            result.actions.append(
                ResolvedAction(
                    action="NOOP",
                    candidate=candidate,
                    source="llm",
                    reason=decision.reason,
                )
            )
            continue
        if decision.action == "ADD":
            # 即便 LLM 判 ADD，也强制走 cardinality 规则，避免 single 出现两条 active
            await _apply_plain_rule(conn, candidate, result, source="llm")
            continue
        target_id = decision.target_id
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT id, subject, predicate, object FROM facts "
                "WHERE id = %s AND status = 'active'",
                (target_id,),
            )
            target = await cur.fetchone()
        if target is None:
            logger.warning(
                "resolve LLM %s target_id=%s 不存在或非 active，降级 NOOP",
                decision.action,
                target_id,
            )
            result.actions.append(
                ResolvedAction(
                    action="NOOP",
                    candidate=candidate,
                    source="llm",
                    reason=f"invalid target_id for {decision.action}",
                )
            )
            continue
        if decision.action == "DELETE":
            await _retract(conn, [int(target[0])])
            result.actions.append(
                ResolvedAction(
                    action="DELETE",
                    candidate=candidate,
                    fact_id=int(target[0]),
                    source="llm",
                    reason=decision.reason,
                )
            )
            continue

        # UPDATE：旧条 superseded，新条 supersedes_id 指向旧条
        retire_ids = [int(target[0])]
        predicate = predicates.get_predicate(candidate.predicate)
        if predicate is not None and predicate.cardinality == "single":
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT id FROM facts WHERE subject = %s AND predicate = %s "
                    "AND status = 'active' AND id <> %s",
                    (candidate.subject, candidate.predicate, target[0]),
                )
                retire_ids.extend(int(row[0]) for row in await cur.fetchall())
        await _supersede(conn, retire_ids)
        fact_id = await _insert_active(conn, candidate, int(target[0]))
        result.actions.append(
            ResolvedAction(
                action="UPDATE",
                candidate=candidate,
                fact_id=fact_id,
                superseded_id=int(target[0]),
                source="llm",
                reason=decision.reason,
                retired_ids=tuple(retire_ids),
            )
        )


async def prepare_resolve(
    candidates: list[FactCandidate],
    *,
    client: AsyncOpenAI | None = None,
) -> PreparedResolve:
    """事务外准备：校验分类 + 对复杂表达按轮批量调 LLM 裁决。

    LLM 调用与 active 快照读取都不持有写事务（风险 11）；随后由 `apply_resolve`
    在调用方事务内完成全部写入，使 facts 写入与 `stage=done` 可同事务提交。
    """
    items: list[tuple[FactCandidate, str]] = []
    complex_candidates: list[FactCandidate] = []
    for candidate in candidates:
        validated = validate_candidate(candidate)
        if validated is None:
            continue
        expression = classify_expression(validated.evidence_quote)
        items.append((validated, expression))
        if expression == "complex":
            complex_candidates.append(validated)
    decisions: tuple[_LlmDecision, ...] = ()
    if complex_candidates:
        async with connection() as read_conn, read_conn.cursor() as cur:
            await cur.execute(
                "SELECT id, subject, predicate, object FROM facts "
                "WHERE status = 'active' ORDER BY id"
            )
            active_rows = list(await cur.fetchall())
        decisions = tuple(
            await _arbitrate_batch(complex_candidates, active_rows, client=client)
        )
    return PreparedResolve(
        items=tuple(items),
        complex_candidates=tuple(complex_candidates),
        decisions=decisions,
    )


async def apply_resolve(
    conn: AsyncConnection, prepared: PreparedResolve
) -> ResolveResult:
    """在事务内应用已准备好的消解计划（规则/否定/LLM 决策全部写入）。"""
    result = ResolveResult()
    async with transaction(conn):
        for validated, expression in prepared.items:
            if expression == "complex":
                continue
            if expression == "negation":
                await _apply_negation_delete(conn, validated, result)
            else:
                await _apply_plain_rule(conn, validated, result)
        if prepared.complex_candidates:
            await _apply_llm_decisions(
                conn,
                list(prepared.complex_candidates),
                prepared.decisions,
                result,
            )
        # §5.8：retract / supersede 后在同一事务内传播失效并幂等入队重算
        for fact_id in result.changed_fact_ids:
            await jobs.propagate_stale_in_tx(conn, fact_id)
    for action in result.actions:
        logger.info(
            "resolve action=%s source=%s fact_id=%s superseded_id=%s reason=%s",
            action.action,
            action.source,
            action.fact_id,
            action.superseded_id,
            action.reason,
        )
    return result


async def resolve(
    candidates: list[FactCandidate], conn: AsyncConnection
) -> ResolveResult:
    """§5.4 冲突消解：规则优先，复杂表达按轮批量 LLM 裁决，软删除 + 版本链。

    `prepare_resolve` 在事务外完成 LLM 裁决；`apply_resolve` 在调用方事务内写入
    （外层已有事务时 savepoint），因此 T3.9 可把 facts 写入与 `stage=done` 放进
    同一个 PostgreSQL 事务（§5.6 第 1 条）。复杂裁决失败抛 `ResolveError`。
    """
    prepared = await prepare_resolve(candidates)
    return await apply_resolve(conn, prepared)


@dataclass(frozen=True)
class _FactIndexEntry:
    fact_id: int
    subject: str
    predicate: str
    object: str
    status: str
    evidence_turn_id: int
    session_id: int
    created_at: int


def _build_fact_milvus_row(
    entry: _FactIndexEntry, rendered: str, dense: list[float]
) -> dict[str, object]:
    """构造 fact-kind 写入行；`created_at` 取 turns.created_at 的 epoch 秒（§C V38）。"""
    return {
        "pk": entry.fact_id,
        "kind": "fact",
        "text": rendered,
        "text_raw": build_text_raw(rendered),
        "dense": dense,
        "session_id": entry.session_id,
        "turn_id": entry.evidence_turn_id,
        "created_at": entry.created_at,
    }


async def _load_fact_index_entries(
    fact_ids: list[int],
) -> list[_FactIndexEntry]:
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT f.id, f.subject, f.predicate, f.object, f.status, "
            "f.evidence_turn_id, t.session_id, "
            "FLOOR(EXTRACT(EPOCH FROM t.created_at))::BIGINT "
            "FROM facts f JOIN turns t ON t.id = f.evidence_turn_id "
            "WHERE f.id = ANY(%s) ORDER BY f.id",
            (fact_ids,),
        )
        rows = await cur.fetchall()
    return [
        _FactIndexEntry(
            fact_id=int(row[0]),
            subject=row[1],
            predicate=row[2],
            object=row[3],
            status=row[4],
            evidence_turn_id=int(row[5]),
            session_id=int(row[6]),
            created_at=int(row[7]),
        )
        for row in rows
    ]


async def index_facts(fact_ids: list[int], *, clients: AppClients | None = None) -> int:
    """§5.6 fact_index：本轮新增/变更 fact 写 Milvus，返回实际 upsert 的 active 条数。

    - active fact：`render_fact()` 渲染文本 → `embed_texts()`（内部按 10 行分片）→
      Milvus `upsert`，`kind='fact'`、`pk=facts.id`（§C V26）、`text_raw` 走
      `build_text_raw()`、`created_at` 取 `turns.created_at` floor 到秒（§C V38）。
    - superseded / retracted fact：`delete by pk`，重复删除幂等。
    - PG 中不存在的 id 一律忽略：pk 与 chunk 共享序列（§C V26），盲删可能误删 chunk。
    - 本函数只写 Milvus，不碰 `memory_jobs`；调用方必须先提交 PG 事务，待本函数成功
      后再开单独事务标 `stage=done`（§5.6 第 2 条，绝不允许先标 done 再写 Milvus）。
    - `clients` 可注入共享客户端（§C V41）。
    """
    ids = sorted(set(fact_ids))
    if not ids:
        return 0
    entries = await _load_fact_index_entries(ids)
    if len(entries) != len(ids):
        logger.warning("fact_index 忽略 %d 个不存在的 fact id", len(ids) - len(entries))
    if not entries:
        return 0

    active_entries = [entry for entry in entries if entry.status == "active"]
    stale_ids = [entry.fact_id for entry in entries if entry.status != "active"]

    rendered_texts: list[str] = [
        predicates.render_fact(entry.subject, entry.predicate, entry.object)
        for entry in active_entries
    ]
    cfg = get_settings()
    dashscope = clients.dashscope if clients is not None else None
    if dashscope is None:
        shared = get_shared_clients()
        dashscope = shared.dashscope if shared is not None else None
    if rendered_texts:
        if dashscope is not None:
            vectors = await embed_texts(rendered_texts, client=dashscope)
        else:
            vectors = await embed_texts(rendered_texts)
    else:
        vectors = []
    with milvus_client_ctx(cfg, clients, make_milvus_client) as client:
        if stale_ids:
            client.delete(cfg.milvus_collection, ids=stale_ids)
        rows = [
            _build_fact_milvus_row(entry, rendered, vector)
            for entry, rendered, vector in zip(
                active_entries, rendered_texts, vectors, strict=True
            )
        ]
        if rows:
            client.upsert(cfg.milvus_collection, rows)
    logger.info("fact_index upserted=%d deleted=%d", len(rows), len(stale_ids))
    return len(rows)
