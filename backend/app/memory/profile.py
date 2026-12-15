"""长期记忆档案：事实抽取（方案 §5.2 / §5.4 第 5 条 / 风险 14 / §C V27）。

非思考 JSON 抽取本轮候选事实：predicate 必须命中受控词表、subject 经注册表归一、
object 走确定性归一化、每条必须带证据字段。表外一律丢弃并记日志（只落 episodic
不落 facts）。本模块只产出候选集交 T3.5 裁决，**不写库**。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from app import predicates
from app.clients import make_deepseek_client
from app.config import get_settings

logger = logging.getLogger(__name__)

MAX_EXTRACT_ATTEMPTS = 3
# 单条输入上限：超长粘贴会把 prompt 撑大（重试 3 次）
MAX_EXTRACT_INPUT_CHARS = 4000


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
        "evidence_quote 必须是本轮原文中的连续片段，逐字摘录；\n"
        '没有可抽取的事实时输出 {"facts": []}。\n\n'
        "<<<本轮用户消息>>>\n"
        f"{_clip(turn_text, MAX_EXTRACT_INPUT_CHARS)}\n"
        "<<<结束>>>"
    )


async def extract_facts(turn_text: str, turn_id: int) -> list[FactCandidate]:
    """§5.4 第 5 条：本轮原文 → 候选事实（非思考 JSON，不写库）。

    强制关思考、`temperature=0`、`max_tokens` 显式设、prompt 含 json 字样与格式样例；
    content 空白或 schema 不符重试；`finish_reason != stop` 判 partial 不使用；
    任何调用失败返回空列表（辅助失败不能打断主聊天链路）。输出逐条过
    `validate_candidate()`，表外 predicate / subject 与缺证据字段的候选在此丢弃。
    """
    if not isinstance(turn_id, int) or isinstance(turn_id, bool) or turn_id <= 0:
        logger.warning("extract 参数非法：turn_id=%r", turn_id)
        return []
    if not turn_text.strip():
        return []
    cfg = get_settings()
    client = make_deepseek_client(cfg)
    prompt = _build_prompt(turn_text)

    for attempt in range(1, MAX_EXTRACT_ATTEMPTS + 1):
        try:
            response = await client.chat.completions.create(
                model=cfg.deepseek_aux_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=1024,
                response_format={"type": "json_object"},
                extra_body={"thinking": {"type": "disabled"}},
            )
        except Exception as exc:  # noqa: BLE001 - 辅助调用失败不能打断主聊天链路
            # 只记异常类型，不记 prompt / turn 原文（里面是用户对话）
            logger.warning("extract 调用失败：%s", type(exc).__name__)
            return []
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
            "extract attempt=%d finish_reason=%s reasoning_tokens=%s content_blank=%s",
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
    return []
