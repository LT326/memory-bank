"""Prompt 组装（方案 §5.7 / §5.8 / §C V35、V58）。

- 顺序 1–6（人设 / pinned 档案 / 其余档案 / 反思画像 / 滚动摘要 / 召回片段）与冲突优先级
  合入 system 消息；顺序 7 为最近窗口历史原文；7.5 为本轮日期 `latest_reminder`（紧挨本轮
  user 消息之前）；8 为本轮 user 消息。
- `assemble_messages()` 是纯函数（CI 单测不碰 DB/Milvus）；`build_prompt()` 用短连接取数
  后调用它（LLM 调用期间不持事务，风险 11）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app import predicates
from app.config import Settings, get_settings
from app.db import connection, transaction
from app.memory import jobs, short_term
from app.memory.episodic import Recall
from app.memory.reflection import Reflection
from app.memory.short_term import Message, Summary

DEFAULT_PERSONA_TEXT = "你是长期陪伴用户的 AI 助手。"


@dataclass(frozen=True)
class Persona:
    name: str
    personality: str
    style: str
    relationship: str
    deep_thinking: bool


DEFAULT_PERSONA = Persona(
    name="小忆",
    personality="温和、耐心、记性好",
    style="口语化、简洁",
    relationship="长期陪伴的朋友",
    deep_thinking=True,
)
PERSONA_NAME_MAX = 100
PERSONA_FIELD_MAX = 2000

REMINDER_LOCATION = "武汉"
REMINDER_PLATFORM = "Web"
REMINDER_LANGUAGE = "中文"

WEEKDAYS_CN = (
    "星期一",
    "星期二",
    "星期三",
    "星期四",
    "星期五",
    "星期六",
    "星期日",
)

CONFLICT_PRIORITY_TEXT = (
    "发生冲突时，置信优先级：档案 > 检索原文 > 摘要；"
    "已被用户后续否认或更新的内容，以当前档案为准。"
)

SECTION_KEYS = (
    "persona",
    "pinned_profile",
    "profile",
    "reflection",
    "summary",
    "recalls",
    "conflict_priority",
)


@dataclass(frozen=True)
class FactRow:
    """注入排序用的 active fact 行（`build_prompt` 从 PG 读，或被单测直接构造）。"""

    id: int
    subject: str
    predicate: str
    object: str
    last_confirmed_at: datetime
    recall_count: int


@dataclass(frozen=True)
class PromptResult:
    """一次组装的产物：消息数组 + 分段正文（供调试快照）+ 日期行 + 被去重 pk。"""

    messages: list[dict[str, Any]]
    sections: dict[str, str]
    date_reminder: str
    dropped_recall_pks: list[int]


def build_date_reminder(now: datetime) -> str:
    """§5.7 `latest_reminder` 内容：`<date>,<weekday>,<location>,<platform>,<language>`。"""
    weekday = WEEKDAYS_CN[now.weekday()]
    return (
        f"{now:%Y-%m-%d},{weekday},"
        f"{REMINDER_LOCATION},{REMINDER_PLATFORM},{REMINDER_LANGUAGE}"
    )


def _fact_sort_key(
    entry: tuple[FactRow, Any, str],
) -> tuple[int, int, float, int, int]:
    fact, predicate, _ = entry
    return (
        -int(predicate.pinned),
        -int(predicate.priority),
        -fact.last_confirmed_at.timestamp(),
        -fact.recall_count,
        fact.id,
    )


def _format_recalls(
    recalls: Sequence[Recall],
    *,
    window_turn_ids: set[int],
    current_turn_id: int,
) -> tuple[str, list[int]]:
    """V35 组装层去重 + 标注拼接；返回（正文行列表文本，被丢 pk 列表）。"""
    injected_turns = set(window_turn_ids) | {current_turn_id}
    seen_texts: set[str] = set()
    lines: list[str] = []
    dropped: list[int] = []
    for recall in recalls:
        if recall.kind == "chunk" and recall.turn_id in injected_turns:
            dropped.append(recall.pk)
            continue
        if recall.text in seen_texts:
            dropped.append(recall.pk)
            continue
        seen_texts.add(recall.text)
        line = f"- {recall.text}"
        if recall.annotation:
            line = f"{line}\n  {recall.annotation}"
        lines.append(line)
    return "\n".join(lines), dropped


def assemble_messages(
    *,
    persona_text: str,
    facts: Sequence[FactRow],
    reflection: Reflection | None,
    summary: Summary | None,
    recalls: Sequence[Recall],
    window: Sequence[Message],
    current_turn_id: int,
    current_user_message: str,
    now: datetime,
    cfg: Settings | None = None,
) -> PromptResult:
    """纯组装：不发 DB/网络请求（CI 单测直接喂假数据）。"""
    cfg = cfg or get_settings()
    persona = persona_text or DEFAULT_PERSONA_TEXT

    entries: list[tuple[FactRow, Any, str]] = []
    for fact in facts:
        predicate = predicates.get_predicate(fact.predicate)
        if predicate is None:
            continue
        try:
            rendered = predicates.render_fact(fact.subject, fact.predicate, fact.object)
        except ValueError:
            continue
        entries.append((fact, predicate, rendered))
    entries.sort(key=_fact_sort_key)
    limited = entries[: cfg.profile_max_inject]
    pinned_rows = [rendered for _, pred, rendered in limited if pred.pinned]
    other_rows = [rendered for _, pred, rendered in limited if not pred.pinned]

    window_turn_ids = {message.turn_id for message in window}
    recall_body, dropped_pks = _format_recalls(
        recalls, window_turn_ids=window_turn_ids, current_turn_id=current_turn_id
    )

    sections: dict[str, str] = {
        "persona": persona,
        "pinned_profile": (
            "【常驻档案】\n" + "\n".join(f"- {row}" for row in pinned_rows)
            if pinned_rows
            else ""
        ),
        "profile": (
            "【其余档案】\n" + "\n".join(f"- {row}" for row in other_rows)
            if other_rows
            else ""
        ),
        "reflection": "",
        "summary": "",
        "recalls": f"【召回片段】\n{recall_body}" if recall_body else "",
        "conflict_priority": CONFLICT_PRIORITY_TEXT,
    }

    if reflection is not None:
        body = reflection.content
        if reflection.stale:
            body = f"{body}\n{jobs.STALE_ANNOTATION}"
        sections["reflection"] = f"【反思画像】\n{body}"
    if summary is not None:
        body = (
            f"话题：{summary.topic}\n"
            f"未决事项：{summary.open_items}\n"
            f"情绪基调：{summary.tone}"
        )
        if summary.stale:
            body = f"{body}\n{jobs.STALE_ANNOTATION}"
        sections["summary"] = f"【滚动摘要】\n{body}"

    system_content = "\n\n".join(sections[key] for key in SECTION_KEYS if sections[key])

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_content}]
    for message in window:
        if message.turn_id == current_turn_id:
            continue
        if message.role not in ("user", "assistant"):
            continue
        messages.append({"role": message.role, "content": message.content})

    date_reminder = build_date_reminder(now)
    # §5.7 7.5：非标准 role，必须紧挨本轮 user 消息之前；用普通 dict 避免 SDK 类型限制
    messages.append({"role": "latest_reminder", "content": date_reminder})
    messages.append({"role": "user", "content": current_user_message})

    return PromptResult(
        messages=messages,
        sections=sections,
        date_reminder=date_reminder,
        dropped_recall_pks=dropped_pks,
    )


async def build_prompt(
    session_id: int,
    current_turn_id: int,
    user_message: str,
    recalls: Sequence[Recall] = (),
    *,
    persona_text: str | None = None,
    now: datetime | None = None,
    cfg: Settings | None = None,
) -> PromptResult:
    """取数（active facts / 最新 summary & reflection / 最近窗口）后组装 Prompt。"""
    cfg = cfg or get_settings()
    now = now or datetime.now().astimezone()
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT id, subject, predicate, object, last_confirmed_at, recall_count "
            "FROM facts WHERE status = 'active' ORDER BY id"
        )
        facts = [
            FactRow(
                id=int(row[0]),
                subject=row[1],
                predicate=row[2],
                object=row[3],
                last_confirmed_at=row[4],
                recall_count=int(row[5]),
            )
            for row in await cur.fetchall()
        ]
        await cur.execute(
            "SELECT id, session_id, version, range_start, range_end, topic, "
            "open_items, tone, stale, stale_reason FROM summaries "
            "WHERE session_id = %s ORDER BY version DESC LIMIT 1",
            (session_id,),
        )
        summary_row = await cur.fetchone()
        summary = (
            Summary(
                id=int(summary_row[0]),
                session_id=int(summary_row[1]),
                version=int(summary_row[2]),
                range_start=int(summary_row[3]),
                range_end=int(summary_row[4]),
                topic=summary_row[5],
                open_items=summary_row[6],
                tone=summary_row[7],
                stale=bool(summary_row[8]),
                stale_reason=summary_row[9],
            )
            if summary_row is not None
            else None
        )
        await cur.execute(
            "SELECT id, session_id, version, range_start, range_end, content, "
            "stale, stale_reason FROM reflections "
            "WHERE session_id = %s ORDER BY version DESC LIMIT 1",
            (session_id,),
        )
        reflection_row = await cur.fetchone()
        reflection = (
            Reflection(
                id=int(reflection_row[0]),
                session_id=int(reflection_row[1]),
                version=int(reflection_row[2]),
                range_start=int(reflection_row[3]),
                range_end=int(reflection_row[4]),
                content=reflection_row[5],
                stale=bool(reflection_row[6]),
                stale_reason=reflection_row[7],
            )
            if reflection_row is not None
            else None
        )
    window = await short_term.build_window(session_id)
    return assemble_messages(
        persona_text=persona_text or DEFAULT_PERSONA_TEXT,
        facts=facts,
        reflection=reflection,
        summary=summary,
        recalls=recalls,
        window=window,
        current_turn_id=current_turn_id,
        current_user_message=user_message,
        now=now,
        cfg=cfg,
    )


_last_prompt: dict[str, Any] | None = None


def remember_last_prompt(snapshot: dict[str, Any]) -> None:
    """保存上一轮完整 Prompt 快照（进程内单槽，每轮覆盖；§C V59）。"""
    global _last_prompt
    _last_prompt = snapshot


def get_last_prompt() -> dict[str, Any] | None:
    """返回上一轮 Prompt 快照；重启或尚未聊天时为 None。"""
    return _last_prompt


def clear_last_prompt() -> None:
    """清空快照（测试/诊断用）。"""
    global _last_prompt
    _last_prompt = None


def validate_persona(persona: Persona) -> Persona:
    """校验并 trim 人设字段：name ≤100 非空，其余 ≤2000 非空，deep_thinking 必须 bool。"""
    cleaned: dict[str, Any] = {}
    for field_name in ("name", "personality", "style", "relationship"):
        raw = getattr(persona, field_name)
        if not isinstance(raw, str):
            raise TypeError(f"{field_name} 必须为字符串")
        trimmed = raw.strip()
        limit = PERSONA_NAME_MAX if field_name == "name" else PERSONA_FIELD_MAX
        if not trimmed:
            raise ValueError(f"{field_name} 不能为空")
        if len(trimmed) > limit:
            raise ValueError(f"{field_name} 不能超过 {limit} 字")
        cleaned[field_name] = trimmed
    if not isinstance(persona.deep_thinking, bool):
        raise TypeError("deep_thinking 必须为 bool")
    return Persona(**cleaned, deep_thinking=persona.deep_thinking)


def render_persona(persona: Persona) -> str:
    """把人设渲染成 Prompt 第 1 段文本（中文标签）。"""
    return (
        "你的人设：\n"
        f"姓名：{persona.name}\n"
        f"性格：{persona.personality}\n"
        f"风格：{persona.style}\n"
        f"关系：{persona.relationship}"
    )


async def load_persona() -> Persona:
    """读取 `persona` 单行（id=1）；行缺失时回退默认人设与配置的思考默认值。"""
    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT name, personality, style, relationship, deep_thinking "
            "FROM persona WHERE id = 1"
        )
        row = await cur.fetchone()
    if row is None:
        cfg = get_settings()
        return Persona(
            name=DEFAULT_PERSONA.name,
            personality=DEFAULT_PERSONA.personality,
            style=DEFAULT_PERSONA.style,
            relationship=DEFAULT_PERSONA.relationship,
            deep_thinking=bool(cfg.thinking_chat_default),
        )
    return Persona(
        name=row[0],
        personality=row[1],
        style=row[2],
        relationship=row[3],
        deep_thinking=bool(row[4]),
    )


async def save_persona(persona: Persona) -> Persona:
    """校验后 UPSERT `persona` id=1 并刷新 `updated_at`。"""
    cleaned = validate_persona(persona)
    async with connection() as conn, transaction(conn), conn.cursor() as cur:
        await cur.execute(
            "INSERT INTO persona (id, name, personality, style, relationship, "
            "deep_thinking) VALUES (1, %s, %s, %s, %s, %s) "
            "ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, "
            "personality = EXCLUDED.personality, style = EXCLUDED.style, "
            "relationship = EXCLUDED.relationship, "
            "deep_thinking = EXCLUDED.deep_thinking, updated_at = now() "
            "RETURNING name, personality, style, relationship, deep_thinking",
            (
                cleaned.name,
                cleaned.personality,
                cleaned.style,
                cleaned.relationship,
                cleaned.deep_thinking,
            ),
        )
        row = await cur.fetchone()
    assert row is not None
    return Persona(
        name=row[0],
        personality=row[1],
        style=row[2],
        relationship=row[3],
        deep_thinking=bool(row[4]),
    )
