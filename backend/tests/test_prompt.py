"""prompt 组装纯函数单测（不读 .env、不连 DB，CI 可跑）。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace

from app import prompt
from app.memory import jobs
from app.memory.episodic import CHUNK_ANNOTATION, Recall
from app.memory.reflection import Reflection
from app.memory.short_term import Message, Summary

CFG = SimpleNamespace(profile_max_inject=80)
TZ8 = timezone(timedelta(hours=8))


def _fact(
    fact_id: int,
    *,
    subject: str = "user",
    predicate: str = "likes",
    obj: str | None = None,
    confirmed: datetime | None = None,
    recall_count: int = 0,
) -> prompt.FactRow:
    return prompt.FactRow(
        id=fact_id,
        subject=subject,
        predicate=predicate,
        object=obj or f"东西{fact_id}",
        last_confirmed_at=confirmed
        or datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=fact_id),
        recall_count=recall_count,
    )


def _message(turn_id: int, role: str, content: str) -> Message:
    return Message(
        id=turn_id * 10 + (0 if role == "user" else 1),
        turn_id=turn_id,
        turn_index=turn_id,
        role=role,
        content=content,
    )


def _recall(
    pk: int,
    *,
    kind: str = "chunk",
    turn_id: int = 1,
    text: str | None = None,
    annotation: str | None = None,
) -> Recall:
    return Recall(
        pk=pk,
        kind=kind,
        text=text or f"片段{pk}",
        session_id=1,
        turn_id=turn_id,
        created_at=0,
        annotation=annotation,
    )


def _summary(stale: bool = False) -> Summary:
    return Summary(
        id=1,
        session_id=1,
        version=1,
        range_start=1,
        range_end=5,
        topic="电影",
        open_items="周末安排",
        tone="轻松",
        stale=stale,
    )


def _reflection(stale: bool = False) -> Reflection:
    return Reflection(
        id=1,
        session_id=1,
        version=1,
        range_start=1,
        range_end=10,
        content="用户比较内向，喜欢猫。",
        stale=stale,
    )


def _assemble(**overrides):
    kwargs = {
        "persona_text": "你叫小忆。",
        "facts": [],
        "reflection": None,
        "summary": None,
        "recalls": [],
        "window": [],
        "current_turn_id": 1,
        "current_user_message": "你好",
        "now": datetime(2026, 12, 9, 10, 0, tzinfo=TZ8),
        "cfg": CFG,
    }
    kwargs.update(overrides)
    return prompt.assemble_messages(**kwargs)


def test_sections_order_and_conflict_priority():
    facts = [
        _fact(1, predicate="name", obj="小明"),
        _fact(2, predicate="likes", obj="香蕉"),
    ]
    result = _assemble(
        facts=facts,
        reflection=_reflection(),
        summary=_summary(),
        recalls=[_recall(10, turn_id=99, text="旧片段")],
    )
    system = result.messages[0]["content"]
    assert system.startswith("你叫小忆。")
    positions = [
        system.index("【常驻档案】"),
        system.index("【其余档案】"),
        system.index("【反思画像】"),
        system.index("【滚动摘要】"),
        system.index("【召回片段】"),
        system.index(prompt.CONFLICT_PRIORITY_TEXT),
    ]
    assert positions == sorted(positions)
    assert "档案 > 检索原文 > 摘要" in system


def test_pinned_before_other_and_cap_80():
    facts = [
        _fact(1, predicate="name", obj="小明"),
        _fact(2, predicate="allergy", obj="猫毛"),
        _fact(3, predicate="occupation", obj="工程师"),
        _fact(4, predicate="city", obj="武汉"),
        _fact(5, predicate="likes", obj="香蕉", recall_count=1),
        _fact(6, predicate="likes", obj="橘子", recall_count=9),
    ]
    for index in range(7, 86):
        facts.append(_fact(index, obj=f"爱好{index}"))
    result = _assemble(facts=facts)
    pinned = result.sections["pinned_profile"]
    profile = result.sections["profile"]
    assert "用户 姓名 小明" in pinned
    assert "用户 过敏 猫毛" in pinned
    assert "用户 姓名 小明" not in profile
    profile_lines = [line for line in profile.splitlines() if line.startswith("- ")]
    pinned_lines = [line for line in pinned.splitlines() if line.startswith("- ")]
    assert len(profile_lines) + len(pinned_lines) == 80
    assert len(pinned_lines) == 2
    assert "爱好10" in profile
    system_lines = set(result.messages[0]["content"].splitlines())
    assert "- 用户 喜欢 爱好7" not in system_lines  # 低优先级尾部被截断
    # priority 3 在 priority 2 前；同档 last_confirmed_at 新在前，recall_count 做 tie-break
    assert profile.index("工程师") < profile.index("爱好10")
    assert profile.index("爱好85") < profile.index("爱好10")
    same_time = [
        _fact(20, obj="甲", recall_count=1, confirmed=datetime(2026, 2, 1, tzinfo=TZ8)),
        _fact(21, obj="乙", recall_count=9, confirmed=datetime(2026, 2, 1, tzinfo=TZ8)),
    ]
    tie = _assemble(facts=same_time)
    assert tie.sections["profile"].index("乙") < tie.sections["profile"].index("甲")


def test_unknown_predicate_skipped():
    result = _assemble(facts=[_fact(1, predicate="bogus", obj="x")])
    assert "bogus" not in result.messages[0]["content"]
    assert result.sections["pinned_profile"] == ""
    assert result.sections["profile"] == ""


def test_stale_annotation_on_summary_and_reflection():
    stale = _assemble(reflection=_reflection(True), summary=_summary(True))
    system = stale.messages[0]["content"]
    assert system.count(jobs.STALE_ANNOTATION) == 2
    fresh = _assemble(reflection=_reflection(False), summary=_summary(False))
    assert jobs.STALE_ANNOTATION not in fresh.messages[0]["content"]


def test_v35_dedupe_window_and_duplicate_text():
    window = [
        _message(1, "user", "第一轮"),
        _message(2, "user", "第二轮"),
        _message(2, "assistant", "回复二"),
    ]
    recalls = [
        _recall(101, turn_id=2, text="窗口内片段"),
        _recall(
            102,
            turn_id=99,
            text="旧轮片段",
            annotation=CHUNK_ANNOTATION,
        ),
        _recall(103, turn_id=98, text="旧轮片段"),
        _recall(104, kind="fact", turn_id=97, text="用户 喜欢 香蕉"),
    ]
    result = _assemble(recalls=recalls, window=window, current_turn_id=3)
    assert result.dropped_recall_pks == [101, 103]
    recalls_section = result.sections["recalls"]
    assert "窗口内片段" not in recalls_section
    assert "旧轮片段" in recalls_section and CHUNK_ANNOTATION in recalls_section
    assert "用户 喜欢 香蕉" in recalls_section
    assert recalls_section.count("旧轮片段") == 1


def test_history_reminder_and_current_message_order():
    window = [
        _message(1, "user", "你好"),
        _message(1, "assistant", "你好呀"),
        _message(2, "user", "当前这轮"),
    ]
    result = _assemble(
        window=window,
        current_turn_id=2,
        current_user_message="当前这轮",
    )
    roles = [message["role"] for message in result.messages]
    assert roles == ["system", "user", "assistant", "latest_reminder", "user"]
    reminder = result.messages[-2]
    assert reminder == {
        "role": "latest_reminder",
        "content": "2026-12-09,星期三,武汉,Web,中文",
    }
    assert result.date_reminder == reminder["content"]
    assert result.messages[-1] == {"role": "user", "content": "当前这轮"}
    assert sum(1 for role in roles if role == "latest_reminder") == 1
    assert result.messages[2]["content"] == "你好呀"


def test_empty_sections_omitted_and_default_persona():
    result = _assemble(persona_text="")
    system = result.messages[0]["content"]
    assert system.startswith(prompt.DEFAULT_PERSONA_TEXT)
    for header in (
        "【常驻档案】",
        "【其余档案】",
        "【反思画像】",
        "【滚动摘要】",
        "【召回片段】",
    ):
        assert header not in system
    assert prompt.CONFLICT_PRIORITY_TEXT in system
