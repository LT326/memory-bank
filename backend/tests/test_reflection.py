"""reflection 纯函数/响应解析单测（全 mock，不打网络，CI 可跑）。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.memory import reflection


def _reflection(
    version: int = 1,
    range_start: int = 1,
    range_end: int = 10,
    content: str = "旧画像内容",
    stale: bool = False,
) -> reflection.Reflection:
    return reflection.Reflection(
        id=version,
        session_id=1,
        version=version,
        range_start=range_start,
        range_end=range_end,
        content=content,
        stale=stale,
    )


def test_plan_reflection_triggers_every_ten_turns():
    assert (
        reflection._plan_reflection(
            None,
            first_turn=1,
            max_turn_index=9,
            every_turns=10,
            refresh_every=5,
        )
        is None
    )
    plan = reflection._plan_reflection(
        None,
        first_turn=1,
        max_turn_index=10,
        every_turns=10,
        refresh_every=5,
    )
    assert plan == reflection._ReflectionPlan(
        version=1, range_start=1, range_end=10, full_recompute=False, raw_start=1
    )
    # 迟到执行仍补第 10 轮边界，不包含未满 10 轮的尾巴
    late_first = reflection._plan_reflection(
        None,
        first_turn=1,
        max_turn_index=15,
        every_turns=10,
        refresh_every=5,
    )
    assert late_first == reflection._ReflectionPlan(
        version=1, range_start=1, range_end=10, full_recompute=False, raw_start=1
    )
    assert (
        reflection._plan_reflection(
            _reflection(),
            first_turn=1,
            max_turn_index=10,
            every_turns=10,
            refresh_every=5,
        )
        is None
    )
    assert (
        reflection._plan_reflection(
            _reflection(),
            first_turn=1,
            max_turn_index=19,
            every_turns=10,
            refresh_every=5,
        )
        is None
    )


def test_plan_reflection_late_catchup_has_no_raw_gap():
    latest = _reflection()
    # 第 20 轮延迟到第 21 轮才执行：仍补 1-20，原文从 11 无缝接上
    late = reflection._plan_reflection(
        latest,
        first_turn=1,
        max_turn_index=21,
        every_turns=10,
        refresh_every=5,
    )
    assert late == reflection._ReflectionPlan(
        version=2, range_start=1, range_end=20, full_recompute=False, raw_start=11
    )
    # 拖到第 30 轮且跳过多个边界：直接原文全量，不留下 11~20 缺口
    skipped = reflection._plan_reflection(
        latest,
        first_turn=1,
        max_turn_index=30,
        every_turns=10,
        refresh_every=5,
    )
    assert skipped == reflection._ReflectionPlan(
        version=2, range_start=1, range_end=30, full_recompute=True, raw_start=1
    )


def test_plan_reflection_incremental_and_full_every_fifth():
    latest = _reflection()
    v2 = reflection._plan_reflection(
        latest,
        first_turn=1,
        max_turn_index=20,
        every_turns=10,
        refresh_every=5,
    )
    assert v2 == reflection._ReflectionPlan(
        version=2, range_start=1, range_end=20, full_recompute=False, raw_start=11
    )

    v5 = reflection._plan_reflection(
        _reflection(version=4, range_end=40),
        first_turn=1,
        max_turn_index=50,
        every_turns=10,
        refresh_every=5,
    )
    assert v5 == reflection._ReflectionPlan(
        version=5, range_start=1, range_end=50, full_recompute=True, raw_start=1
    )


def test_plan_reflection_stale_latest_forces_full_recompute():
    stale = _reflection(version=2, range_end=20, stale=True)
    plan = reflection._plan_reflection(
        stale,
        first_turn=1,
        max_turn_index=30,
        every_turns=10,
        refresh_every=5,
    )
    assert plan == reflection._ReflectionPlan(
        version=3, range_start=1, range_end=30, full_recompute=True, raw_start=1
    )
    # stale 重算不一定等下一个 10 倍数边界：同轮数也能重算同区间
    same_boundary = reflection._plan_reflection(
        stale,
        first_turn=1,
        max_turn_index=20,
        every_turns=10,
        refresh_every=5,
    )
    assert same_boundary == reflection._ReflectionPlan(
        version=3, range_start=1, range_end=20, full_recompute=True, raw_start=1
    )
    forced = reflection._plan_reflection(
        _reflection(version=2, range_end=20),
        first_turn=1,
        max_turn_index=25,
        every_turns=10,
        refresh_every=5,
        force=True,
        target_end=20,
    )
    assert forced == reflection._ReflectionPlan(
        version=3, range_start=1, range_end=20, full_recompute=True, raw_start=1
    )
    # 重算 target 小于最新版 range_end 时不得缩窄覆盖区间
    clamped = reflection._plan_reflection(
        _reflection(version=1, range_end=30, stale=True),
        first_turn=1,
        max_turn_index=40,
        every_turns=10,
        refresh_every=5,
        force=True,
        target_end=10,
    )
    assert clamped == reflection._ReflectionPlan(
        version=2, range_start=1, range_end=30, full_recompute=True, raw_start=1
    )


def test_parse_reflection_payload_valid_and_invalid():
    assert (
        reflection._parse_reflection_payload('{"content": " 画像正文 "}') == "画像正文"
    )
    for content in (
        "not json",
        "[]",
        '{"other": "x"}',
        '{"content": "   "}',
        '{"content": 1}',
    ):
        assert reflection._parse_reflection_payload(content) is None, content


def test_build_reflection_prompt_incremental_contains_previous_facts_and_rules():
    prompt = reflection._build_reflection_prompt(
        raw_turns="[第11轮]\nuser: 最近原文",
        active_facts=["用户 喜欢 香蕉"],
        previous=_reflection(),
        full_recompute=False,
        recent_turns=10,
    )
    assert '"content"' in prompt and "json" in prompt
    assert "旧画像内容" in prompt
    assert "用户 喜欢 香蕉" in prompt
    assert "最近原文" in prompt
    assert "禁止重述档案 facts" in prompt
    assert "retracted" in prompt and "superseded" in prompt


def test_build_reflection_prompt_full_recompute_drops_previous():
    prompt = reflection._build_reflection_prompt(
        raw_turns="[第1轮]\nuser: 最早原文",
        active_facts=[],
        previous=_reflection(),
        full_recompute=True,
        recent_turns=50,
    )
    assert "全量重算" in prompt
    assert "最早原文" in prompt
    assert "旧画像内容" not in prompt
    assert "（无）" in prompt


def test_build_reflection_prompt_first_version_wording():
    prompt = reflection._build_reflection_prompt(
        raw_turns="[第1轮]\nuser: 首版原文",
        active_facts=["用户 喜欢 香蕉"],
        previous=None,
        full_recompute=False,
        recent_turns=10,
    )
    assert "首次反思画像" in prompt
    assert "上一版反思画像" not in prompt
    assert "首版原文" in prompt


def test_format_turns_and_active_facts():
    rows = [(1, "user", "u1"), (1, "assistant", "a1"), (2, "user", "u2")]
    assert reflection._format_turns(rows) == (
        "[第1轮]\nuser: u1\nassistant: a1\n[第2轮]\nuser: u2"
    )
    assert reflection._format_turns([]) == "（无）"
    assert reflection._format_active_facts([]) == "（无）"
    assert reflection._format_active_facts(["a", "b"]) == "- a\n- b"


class _FakeCompletions:
    def __init__(self, responses: list) -> None:
        self.responses = list(responses)
        self.calls = 0
        self.kwargs: list[dict] = []

    async def create(self, **kwargs):
        self.kwargs.append(kwargs)
        index = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        item = self.responses[index]
        if isinstance(item, Exception):
            raise item
        return item


class _FakeClient:
    def __init__(self, responses: list) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


def _response(
    content: str,
    *,
    finish_reason: str = "stop",
    completion_tokens: int | None = 80,
):
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    usage = SimpleNamespace(
        completion_tokens_details=None, completion_tokens=completion_tokens
    )
    return SimpleNamespace(choices=[choice], usage=usage)


def _patch_llm(monkeypatch: pytest.MonkeyPatch, responses: list) -> _FakeClient:
    client = _FakeClient(responses)
    monkeypatch.setattr(reflection, "make_deepseek_client", lambda cfg: client)
    monkeypatch.setattr(
        reflection,
        "get_settings",
        lambda: SimpleNamespace(deepseek_aux_model="deepseek-aux"),
    )
    return client


def test_generate_reflection_retries_blank_then_succeeds(monkeypatch):
    client = _patch_llm(
        monkeypatch,
        [
            _response("   "),
            _response('{"content": "画像正文"}'),
        ],
    )
    result = asyncio.run(
        reflection._generate_reflection(
            "prompt json",
            version=1,
            range_start=1,
            range_end=10,
            full_recompute=False,
        )
    )
    assert result == "画像正文"
    assert client.chat.completions.calls == 2
    kwargs = client.chat.completions.kwargs[0]
    assert kwargs["temperature"] == 0
    assert kwargs["max_tokens"] == reflection.REFLECTION_MAX_TOKENS
    assert kwargs["response_format"] == {"type": "json_object"}
    assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}


def test_generate_reflection_partial_and_api_exception_fail_fast(monkeypatch):
    client = _patch_llm(
        monkeypatch,
        [_response('{"content": "x"}', finish_reason="length")],
    )
    with pytest.raises(reflection.ReflectError):
        asyncio.run(
            reflection._generate_reflection(
                "prompt",
                version=1,
                range_start=1,
                range_end=10,
                full_recompute=False,
            )
        )
    assert client.chat.completions.calls == 1

    client = _patch_llm(
        monkeypatch,
        [
            RuntimeError("boom"),
            _response('{"content": "x"}'),
        ],
    )
    with pytest.raises(reflection.ReflectError):
        asyncio.run(
            reflection._generate_reflection(
                "prompt",
                version=1,
                range_start=1,
                range_end=10,
                full_recompute=False,
            )
        )
    assert client.chat.completions.calls == 1

    client = _patch_llm(
        monkeypatch,
        [
            _response(
                '{"content": "x"}',
                completion_tokens=reflection.REFLECTION_MAX_TOKENS + 1,
            )
            for _ in range(3)
        ],
    )
    with pytest.raises(reflection.ReflectError):
        asyncio.run(
            reflection._generate_reflection(
                "prompt",
                version=1,
                range_start=1,
                range_end=10,
                full_recompute=False,
            )
        )
    assert client.chat.completions.calls == 3


def test_generate_reflection_empty_choices_and_bad_json_retry(monkeypatch):
    empty = SimpleNamespace(
        choices=[],
        usage=SimpleNamespace(completion_tokens_details=None, completion_tokens=0),
    )
    client = _patch_llm(
        monkeypatch,
        [empty, _response('{"content": "ok"}')],
    )
    result = asyncio.run(
        reflection._generate_reflection(
            "prompt",
            version=1,
            range_start=1,
            range_end=10,
            full_recompute=False,
        )
    )
    assert result == "ok"
    assert client.chat.completions.calls == 2

    bad = _patch_llm(
        monkeypatch,
        [_response('{"content": ""}') for _ in range(3)],
    )
    with pytest.raises(reflection.ReflectError):
        asyncio.run(
            reflection._generate_reflection(
                "prompt",
                version=1,
                range_start=1,
                range_end=10,
                full_recompute=False,
            )
        )
    assert bad.chat.completions.calls == 3
