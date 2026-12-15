"""short_term 纯函数/响应解析单测（全 mock，不打网络，CI 可跑）。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.memory import short_term


def _summary(
    version: int = 1,
    range_start: int = 1,
    range_end: int = 4,
    topic: str = "旧话题",
    open_items: str = "旧未决",
    tone: str = "旧情绪",
    stale: bool = False,
) -> short_term.Summary:
    return short_term.Summary(
        id=version,
        session_id=1,
        version=version,
        range_start=range_start,
        range_end=range_end,
        topic=topic,
        open_items=open_items,
        tone=tone,
        stale=stale,
    )


def test_plan_summary_requires_full_batch():
    assert (
        short_term._plan_summary(
            None,
            first_overflow=1,
            overflow_end=3,
            new_turn_count=3,
            batch_turns=4,
            refresh_every=5,
        )
        is None
    )
    plan = short_term._plan_summary(
        None,
        first_overflow=1,
        overflow_end=4,
        new_turn_count=4,
        batch_turns=4,
        refresh_every=5,
    )
    assert plan == short_term._SummaryPlan(
        version=1, range_start=1, range_end=4, full_refresh=False, raw_start=1
    )


def test_plan_summary_incremental_and_full_refresh_every_fifth():
    latest = _summary()
    assert (
        short_term._plan_summary(
            latest,
            first_overflow=1,
            overflow_end=7,
            new_turn_count=3,
            batch_turns=4,
            refresh_every=5,
        )
        is None
    )
    incremental = short_term._plan_summary(
        latest,
        first_overflow=1,
        overflow_end=8,
        new_turn_count=4,
        batch_turns=4,
        refresh_every=5,
    )
    assert incremental == short_term._SummaryPlan(
        version=2, range_start=1, range_end=8, full_refresh=False, raw_start=5
    )

    latest_v4 = _summary(version=4, range_end=16)
    full = short_term._plan_summary(
        latest_v4,
        first_overflow=1,
        overflow_end=20,
        new_turn_count=4,
        batch_turns=4,
        refresh_every=5,
    )
    assert full == short_term._SummaryPlan(
        version=5, range_start=1, range_end=20, full_refresh=True, raw_start=1
    )


def test_plan_summary_stale_latest_forces_full_refresh():
    stale_latest = _summary(version=2, range_end=8, stale=True)
    plan = short_term._plan_summary(
        stale_latest,
        first_overflow=1,
        overflow_end=12,
        new_turn_count=4,
        batch_turns=4,
        refresh_every=5,
    )
    assert plan == short_term._SummaryPlan(
        version=3, range_start=1, range_end=12, full_refresh=True, raw_start=1
    )
    # stale 但没有新溢出批次时，也能按原 range 强制重摘（T3.10 重算入口）
    same_range = short_term._plan_summary(
        _summary(version=2, range_end=20, stale=True),
        first_overflow=1,
        overflow_end=20,
        new_turn_count=0,
        batch_turns=4,
        refresh_every=5,
        max_turn_index=20,
    )
    assert same_range == short_term._SummaryPlan(
        version=3, range_start=1, range_end=20, full_refresh=True, raw_start=1
    )
    forced = short_term._plan_summary(
        _summary(version=2, range_end=8),
        first_overflow=1,
        overflow_end=8,
        new_turn_count=0,
        batch_turns=4,
        refresh_every=5,
        force=True,
        target_end=8,
        max_turn_index=25,
    )
    assert forced == short_term._SummaryPlan(
        version=3, range_start=1, range_end=8, full_refresh=True, raw_start=1
    )
    # 重算 target 小于最新版 range_end 时不得缩窄覆盖区间
    clamped = short_term._plan_summary(
        _summary(version=2, range_end=8, stale=True),
        first_overflow=1,
        overflow_end=8,
        new_turn_count=0,
        batch_turns=4,
        refresh_every=5,
        force=True,
        target_end=4,
        max_turn_index=16,
    )
    assert clamped == short_term._SummaryPlan(
        version=3, range_start=1, range_end=8, full_refresh=True, raw_start=1
    )


def test_parse_summary_payload_valid_and_invalid():
    assert short_term._parse_summary_payload(
        '{"topic": " 话题 ", "open_items": "无", "tone": "平静"}'
    ) == ("话题", "无", "平静")
    for content in (
        "not json",
        "[]",
        '{"topic": "a", "open_items": "b"}',
        '{"topic": "  ", "open_items": "b", "tone": "c"}',
        '{"topic": 1, "open_items": "b", "tone": "c"}',
        '{"topic": "a", "open_items": null, "tone": "c"}',
    ):
        assert short_term._parse_summary_payload(content) is None, content


def test_build_summary_prompt_incremental_contains_previous_and_raw():
    prompt = short_term._build_summary_prompt(
        raw_turns="[第5轮]\nuser: 新增原文",
        previous=_summary(),
        full_refresh=False,
        max_tokens=400,
    )
    assert "json" in prompt
    assert '"topic"' in prompt and '"open_items"' in prompt and '"tone"' in prompt
    assert "旧话题" in prompt and "旧未决" in prompt and "旧情绪" in prompt
    assert "新增原文" in prompt
    assert "400 token" in prompt
    assert "不重述长期档案 facts" in prompt
    assert "retracted" in prompt and "superseded" in prompt


def test_build_summary_prompt_full_refresh_drops_previous_summary():
    prompt = short_term._build_summary_prompt(
        raw_turns="[第1轮]\nuser: 最原始原文",
        previous=_summary(),
        full_refresh=True,
        max_tokens=400,
    )
    assert "最原始原文" in prompt
    assert "全量重摘" in prompt
    assert "不要参考旧摘要" in prompt
    assert "旧话题" not in prompt and "旧未决" not in prompt and "旧情绪" not in prompt


def test_build_summary_prompt_first_version_wording():
    prompt = short_term._build_summary_prompt(
        raw_turns="[第1轮]\nuser: 第一版原文",
        previous=None,
        full_refresh=False,
        max_tokens=400,
    )
    assert "首次摘要" in prompt
    assert "上一版摘要" not in prompt
    assert "第一版原文" in prompt


def test_format_turns_groups_by_turn_index():
    rows = [
        (1, "user", "u1"),
        (1, "assistant", "a1"),
        (2, "user", "u2"),
    ]
    assert short_term._format_turns(rows) == (
        "[第1轮]\nuser: u1\nassistant: a1\n[第2轮]\nuser: u2"
    )
    assert short_term._format_turns([]) == "（无）"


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
    monkeypatch.setattr(short_term, "make_deepseek_client", lambda cfg: client)
    monkeypatch.setattr(
        short_term,
        "get_settings",
        lambda: SimpleNamespace(
            deepseek_aux_model="deepseek-aux", summary_max_tokens=400
        ),
    )
    return client


def test_generate_summary_retries_blank_then_succeeds(monkeypatch):
    client = _patch_llm(
        monkeypatch,
        [
            _response("   "),
            _response('{"topic": "话题", "open_items": "无", "tone": "平静"}'),
        ],
    )

    result = asyncio.run(
        short_term._generate_summary(
            "prompt json",
            version=1,
            range_start=1,
            range_end=4,
            full_refresh=False,
            max_tokens=400,
        )
    )

    assert result == ("话题", "无", "平静")
    assert client.chat.completions.calls == 2
    kwargs = client.chat.completions.kwargs[0]
    assert kwargs["temperature"] == 0
    assert kwargs["max_tokens"] == 400
    assert kwargs["response_format"] == {"type": "json_object"}
    assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}


def test_generate_summary_rejects_partial_and_oversize(monkeypatch):
    client = _patch_llm(
        monkeypatch,
        [
            _response(
                '{"topic": "a", "open_items": "b", "tone": "c"}', finish_reason="length"
            )
        ],
    )
    with pytest.raises(short_term.SummarizeError):
        asyncio.run(
            short_term._generate_summary(
                "prompt",
                version=1,
                range_start=1,
                range_end=4,
                full_refresh=False,
                max_tokens=400,
            )
        )
    assert client.chat.completions.calls == 1

    client = _patch_llm(
        monkeypatch,
        [
            _response(
                '{"topic": "a", "open_items": "b", "tone": "c"}',
                completion_tokens=401,
            )
            for _ in range(3)
        ],
    )
    with pytest.raises(short_term.SummarizeError):
        asyncio.run(
            short_term._generate_summary(
                "prompt",
                version=1,
                range_start=1,
                range_end=4,
                full_refresh=False,
                max_tokens=400,
            )
        )
    assert client.chat.completions.calls == 3


def test_generate_summary_api_exception_fails_fast(monkeypatch):
    client = _patch_llm(
        monkeypatch,
        [
            RuntimeError("boom"),
            _response('{"topic": "a", "open_items": "b", "tone": "c"}'),
        ],
    )
    with pytest.raises(short_term.SummarizeError):
        asyncio.run(
            short_term._generate_summary(
                "prompt",
                version=1,
                range_start=1,
                range_end=4,
                full_refresh=False,
                max_tokens=400,
            )
        )
    assert client.chat.completions.calls == 1


def test_generate_summary_empty_choices_and_bad_json_retry(monkeypatch):
    empty = SimpleNamespace(
        choices=[],
        usage=SimpleNamespace(completion_tokens_details=None, completion_tokens=0),
    )
    client = _patch_llm(
        monkeypatch,
        [empty, _response('{"topic": "a", "open_items": "b", "tone": "c"}')],
    )
    result = asyncio.run(
        short_term._generate_summary(
            "prompt",
            version=1,
            range_start=1,
            range_end=4,
            full_refresh=False,
            max_tokens=400,
        )
    )
    assert result == ("a", "b", "c")
    assert client.chat.completions.calls == 2

    bad = _patch_llm(
        monkeypatch,
        [_response('{"topic": "a"}') for _ in range(3)],
    )
    with pytest.raises(short_term.SummarizeError):
        asyncio.run(
            short_term._generate_summary(
                "prompt",
                version=1,
                range_start=1,
                range_end=4,
                full_refresh=False,
                max_tokens=400,
            )
        )
    assert bad.chat.completions.calls == 3
