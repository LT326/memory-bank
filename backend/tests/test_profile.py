"""profile 抽取校验与响应解析单测（纯函数，不打网络，CI 可跑）。"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from app.memory import profile


def _candidate(**overrides: object) -> profile.FactCandidate:
    values: dict[str, object] = {
        "subject": "我",
        "predicate": "likes",
        "object": "香蕉",
        "evidence_turn_id": 7,
        "evidence_quote": "我最喜欢的水果是香蕉",
    }
    values.update(overrides)
    return profile.FactCandidate(**values)  # type: ignore[arg-type]


def test_build_prompt_mentions_negation_candidates():
    prompt = profile._build_prompt("我现在不讨厌熬夜了，作息调整过来了。")
    assert "否定" in prompt
    assert "不再吃" in prompt
    assert "不讨厌" in prompt


def test_validate_candidate_normalizes_vocabulary_subject_and_object():
    validated = profile.validate_candidate(
        _candidate(predicate="喜欢", object="  Banana ", evidence_quote=" 香蕉 ")
    )
    assert validated == profile.FactCandidate(
        subject="user",
        predicate="likes",
        object="banana",
        evidence_turn_id=7,
        evidence_quote="香蕉",
    )


def test_validate_candidate_accepts_canonical_friend_subject():
    validated = profile.validate_candidate(_candidate(subject="user.friend.小明"))
    assert validated is not None
    assert validated.subject == "user.friend.小明"


def test_validate_candidate_rejects_unknown_predicate(caplog):
    with caplog.at_level(logging.WARNING, logger="app.predicates"):
        assert profile.validate_candidate(_candidate(predicate="自造谓词")) is None
    assert any("unknown_predicate" in record.getMessage() for record in caplog.records)


def test_validate_candidate_rejects_unknown_subject(caplog):
    with caplog.at_level(logging.WARNING, logger="app.predicates"):
        assert profile.validate_candidate(_candidate(subject="我的同事小红")) is None
    assert any("unknown_subject" in record.getMessage() for record in caplog.records)


def test_validate_candidate_requires_evidence(caplog):
    with caplog.at_level(logging.WARNING, logger="app.memory.profile"):
        assert profile.validate_candidate(_candidate(evidence_turn_id=None)) is None
        assert profile.validate_candidate(_candidate(evidence_turn_id=0)) is None
        assert profile.validate_candidate(_candidate(evidence_quote=None)) is None
        assert profile.validate_candidate(_candidate(evidence_quote="   ")) is None
    assert (
        sum("drop_candidate" in record.getMessage() for record in caplog.records) == 4
    )


def test_validate_candidate_rejects_empty_object(caplog):
    with caplog.at_level(logging.WARNING, logger="app.memory.profile"):
        assert profile.validate_candidate(_candidate(object="　 ")) is None
    assert any("drop_candidate" in record.getMessage() for record in caplog.records)


def test_parse_extract_payload_fills_turn_id_and_tolerates_missing_quote():
    candidates = profile._parse_extract_payload(
        '{"facts": ['
        '{"subject": "我", "predicate": "likes", "object": "香蕉", "evidence_quote": "喜欢香蕉"},'
        '{"subject": "我", "predicate": "likes", "object": "苹果"}'
        "]}",
        42,
    )
    assert candidates == [
        profile.FactCandidate("我", "likes", "香蕉", 42, "喜欢香蕉"),
        profile.FactCandidate("我", "likes", "苹果", 42, None),
    ]


def test_parse_extract_payload_allows_empty_facts():
    assert profile._parse_extract_payload('{"facts": []}', 42) == []


def test_parse_extract_payload_rejects_bad_schema():
    for content in (
        '{"facts": "abc"}',
        '["facts"]',
        '{"other": []}',
        "not json",
        '{"facts": [',
        '{"facts": ' + "9" * 5000 + "}",
    ):
        assert profile._parse_extract_payload(content, 42) is None


def test_parse_extract_payload_drops_malformed_items(caplog):
    with caplog.at_level(logging.WARNING, logger="app.memory.profile"):
        candidates = profile._parse_extract_payload(
            '{"facts": ["bad", {"subject": 1, "predicate": "likes", "object": "x"}]}',
            42,
        )
    assert candidates == []
    assert (
        sum("drop_candidate" in record.getMessage() for record in caplog.records) == 2
    )


def test_extract_facts_strict_mode_raises_and_default_returns_empty(monkeypatch):
    class FakeCompletions:
        def __init__(self, response=None, error=None) -> None:
            self.response = response
            self.error = error

        async def create(self, **kwargs):
            if self.error is not None:
                raise self.error
            return self.response

    monkeypatch.setattr(
        profile,
        "get_settings",
        lambda: SimpleNamespace(deepseek_aux_model="deepseek-aux"),
    )

    failing = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions(error=TimeoutError("boom")))
    )
    monkeypatch.setattr(profile, "make_deepseek_client", lambda cfg: failing)
    assert asyncio.run(profile.extract_facts("我喜欢香蕉", 7)) == []
    with pytest.raises(profile.ExtractError):
        asyncio.run(profile.extract_facts("我喜欢香蕉", 7, raise_on_failure=True))

    partial_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content='{"facts": []}'),
                finish_reason="length",
            )
        ],
        usage=None,
    )
    partial = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions(response=partial_response))
    )
    monkeypatch.setattr(profile, "make_deepseek_client", lambda cfg: partial)
    with pytest.raises(profile.ExtractError, match="partial"):
        asyncio.run(profile.extract_facts("我喜欢香蕉", 7, raise_on_failure=True))
