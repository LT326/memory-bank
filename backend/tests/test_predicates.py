"""predicates 纯逻辑单测（§5.2、风险 14、§C V1/V2）。"""

from __future__ import annotations

import logging

import pytest

from app import predicates


def test_normalize_object():
    assert predicates.normalize_object("  Banana ") == "banana"
    assert predicates.normalize_object("ＢＡＮＡＮＡ") == "banana"
    assert predicates.normalize_object("banana") == "banana"
    assert predicates.normalize_object("　香蕉　") == "香蕉"


def test_normalize_object_uses_explicit_alias_table(monkeypatch):
    monkeypatch.setitem(predicates.OBJECT_ALIASES, "banana", "香蕉")
    assert predicates.normalize_object("Banana") == "香蕉"


def test_unknown_predicate_returns_none(caplog):
    with caplog.at_level(logging.WARNING, logger="app.predicates"):
        assert predicates.get_predicate("自造谓词") is None
    assert any("unknown_predicate" in record.getMessage() for record in caplog.records)


def test_unknown_subject_returns_none(caplog):
    with caplog.at_level(logging.WARNING, logger="app.predicates"):
        assert predicates.canonical_subject("我的同事小红") is None
    assert any("unknown_subject" in record.getMessage() for record in caplog.records)


def test_get_predicate_accepts_canonical_and_display_name():
    assert predicates.get_predicate("likes") is predicates.get_predicate("喜欢")
    assert predicates.get_predicate("likes").cardinality == "multi"


def test_pinned_predicates_match_design():
    pinned = {p.name: p.priority for p in predicates.PREDICATES.values() if p.pinned}
    assert pinned == {"name": 100, "birthday": 95, "allergy": 95}


def test_subject_aliases_map_to_canonical():
    for alias in ("妹妹", "我妹妹", "小妹"):
        assert predicates.canonical_subject(alias) == "user.sister"


def test_friend_prefix_rule():
    assert predicates.canonical_subject("我朋友小明") == "user.friend.小明"
    assert predicates.canonical_subject("朋友") is None


def test_render_fact():
    assert predicates.render_fact("user", "likes", "香蕉") == "用户 喜欢 香蕉"


def test_render_fact_rejects_unknown_predicate():
    with pytest.raises(ValueError):
        predicates.render_fact("user", "自造谓词", "香蕉")
