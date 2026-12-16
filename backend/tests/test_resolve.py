"""冲突消解纯函数单测：句式分类与批量裁决 JSON 解析（不打网络，CI 可跑）。"""

from __future__ import annotations

import json

from app.memory import profile


def test_classify_expression_high_precision_negation():
    for quote in (
        "我不吃苹果了",
        "我不再喜欢香蕉",
        "我戒了烟",
        "我现在不吃苹果了",
        "我已经戒了游戏",
        "我再也不吃苹果了",
        "我再也不吃苹果了，苹果让我胃疼",
        "我现在不讨厌熬夜了",
        "我再不吃甜食了",
    ):
        assert profile.classify_expression(quote) == "negation", quote


def test_classify_expression_complex_and_plain():
    for quote in (
        "我不是不喜欢苹果",
        "以前爱现在不吃",
        "我不太喜欢香菜",
        "我朋友小明不喜欢篮球",
    ):
        assert profile.classify_expression(quote) == "complex", quote
    for quote in ("我喜欢香蕉", "我也喜欢橘子", "我住在武汉", "我搬到上海了", None):
        assert profile.classify_expression(quote) == "plain", quote


def test_parse_resolve_payload_valid():
    decisions = profile._parse_resolve_payload(
        '{"decisions": ['
        '{"index": 1, "action": "DELETE", "target_id": 5, "reason": "否定"},'
        '{"index": 0, "action": "NOOP", "target_id": null}'
        "]}",
        2,
    )
    assert decisions is not None
    assert [(d.index, d.action, d.target_id) for d in decisions] == [
        (0, "NOOP", None),
        (1, "DELETE", 5),
    ]


def test_parse_resolve_payload_rejects_bad_schema():
    valid = {"index": 0, "action": "NOOP", "target_id": None}
    bad_payloads = [
        "not json",
        "[]",
        '{"decisions": "abc"}',
        '{"other": []}',
        '{"decisions": []}',  # 缺候选决策
        '{"decisions": [1]}',
        '{"decisions": [{"index": 1, "action": "NOOP"}]}',  # index 越界
        '{"decisions": [{"index": true, "action": "NOOP"}]}',
        '{"decisions": [{"index": 0, "action": "BOGUS"}]}',
        '{"decisions": [{"index": 0, "action": "DELETE"}]}',  # 缺 target_id
        '{"decisions": [{"index": 0, "action": "UPDATE", "target_id": 0}]}',
        '{"decisions": [{"index": 0, "action": "NOOP", "target_id": "1"}]}',
        '{"decisions": [{"index": 0, "action": "NOOP", "reason": 1}]}',
        '{"decisions": ' + "9" * 5000 + "}",
        '{"decisions": ['
        + json.dumps(valid)
        + ", "
        + json.dumps(valid)
        + "]}",  # 重复 index
    ]
    for content in bad_payloads:
        assert profile._parse_resolve_payload(content, 1) is None, content


def test_resolve_result_id_properties():
    candidate = profile.FactCandidate("user", "likes", "香蕉", 1, "我喜欢香蕉")
    result = profile.ResolveResult(
        actions=[
            profile.ResolvedAction("ADD", candidate, fact_id=1),
            profile.ResolvedAction("UPDATE", candidate, fact_id=2, superseded_id=1),
            profile.ResolvedAction("DELETE", candidate, fact_id=3),
            profile.ResolvedAction("NOOP", candidate),
        ]
    )
    assert result.added_ids == [1]
    assert result.updated_ids == [2]
    assert result.deleted_ids == [3]


def test_resolve_result_changed_fact_ids_includes_all_retired():
    candidate = profile.FactCandidate("user", "city", "上海", 1, "我搬到上海了")
    result = profile.ResolveResult(
        actions=[
            profile.ResolvedAction(
                "UPDATE",
                candidate,
                fact_id=10,
                superseded_id=9,
                retired_ids=(9, 8),
            ),
            profile.ResolvedAction("DELETE", candidate, fact_id=7),
            profile.ResolvedAction("NOOP", candidate),
        ]
    )
    assert result.changed_fact_ids == [10, 9, 8, 7]
