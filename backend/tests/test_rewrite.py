"""改写响应解析单测（纯函数，不打网络，CI 可跑）。"""

from __future__ import annotations

from app.memory.episodic import MAX_REWRITE_QUERY_CHARS, _parse_rewrite_payload


def test_parses_valid_payload():
    assert _parse_rewrite_payload('{"queries": ["a", "b"]}') == ["a", "b"]


def test_rejects_bad_schema():
    for content in (
        '{"queries": "abc"}',
        '{"queries": [1, 2]}',
        '["a"]',
        '{"other": []}',
        "not json",
        '{"queries": ["a"]',  # 截断的 JSON
    ):
        assert _parse_rewrite_payload(content) is None


def test_rejects_empty_after_filtering():
    assert _parse_rewrite_payload('{"queries": []}') is None
    assert _parse_rewrite_payload('{"queries": ["  ", ""]}') is None


def test_dedupes_preserving_order():
    assert _parse_rewrite_payload('{"queries": ["a", "a", "b"]}') == ["a", "b"]


def test_truncates_to_three_queries():
    assert _parse_rewrite_payload('{"queries": ["a", "b", "c", "d"]}') == [
        "a",
        "b",
        "c",
    ]


def test_rejects_huge_integer_payload():
    """超长整数串在 int() 时抛 ValueError（不是 JSONDecodeError），不能穿出解析函数。"""
    assert _parse_rewrite_payload('{"queries": ' + "9" * 5000 + "}") is None


def test_drops_lone_surrogate_items():
    assert _parse_rewrite_payload('{"queries": ["\\ud800", "ok"]}') == ["ok"]


def test_clips_long_query():
    long_query = "x" * (MAX_REWRITE_QUERY_CHARS + 100)
    assert _parse_rewrite_payload(f'{{"queries": ["{long_query}"]}}') == [
        "x" * MAX_REWRITE_QUERY_CHARS
    ]
