"""时间表达式解析器单测（纯规则，不读 `.env`，CI 可跑）。"""

from __future__ import annotations

from datetime import datetime

from app.memory.episodic import parse_time_window

# 2026-12-11 是星期五
NOW = datetime(2026, 12, 11, 15, 30)


def _bounds(year: int, month: int, day: int) -> tuple[int, int]:
    return (
        int(datetime(year, month, day, 0, 0).timestamp()),
        int(datetime(year, month, day, 23, 59, 59).timestamp()),
    )


def test_yesterday():
    assert parse_time_window("我昨天说的那个电影好看吗", NOW) == _bounds(2026, 12, 10)


def test_day_before_yesterday():
    assert parse_time_window("前天买的东西", NOW) == _bounds(2026, 12, 9)


def test_this_week():
    assert parse_time_window("本周聊了什么", NOW) == (
        _bounds(2026, 12, 7)[0],
        _bounds(2026, 12, 13)[1],
    )


def test_last_week():
    assert parse_time_window("上周的会议", NOW) == (
        _bounds(2026, 11, 30)[0],
        _bounds(2026, 12, 6)[1],
    )


def test_last_month():
    assert parse_time_window("上个月去过杭州", NOW) == (
        _bounds(2026, 11, 1)[0],
        _bounds(2026, 11, 30)[1],
    )


def test_iso_date():
    assert parse_time_window("2026-12-08 那天的订单", NOW) == _bounds(2026, 12, 8)


def test_cn_date_defaults_to_current_year():
    assert parse_time_window("12月8日的事", NOW) == _bounds(2026, 12, 8)
    assert parse_time_window("2025年12月8日的事", NOW) == _bounds(2025, 12, 8)


def test_unparseable_returns_none():
    assert parse_time_window("那个电影好看吗", NOW) is None


def test_invalid_date_returns_none():
    assert parse_time_window("2月30日", NOW) is None


def test_window_is_closed_interval():
    start, end = parse_time_window("昨天", NOW)
    assert start == _bounds(2026, 12, 10)[0]
    assert end == _bounds(2026, 12, 11)[0] - 1
