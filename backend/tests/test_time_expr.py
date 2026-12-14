"""时间表达式解析器单测（纯规则，不读 `.env`，CI 可跑）。"""

from __future__ import annotations

from datetime import UTC, datetime, time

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
    assert parse_time_window("2026-13-45", NOW) is None


def test_window_is_closed_interval():
    start, end = parse_time_window("昨天", NOW)
    assert start == _bounds(2026, 12, 10)[0]
    assert end == _bounds(2026, 12, 11)[0] - 1


def test_bounds_are_local_wall_clock():
    """期望值不能和实现同源（都用 naive `.timestamp()`）——回读本地墙钟钉住时区基准。"""
    start, end = parse_time_window("昨天", NOW)
    assert datetime.fromtimestamp(start).time() == time.min
    assert datetime.fromtimestamp(end).time() == time(23, 59, 59)


def test_tz_aware_now_is_converted_to_local():
    aware = datetime(2026, 12, 11, 20, 0, tzinfo=UTC)
    assert parse_time_window("昨天", aware) == parse_time_window(
        "昨天", aware.astimezone().replace(tzinfo=None)
    )


def test_out_of_range_years_do_not_raise():
    for text in ("9999-12-31", "0001-01-01", "1970-01-01", "3001-06-01", "1234-11-22"):
        assert parse_time_window(text, NOW) is None


def test_variants_outside_vocabulary_return_none():
    for text in ("大前天", "上上周", "上上个月", "上周五", "本周五"):
        assert parse_time_window(text, NOW) is None


def test_identifier_shaped_strings_are_not_dates():
    for text in ("订单 SKU-2026-12-08 到哪了", "订单 2026-12-08-0012", "12026-12-08"):
        assert parse_time_window(text, NOW) is None


def test_first_valid_date_wins_over_invalid_candidate():
    assert parse_time_window("版本 2026-13-45 与 2026-12-08", NOW) == _bounds(
        2026, 12, 8
    )


def test_explicit_date_beats_keyword():
    assert parse_time_window("上周说的 2026-12-08 的事", NOW) == _bounds(2026, 12, 8)


def test_future_date_returns_none():
    assert parse_time_window("12月8日", datetime(2026, 1, 5, 9, 0)) is None


def test_week_boundaries_on_monday_and_sunday():
    monday = datetime(2026, 12, 7, 9, 0)
    sunday = datetime(2026, 12, 13, 9, 0)
    assert parse_time_window("本周", monday) == (
        _bounds(2026, 12, 7)[0],
        _bounds(2026, 12, 13)[1],
    )
    assert parse_time_window("上周", monday) == (
        _bounds(2026, 11, 30)[0],
        _bounds(2026, 12, 6)[1],
    )
    assert parse_time_window("本周", sunday) == (
        _bounds(2026, 12, 7)[0],
        _bounds(2026, 12, 13)[1],
    )


def test_month_and_year_boundaries():
    assert parse_time_window("上个月", datetime(2026, 1, 1, 9, 0)) == (
        _bounds(2025, 12, 1)[0],
        _bounds(2025, 12, 31)[1],
    )
    assert parse_time_window("上个月", datetime(2026, 3, 1, 9, 0)) == (
        _bounds(2026, 2, 1)[0],
        _bounds(2026, 2, 28)[1],
    )
    assert parse_time_window("上个月", datetime(2024, 3, 1, 9, 0)) == (
        _bounds(2024, 2, 1)[0],
        _bounds(2024, 2, 29)[1],
    )
