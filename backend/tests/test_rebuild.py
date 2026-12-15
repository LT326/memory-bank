"""rebuild 参数校验与报告结构纯单测（不连数据库，CI 可跑）。"""

from __future__ import annotations

import asyncio

import pytest

from scripts import rebuild


def test_rebuild_validates_arguments_before_io():
    with pytest.raises(ValueError):
        asyncio.run(rebuild.rebuild(only="bogus"))
    with pytest.raises(ValueError):
        asyncio.run(rebuild.rebuild(from_turn=0))


def test_rebuild_report_defaults():
    report = rebuild.RebuildReport(only="index", chunks=2, active_facts=1)
    assert report.from_turn is None
    assert report.chunks == 2
    assert report.active_facts == 1
    assert report.stale_cleared == 0
