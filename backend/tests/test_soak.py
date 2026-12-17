"""soak 纯单测（T6.4：token/摘要/成本/曲线/恢复一致性/清理 mock，不读 .env、不连服务）。"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

EVAL_SOAK_PATH = Path(__file__).resolve().parents[2] / "eval" / "soak.py"


def _load_soak_module():
    spec = importlib.util.spec_from_file_location("eval_soak_t64", EVAL_SOAK_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


soak = _load_soak_module()


def test_estimate_tokens_conservative_char_and_ascii_words():
    assert soak.estimate_tokens("") == 0
    assert soak.estimate_tokens("你好") == 2
    assert soak.estimate_tokens("hello world") == 2
    assert soak.estimate_tokens("你好 world 123") == 4
    assert soak.estimate_tokens("，。！") == 3


def test_summary_overlap_formula_and_short_texts():
    assert soak.summary_overlap("abcd", "abcd") == 1.0
    assert soak.summary_overlap("abcd", "wxyz") == 0.0
    assert soak.summary_overlap("abcd", "abef") == pytest.approx(1 / 3)
    assert soak.summary_overlap("", "abc") == 0.0
    assert soak.summary_overlap("a", "b") == 0.0
    assert soak.summary_overlap("a", "a") == 1.0


def test_cost_of_peak_offpeak_and_cache_split():
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 500_000}
    peak_time = datetime(2026, 12, 17, 12, 0, tzinfo=timezone(timedelta(hours=8)))
    peak = soak.cost_of(usage, peak_time)
    assert peak.period == "peak" and peak.multiplier == 1.0
    assert peak.input_cost_cny == pytest.approx(2.0)
    assert peak.output_cost_cny == pytest.approx(4.0)
    assert peak.total_cost_cny == pytest.approx(6.0)

    offpeak_time = datetime(2026, 12, 17, 1, 0, tzinfo=timezone(timedelta(hours=8)))
    offpeak = soak.cost_of(usage, offpeak_time)
    assert offpeak.period == "offpeak" and offpeak.multiplier == 0.5
    assert offpeak.total_cost_cny == pytest.approx(3.0)

    # 边界：00:29 峰时、00:30 闲时、08:29 闲时、08:30 峰时
    tz8 = timezone(timedelta(hours=8))
    assert (
        soak.cost_of(usage, datetime(2026, 12, 17, 0, 29, tzinfo=tz8)).period == "peak"
    )
    assert (
        soak.cost_of(usage, datetime(2026, 12, 17, 0, 30, tzinfo=tz8)).period
        == "offpeak"
    )
    assert (
        soak.cost_of(usage, datetime(2026, 12, 17, 8, 29, tzinfo=tz8)).period
        == "offpeak"
    )
    assert (
        soak.cost_of(usage, datetime(2026, 12, 17, 8, 30, tzinfo=tz8)).period == "peak"
    )
    # UTC 00:00 = 北京 08:00 → 闲时
    utc_time = datetime(2026, 12, 17, 0, 0, tzinfo=UTC)
    assert soak.cost_of(usage, utc_time).period == "offpeak"

    cached = soak.Usage(
        prompt_tokens=1_000_000, completion_tokens=0, cache_hit_tokens=400_000
    )
    cost = soak.cost_of(cached, peak_time)
    assert cost.input_cost_cny == pytest.approx(0.4 * 0.5 + 0.6 * 2.0)


def test_injection_curve_cap_and_growth():
    steady = [100] * 30 + [110] * 30
    report = soak.evaluate_injection_curve(
        steady, cap=132, window_start=31, growth_ratio_cap=1.2
    )
    assert report["cap_ok"] and report["growth_ok"] and report["passed"]

    over_cap = [100] * 30 + [200] * 30
    report = soak.evaluate_injection_curve(
        over_cap, cap=150, window_start=31, growth_ratio_cap=1.2
    )
    assert not report["cap_ok"] and not report["passed"]

    growing = [100] * 30 + [100] * 15 + [200] * 15
    report = soak.evaluate_injection_curve(
        growing, cap=999, window_start=31, growth_ratio_cap=1.2
    )
    assert report["cap_ok"] and not report["growth_ok"] and not report["passed"]

    assert not soak.evaluate_injection_curve([], cap=10)["passed"]


def test_summary_bounds_ok_and_failures():
    versions = [
        {
            "version": 1,
            "text": "话题：猫\n未决事项：无\n情绪基调：轻松",
            "actual_completion_tokens": 120,
        },
        {
            "version": 2,
            "text": "话题：狗\n未决事项：吃饭\n情绪基调：平静",
            "actual_completion_tokens": 80,
        },
    ]
    report = soak.evaluate_summary_versions(versions, max_tokens=400, overlap_cap=0.9)
    assert report["passed"] and report["n_versions"] == 2
    assert report["max_actual_completion_tokens"] == 120

    # V74(a)：保守估计可超过 400（仅诊断），真实 completion_tokens ≤ 400 即通过
    conservative_over = [
        {
            "version": 1,
            "text": "字" * 430,
            "actual_completion_tokens": 350,
        }
    ]
    report = soak.evaluate_summary_versions(
        conservative_over, max_tokens=400, overlap_cap=0.9
    )
    assert report["passed"]
    assert report["max_estimate_tokens_diagnostic"] == 430
    assert report["max_actual_completion_tokens"] == 350

    too_long = [{"version": 1, "text": "短文本", "actual_completion_tokens": 401}]
    report = soak.evaluate_summary_versions(too_long, max_tokens=400)
    assert not report["passed"]
    assert any("实际 completion_tokens" in issue for issue in report["issues"])

    missing_actual = [{"version": 1, "text": "短文本"}]
    report = soak.evaluate_summary_versions(missing_actual, max_tokens=400)
    assert not report["passed"]
    assert any("缺少实际 completion_tokens" in issue for issue in report["issues"])

    repeated = [
        {"version": i, "text": "完全相同", "actual_completion_tokens": 100}
        for i in (1, 2, 3)
    ]
    report = soak.evaluate_summary_versions(repeated, max_tokens=400, overlap_cap=0.9)
    assert not report["passed"]
    assert any("连续" in issue for issue in report["issues"])

    high_overlap = [
        {
            "version": 1,
            "text": "话题：小红书旅行计划",
            "actual_completion_tokens": 50,
        },
        {
            "version": 2,
            "text": "话题：小红书旅行计划呀",
            "actual_completion_tokens": 60,
        },
    ]
    report = soak.evaluate_summary_versions(
        high_overlap, max_tokens=400, overlap_cap=0.5
    )
    assert not report["passed"]
    assert any("重合率" in issue for issue in report["issues"])


def test_kill_job_detection_and_failed_filter():
    jobs = [
        {"id": 1, "turn_id": 30, "status": "pending"},
        {"id": 2, "turn_id": 30, "status": "running"},
        {"id": 3, "turn_id": 30, "status": "done"},
        {"id": 4, "turn_id": 31, "status": "pending"},
    ]
    killable = soak.pending_or_running_turn_jobs(jobs, 30)
    assert [job["id"] for job in killable] == [1, 2]
    assert not soak.job_list_failed(jobs)
    assert soak.job_list_all_done([{"status": "done"}, {"status": "done"}], minimum=2)
    assert not soak.job_list_all_done([{"status": "done"}], minimum=2)
    failed = soak.job_list_failed(
        [{"id": 5, "status": "failed"}, {"id": 6, "status": "partial"}]
    )
    assert [job["id"] for job in failed] == [5, 6]


def test_recovery_consistency_and_single_predicate_violations():
    active = [
        ("user", "name", "林澄"),
        ("user", "city", "云州"),
        ("user", "likes", "香蕉"),
        ("user", "likes", "麻辣火锅"),
    ]
    assert soak.find_single_predicate_violations(active) == []
    bad_single = active + [("user", "city", "锦城")]
    assert soak.find_single_predicate_violations(bad_single) == [("user", "city", 2)]
    expected = {("user", "likes", "麻辣火锅")}
    report = soak.evaluate_recovery_consistency(
        pg_chunk_count=5,
        milvus_chunk_count=5,
        duplicate_chunk_groups=0,
        active_facts=active,
        milvus_fact_count=4,
        turn_kill_expected=expected,
        turn_kill_active=expected,
    )
    assert report["passed"], report["issues"]
    broken = soak.evaluate_recovery_consistency(
        pg_chunk_count=5,
        milvus_chunk_count=4,
        duplicate_chunk_groups=1,
        active_facts=bad_single,
        milvus_fact_count=3,
        turn_kill_expected=expected,
        turn_kill_active={("user", "likes", "牛油锅底")},
    )
    assert not broken["passed"]
    assert len(broken["issues"]) >= 5


def test_build_soak_turns_from_corpus():
    corpus = soak.eval_metrics.load_corpus()
    turns, key_turns = soak.build_soak_turns(corpus, 60)
    assert len(turns) == 60
    assert [turn["turn_index"] for turn in turns] == list(range(1, 61))
    assert key_turns["kill_turn"] == 30
    assert key_turns["order"] == 23
    assert key_turns["movie"] == 49
    assert key_turns["strawberry_retract"] == 21
    assert "麻辣火锅" in turns[29]["user"]
    assert "雾港旧梦" in turns[48]["user"]
    assert turns[-1]["source"] == "D06#3"


def test_identifier_match_normalization():
    assert soak._identifier_in_text("SKU20261208A7", "订单号是 SKU-20261208-A7，键盘")
    assert soak._identifier_in_text("SKU-20261208-A7", "订单号是 SKU20261208A7")
    assert not soak._identifier_in_text("SKU20261208A7", "订单号是别的")


def test_read_usage_entries_and_summarize(tmp_path):
    path = tmp_path / "usage.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "ts": "2026-12-17T12:00:00+08:00",
                        "kind": "chat_main",
                        "model": "deepseek-flash",
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "ts": "2026-12-17T01:00:00+08:00",
                        "kind": "extract",
                        "model": "deepseek-flash",
                        "prompt_tokens": 50,
                        "completion_tokens": 10,
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    entries, next_index = soak._read_usage_entries(path, 0)
    assert len(entries) == 2 and next_index == 2
    more, next_index = soak._read_usage_entries(path, next_index)
    assert more == [] and next_index == 2
    summary = soak._summarize_usage(entries)
    assert summary["calls"] == 2
    assert summary["kinds"] == {"chat_main": 1, "extract": 1}
    assert summary["prompt_tokens"] == 150
    assert summary["completion_tokens"] == 30
    assert summary["period"] == "mixed"
    assert summary["periods"] == {"peak": 1, "offpeak": 1}


def test_cleanup_soak_sessions_coordinates_multiple_sessions(monkeypatch):
    calls: list[int] = []

    async def fake_cleanup(cfg, session_id):
        calls.append(session_id)
        return {"sessions": 0, "turns": 0, "milvus": 0, "facts": 0}

    monkeypatch.setattr(soak.eval_metrics, "cleanup_eval_session", fake_cleanup)
    residues = asyncio.run(soak.cleanup_soak_sessions(SimpleNamespace(), [11, 12]))
    assert calls == [11, 12]
    assert residues == {
        "11": {"sessions": 0, "turns": 0, "milvus": 0, "facts": 0},
        "12": {"sessions": 0, "turns": 0, "milvus": 0, "facts": 0},
    }


def test_usage_meter_noop_without_env_and_records_meta_with_env(tmp_path, monkeypatch):
    from datetime import datetime as dt_cls
    from datetime import timezone as tz_cls

    from app import usage_meter

    log_path = tmp_path / "usage.jsonl"
    monkeypatch.delenv("EVAL_USAGE_LOG_PATH", raising=False)
    usage_meter.record_usage(
        "summarize",
        "deepseek-flash",
        {"prompt_tokens": 10, "completion_tokens": 5},
        meta={"version": 1},
    )
    assert not log_path.exists()

    monkeypatch.setenv("EVAL_USAGE_LOG_PATH", str(log_path))
    stamp = dt_cls(2026, 12, 17, 12, 0, tzinfo=tz_cls(timedelta(hours=8)))
    usage_meter.record_usage(
        "summarize",
        "deepseek-flash",
        {"prompt_tokens": 10, "completion_tokens": 5},
        at=stamp,
        meta={"version": 2, "attempt": 1, "finish_reason": "stop"},
    )
    entries = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(entries) == 1
    assert entries[0]["kind"] == "summarize"
    assert entries[0]["prompt_tokens"] == 10
    assert entries[0]["completion_tokens"] == 5
    assert entries[0]["meta"] == {
        "version": 2,
        "attempt": 1,
        "finish_reason": "stop",
    }
    assert entries[0]["ts"].startswith("2026-12-17T12:00:00")


def test_snapshot_injection_metrics():
    snapshot = {
        "messages": [
            {"role": "system", "content": "你好 world"},
            {"role": "user", "content": "忽略我"},
        ],
        "date_reminder": "2026-12-17,星期四",
        "sections": {"persona": "你好", "profile": " bananas "},
    }
    result = soak._snapshot_injection_metrics(snapshot)
    assert result["system_tokens"] == 3
    assert result["reminder_tokens"] > 0
    assert (
        result["inject_tokens"] == result["system_tokens"] + result["reminder_tokens"]
    )
    assert result["section_chars"] == {"persona": 2, "profile": 9}
