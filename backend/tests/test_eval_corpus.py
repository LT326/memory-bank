"""eval 语料/标注加载校验纯单测（T6.1，CI 可跑，不读 .env、不连服务）。"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest

EVAL_METRICS_PATH = Path(__file__).resolve().parents[2] / "eval" / "metrics.py"


def _load_metrics_module():
    spec = importlib.util.spec_from_file_location("eval_metrics_t61", EVAL_METRICS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


metrics = _load_metrics_module()


@pytest.fixture(scope="module")
def dataset():
    return (
        metrics.load_corpus(),
        metrics.load_fact_labels(),
        metrics.load_query_labels(),
    )


def test_repo_dataset_loads_and_validates(dataset):
    corpus, fact_labels, query_labels = dataset
    assert metrics.validate_dataset(corpus, fact_labels, query_labels) == []
    stats = metrics.dataset_stats(corpus, fact_labels, query_labels)
    assert stats["dialogues_dev"] >= 12
    assert stats["dev_turns"] >= 80
    assert stats["dev_queries"] >= 40
    assert stats["heldout_queries"] == 10
    assert stats["negatives"]["total"] >= 10
    assert stats["conflicts"]["total"] >= 8
    assert stats["max_active_facts"]["count"] >= 81
    assert all(count >= 1 for count in stats["regression_tag_counts"].values())
    assert all(stats["identifier_coverage"].values())


def test_conflicts_and_negatives_have_required_breakdown(dataset):
    corpus, fact_labels, query_labels = dataset
    stats = metrics.dataset_stats(corpus, fact_labels, query_labels)
    conflicts = stats["conflicts"]
    for key in (
        "update",
        "retract",
        "confirm",
        "multi_append",
        "time_expr_queries",
        "time_expr_rule_queries",
        "time_expr_llm_queries",
    ):
        assert conflicts[key] >= 1
    assert stats["negatives"]["chitchat_turns"] >= 1
    assert stats["negatives"]["forbidden_old_facts"] >= 1


def test_heldout_must_be_exactly_ten(dataset):
    corpus, fact_labels, query_labels = dataset
    heldout = [q for q in query_labels if q.split == "heldout"]
    trimmed = [q for q in query_labels if q.query_id != heldout[0].query_id]
    errors = metrics.validate_dataset(corpus, fact_labels, trimmed)
    assert any("held-out 查询数" in error for error in errors)


def test_missing_regression_tag_reported(dataset):
    corpus, fact_labels, query_labels = dataset
    mutated = [
        replace(q, tags=tuple(t for t in q.tags if t != "identifier_sparse_raw"))
        for q in query_labels
    ]
    errors = metrics.validate_dataset(corpus, fact_labels, mutated)
    assert any("缺少回归 tag：identifier_sparse_raw" in error for error in errors)


def test_duplicate_ids_and_foreign_refs(dataset):
    corpus, fact_labels, query_labels = dataset
    duplicated = query_labels + [query_labels[0]]
    errors = metrics.validate_dataset(corpus, fact_labels, duplicated)
    assert any("重复 query_id" in error for error in errors)

    broken = [replace(query_labels[0], dialogue_id="NOPE")] + query_labels[1:]
    errors = metrics.validate_dataset(corpus, fact_labels, broken)
    assert any("引用不存在的 dialogue_id" in error for error in errors)

    duplicate_dialogues = corpus + [corpus[0]]
    errors = metrics.validate_dataset(duplicate_dialogues, fact_labels, query_labels)
    assert any("重复 dialogue_id" in error for error in errors)


def test_fact_label_coverage_and_active_tracking(dataset):
    corpus, fact_labels, query_labels = dataset
    broken = []
    for label in fact_labels:
        if label.dialogue_id == "D02" and label.turn_index == 5:
            broken.append(
                replace(
                    label,
                    expected_facts=tuple(
                        replace(fact, object="西瓜") for fact in label.expected_facts
                    ),
                )
            )
        else:
            broken.append(label)
    errors = metrics.validate_dataset(corpus, broken, query_labels)
    assert any("retract 目标不在 active 集合" in error for error in errors)

    missing = [
        label
        for label in fact_labels
        if label.dialogue_id != "D01" or label.turn_index != 4
    ]
    errors = metrics.validate_dataset(corpus, missing, query_labels)
    assert any("缺少 fact 标注行" in error for error in errors)


def test_sensitive_patterns_rejected(dataset):
    corpus, fact_labels, query_labels = dataset
    assert metrics.find_sensitive_patterns("我的手机号是 13800138000") == ["手机号"]
    assert "邮箱" in metrics.find_sensitive_patterns("联系 test@example.com")
    dirty_dialogue = replace(
        corpus[0],
        turns=(
            replace(corpus[0].turns[0], user="我的手机号是13800138000，记住它"),
            *corpus[0].turns[1:],
        ),
    )
    errors = metrics.validate_dataset(
        [dirty_dialogue, *corpus[1:]], fact_labels, query_labels
    )
    assert any("含真实信息模式" in error for error in errors)


def test_turn_count_rule(dataset):
    corpus, fact_labels, query_labels = dataset
    short_dialogue = replace(corpus[0], turns=corpus[0].turns[:5])
    errors = metrics.validate_dataset(
        [short_dialogue, *corpus[1:]], fact_labels, query_labels
    )
    assert any("不在 6–12 内" in error for error in errors)


def test_query_kind_consistency(dataset):
    corpus, fact_labels, query_labels = dataset
    fact_query = next(q for q in query_labels if q.query_id == "d01_name")
    mutated = [replace(fact_query, target_kind="chunk")] + query_labels[1:]
    errors = metrics.validate_dataset(corpus, fact_labels, mutated)
    assert any("chunk 查询必须 expected_fact=null" in error for error in errors)

    chunk_query = next(q for q in query_labels if q.query_id == "d01_likes_chunk")
    mutated = [replace(chunk_query, target_kind="fact")] + [
        q for q in query_labels if q.query_id != chunk_query.query_id
    ]
    errors = metrics.validate_dataset(corpus, fact_labels, mutated)
    assert any("fact 查询必须提供 expected_fact" in error for error in errors)


def test_load_errors(tmp_path):
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(metrics.DatasetError):
        metrics.load_corpus(missing)

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not-json}\n", encoding="utf-8")
    with pytest.raises(metrics.DatasetError):
        metrics.load_corpus(bad_json)

    missing_field = tmp_path / "missing_field.jsonl"
    missing_field.write_text(
        '{"dialogue_id": "X", "split": "dev", "tags": []}\n', encoding="utf-8"
    )
    with pytest.raises(metrics.DatasetError):
        metrics.load_corpus(missing_field)

    query_with_offsets = tmp_path / "queries.jsonl"
    query_with_offsets.write_text(
        '{"query_id": "q1", "dialogue_id": "D01", "split": "dev", "query": "x", '
        '"target_kind": "chunk", "expected_turn_ids": [1], "expected_fact": null, '
        '"tags": [], "turn_day_offsets": [0]}\n',
        encoding="utf-8",
    )
    with pytest.raises(metrics.DatasetError):
        metrics.load_query_labels(query_with_offsets)


def test_cli_validate_ok_and_requires_flag():
    assert metrics.main(["--validate"]) == 0
    assert metrics.main([]) == 2


def test_cli_validate_bad_corpus_nonzero(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "dialogues.jsonl"
    bad.write_text("{not-json}\n", encoding="utf-8")
    monkeypatch.setattr(metrics, "CORPUS_PATH", bad)
    assert metrics.main(["--validate"]) == 1
    assert "加载失败" in capsys.readouterr().out


def test_fact_query_turn_must_contain_object(dataset):
    corpus, fact_labels, query_labels = dataset
    target = next(q for q in query_labels if q.query_id == "d01_name")
    mutated = [replace(target, expected_turn_ids=(8,))] + [
        q for q in query_labels if q.query_id != target.query_id
    ]
    errors = metrics.validate_dataset(corpus, fact_labels, mutated)
    assert any("原文不含 expected_fact.object" in error for error in errors)


def _replace_dialogue(corpus, dialogue_id, **changes):
    return [
        replace(dialogue, **changes)
        if dialogue.dialogue_id == dialogue_id
        else dialogue
        for dialogue in corpus
    ]


def test_time_expr_tags_match_parser_and_offsets(dataset):
    corpus, fact_labels, query_labels = dataset
    llm_query = next(q for q in query_labels if q.query_id == "d09_time_complex")
    mutated = [replace(llm_query, tags=("time_expr", "time_expr_rule"))] + [
        q for q in query_labels if q.query_id != llm_query.query_id
    ]
    errors = metrics.validate_dataset(corpus, fact_labels, mutated)
    assert any("确定性解析器返回 None" in error for error in errors)

    wrong_offsets = _replace_dialogue(corpus, "D05", turn_day_offsets=(0,) * 10)
    errors = metrics.validate_dataset(wrong_offsets, fact_labels, query_labels)
    assert any("不在时间窗内" in error for error in errors)

    missing_offsets = _replace_dialogue(corpus, "D05", turn_day_offsets=None)
    errors = metrics.validate_dataset(missing_offsets, fact_labels, query_labels)
    assert any("缺少 turn_day_offsets" in error for error in errors)

    non_monotonic = _replace_dialogue(
        corpus, "D11", turn_day_offsets=(0, 0, 0, 0, 0, -7, 0, 0, 0, 0)
    )
    errors = metrics.validate_dataset(non_monotonic, fact_labels, query_labels)
    assert any("单调不减" in error for error in errors)

    bad_length = _replace_dialogue(corpus, "D05", turn_day_offsets=(-1,) * 3)
    errors = metrics.validate_dataset(bad_length, fact_labels, query_labels)
    assert any("与对话轮数" in error for error in errors)

    zero_offset_llm = _replace_dialogue(corpus, "D09", turn_day_offsets=(0,) * 8)
    errors = metrics.validate_dataset(zero_offset_llm, fact_labels, query_labels)
    assert any("time_expr_llm 目标轮" in error for error in errors)

    movie = next(q for q in query_labels if q.query_id == "d05_movie")
    rule_as_llm = replace(movie, tags=("time_expr", "time_expr_llm"))
    mutated = [rule_as_llm] + [q for q in query_labels if q.query_id != movie.query_id]
    errors = metrics.validate_dataset(corpus, fact_labels, mutated)
    assert any("确定性解析器能解析出窗口" in error for error in errors)


def test_fact_81_target_must_be_outside_top80(dataset):
    corpus, fact_labels, query_labels = dataset
    fact81 = next(q for q in query_labels if q.query_id == "d04_fact81")
    in_top = replace(
        fact81,
        expected_fact=metrics.FactTriple("user.friend.阿甲", "city", "云港"),
    )
    mutated = [in_top] + [q for q in query_labels if q.query_id != fact81.query_id]
    errors = metrics.validate_dataset(corpus, fact_labels, mutated)
    assert any("注入名次" in error for error in errors)


def test_sensitive_labels_rejected(dataset):
    corpus, fact_labels, query_labels = dataset
    mutated = []
    for label in fact_labels:
        if label.dialogue_id == "D02" and label.turn_index == 7:
            mutated.append(
                replace(
                    label,
                    forbidden_facts=(
                        metrics.FactTriple("user", "city", "13800138000"),
                    ),
                )
            )
        else:
            mutated.append(label)
    errors = metrics.validate_dataset(corpus, mutated, query_labels)
    assert any("forbidden_fact 含真实信息模式" in error for error in errors)


def test_duplicate_expected_fact_and_turn_ids(dataset):
    corpus, fact_labels, query_labels = dataset
    dup_label = []
    for label in fact_labels:
        if label.dialogue_id == "D01" and label.turn_index == 4:
            facts = label.expected_facts
            dup_label.append(replace(label, expected_facts=facts + (facts[0],)))
        else:
            dup_label.append(label)
    errors = metrics.validate_dataset(corpus, dup_label, query_labels)
    assert any("重复 expected_fact" in error for error in errors)

    query = next(q for q in query_labels if q.query_id == "d01_likes_chunk")
    dup_query = replace(query, expected_turn_ids=(4, 4))
    mutated = [dup_query] + [q for q in query_labels if q.query_id != query.query_id]
    errors = metrics.validate_dataset(corpus, fact_labels, mutated)
    assert any("expected_turn_ids 含重复项" in error for error in errors)


def test_injection_rank_matches_prompt_sort_key(dataset):
    from datetime import UTC, datetime, timedelta

    from app import predicates, prompt

    corpus, fact_labels, query_labels = dataset
    stats = metrics.dataset_stats(corpus, fact_labels, query_labels)
    final_active = stats["final_active_by_dialogue"]["D04"]
    target = metrics.FactTriple("user.friend.阿甲", "likes", "下棋")
    assert (
        metrics.injection_rank_at_end("D04", stats["final_active_by_dialogue"], target)
        == 81
    )

    base = datetime(2026, 1, 1, tzinfo=UTC)
    entries = []
    for turn_index, seq, subject, predicate, obj in final_active:
        predicate_entry = predicates.get_predicate(predicate)
        assert predicate_entry is not None
        row = prompt.FactRow(
            id=seq,
            subject=subject,
            predicate=predicate,
            object=obj,
            last_confirmed_at=base + timedelta(days=turn_index),
            recall_count=0,
        )
        entries.append(
            (row, predicate_entry, predicates.render_fact(subject, predicate, obj))
        )
    ordered = sorted(entries, key=prompt._fact_sort_key)
    assert (
        ordered[80][0].subject,
        ordered[80][0].predicate,
        ordered[80][0].object,
    ) == ("user.friend.阿甲", "likes", "下棋")
