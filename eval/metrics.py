"""eval 语料/标注加载、schema 校验与覆盖统计（T6.1，方案 §10.1，§C V69）。

用法（工作目录 `backend/`）：

    uv run python ../eval/metrics.py --validate

文件约定（V69）：
- `eval/corpus/dialogues.jsonl`：每行
  `{dialogue_id, split: "dev"|"heldout", tags, turns: [{turn_index, user, assistant}], turn_day_offsets?: [...]}`
  可选 `turn_day_offsets` 与对话轮数等长：第 i 轮相对评测当天（now）的创建时间偏移天数
  （0 = 当天、-1 = 昨天、-2 = 前天、-7 = 上周同一天），一段对话只有一条统一时间线，
  且必须按轮次单调不减（后轮不能早于前轮）；所有 `time_expr_rule`/`time_expr_llm` 查询
  引用的对话必须提供该字段：rule 查询要求 `expected_turn_ids` 对应轮次落入
  `parse_time_window(query)` 窗口内（`time_chat_regression` 要求全部轮次在窗口内）；
  llm 查询必须被规则解析器判为 None 且目标轮偏移不为 0（当天）。
- `eval/labels/facts.jsonl`：每行
  `{dialogue_id, turn_index, expected_facts: [{subject, predicate, object, action}], forbidden_facts: [{subject, predicate, object}]}`
  `action ∈ {add, update, confirm, retract}`；每段对话每一轮都必须有一条标注。
- `eval/labels/queries.jsonl`：每行
  `{query_id, dialogue_id, split, query, target_kind: "chunk"|"fact", expected_turn_ids: [...], expected_fact: {...}|null, tags: [...]}`
  `chunk` 查询要求 `expected_fact == null`；`fact` 查询要求 `expected_fact` 非空且对象出现在
  `expected_turn_ids` 的 user 原文中。

约束：语料全部合成，不得出现手机号 / 邮箱 / 身份证号等真实信息模式；`heldout` 查询恰好 10 条，
不参与任何调参；回归 tag 与负例/冲突条数下限见 `validate_dataset`。本文件在 T6.1 只提供
`--validate`，指标计算与真库评测驱动由 T6.2 补齐。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import predicates
from app.memory.episodic import parse_time_window

_VALIDATION_NOW = datetime(2026, 12, 16, 12, 0)

CORPUS_PATH = EVAL_DIR / "corpus" / "dialogues.jsonl"
FACT_LABELS_PATH = EVAL_DIR / "labels" / "facts.jsonl"
QUERY_LABELS_PATH = EVAL_DIR / "labels" / "queries.jsonl"

SPLITS = ("dev", "heldout")
ACTIONS = ("add", "update", "confirm", "retract")
TARGET_KINDS = ("chunk", "fact")
REGRESSION_TAGS: tuple[str, ...] = (
    "soft_delete_chunk_annotation",
    "stale_summary_reflection",
    "time_chat_regression",
    "dual_channel_midrank",
    "fact_81",
    "scenario_chunk_quota",
    "identifier_sparse_raw",
)
REQUIRED_DEV_DIALOGUES = 12
REQUIRED_DEV_TURNS = 80
REQUIRED_DEV_QUERIES = 40
REQUIRED_HELDOUT_QUERIES = 10
REQUIRED_NEGATIVES = 10
REQUIRED_CONFLICTS = 8
REQUIRED_ACTIVE_FACTS = 81
IDENTIFIER_PATTERNS: tuple[str, ...] = (
    "sku-20261208-a7",
    "sku20261208a7",
    "balatro",
)

_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_ID_CARD_RE = re.compile(
    r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


class DatasetError(ValueError):
    """语料/标注文件无法加载（缺文件、坏 JSON、字段类型不符）。"""


@dataclass(frozen=True)
class Turn:
    turn_index: int
    user: str
    assistant: str


@dataclass(frozen=True)
class Dialogue:
    dialogue_id: str
    split: str
    tags: tuple[str, ...]
    turns: tuple[Turn, ...]
    turn_day_offsets: tuple[int, ...] | None = None


@dataclass(frozen=True)
class FactTriple:
    subject: str
    predicate: str
    object: str


@dataclass(frozen=True)
class ExpectedFact:
    subject: str
    predicate: str
    object: str
    action: str


@dataclass(frozen=True)
class FactLabel:
    dialogue_id: str
    turn_index: int
    expected_facts: tuple[ExpectedFact, ...]
    forbidden_facts: tuple[FactTriple, ...]


@dataclass(frozen=True)
class QueryLabel:
    query_id: str
    dialogue_id: str
    split: str
    query: str
    target_kind: str
    expected_turn_ids: tuple[int, ...]
    expected_fact: FactTriple | None
    tags: tuple[str, ...]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise DatasetError(f"文件不存在：{path}")
    rows: list[dict[str, Any]] = []
    for lineno, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw.strip():
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise DatasetError(
                f"{path.name}:{lineno} JSON 解析失败：{exc.msg}"
            ) from exc
        if not isinstance(payload, dict):
            raise DatasetError(f"{path.name}:{lineno} 必须是 JSON 对象")
        rows.append(payload)
    return rows


def _require_str(row: dict[str, Any], key: str, where: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{where} 字段 {key} 必须是非空字符串")
    return value


def _require_int(row: dict[str, Any], key: str, where: str) -> int:
    value = row.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise DatasetError(f"{where} 字段 {key} 必须是整数")
    return value


def _require_str_list(row: dict[str, Any], key: str, where: str) -> list[str]:
    value = row.get(key)
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise DatasetError(f"{where} 字段 {key} 必须是非空字符串数组")
    return list(value)


def _require_int_list(row: dict[str, Any], key: str, where: str) -> list[int]:
    value = row.get(key)
    if not isinstance(value, list) or any(
        not isinstance(item, int) or isinstance(item, bool) for item in value
    ):
        raise DatasetError(f"{where} 字段 {key} 必须是整数数组")
    return list(value)


def _parse_triple(raw: Any, where: str) -> FactTriple:
    if not isinstance(raw, dict):
        raise DatasetError(f"{where} 必须是对象")
    return FactTriple(
        subject=_require_str(raw, "subject", where),
        predicate=_require_str(raw, "predicate", where),
        object=_require_str(raw, "object", where),
    )


def _parse_expected_fact(raw: Any, where: str) -> ExpectedFact:
    if not isinstance(raw, dict):
        raise DatasetError(f"{where} 必须是对象")
    action = _require_str(raw, "action", where)
    return ExpectedFact(
        subject=_require_str(raw, "subject", where),
        predicate=_require_str(raw, "predicate", where),
        object=_require_str(raw, "object", where),
        action=action,
    )


def load_corpus(path: Path | None = None) -> list[Dialogue]:
    rows = _load_jsonl(Path(path) if path is not None else CORPUS_PATH)
    dialogues: list[Dialogue] = []
    for row_index, row in enumerate(rows, start=1):
        where = f"corpus 第 {row_index} 行"
        raw_turns = row.get("turns")
        if not isinstance(raw_turns, list) or not raw_turns:
            raise DatasetError(f"{where} 字段 turns 必须是非空数组")
        turns: list[Turn] = []
        for turn_index, raw_turn in enumerate(raw_turns, start=1):
            if not isinstance(raw_turn, dict):
                raise DatasetError(f"{where} turns[{turn_index}] 必须是对象")
            turn_where = f"{where} turns[{turn_index}]"
            turns.append(
                Turn(
                    turn_index=_require_int(raw_turn, "turn_index", turn_where),
                    user=_require_str(raw_turn, "user", turn_where),
                    assistant=_require_str(raw_turn, "assistant", turn_where),
                )
            )
        raw_offsets = row.get("turn_day_offsets")
        offsets = (
            None
            if raw_offsets is None
            else tuple(_require_int_list(row, "turn_day_offsets", where))
        )
        dialogues.append(
            Dialogue(
                dialogue_id=_require_str(row, "dialogue_id", where),
                split=_require_str(row, "split", where),
                tags=tuple(_require_str_list(row, "tags", where)),
                turns=tuple(turns),
                turn_day_offsets=offsets,
            )
        )
    return dialogues


def load_fact_labels(path: Path | None = None) -> list[FactLabel]:
    rows = _load_jsonl(Path(path) if path is not None else FACT_LABELS_PATH)
    labels: list[FactLabel] = []
    for row_index, row in enumerate(rows, start=1):
        where = f"facts 第 {row_index} 行"
        raw_expected = row.get("expected_facts")
        raw_forbidden = row.get("forbidden_facts")
        if not isinstance(raw_expected, list):
            raise DatasetError(f"{where} 字段 expected_facts 必须是数组")
        if not isinstance(raw_forbidden, list):
            raise DatasetError(f"{where} 字段 forbidden_facts 必须是数组")
        expected = tuple(
            _parse_expected_fact(item, f"{where} expected_facts[{idx}]")
            for idx, item in enumerate(raw_expected, start=1)
        )
        forbidden = tuple(
            _parse_triple(item, f"{where} forbidden_facts[{idx}]")
            for idx, item in enumerate(raw_forbidden, start=1)
        )
        labels.append(
            FactLabel(
                dialogue_id=_require_str(row, "dialogue_id", where),
                turn_index=_require_int(row, "turn_index", where),
                expected_facts=expected,
                forbidden_facts=forbidden,
            )
        )
    return labels


def load_query_labels(path: Path | None = None) -> list[QueryLabel]:
    rows = _load_jsonl(Path(path) if path is not None else QUERY_LABELS_PATH)
    labels: list[QueryLabel] = []
    for row_index, row in enumerate(rows, start=1):
        where = f"queries 第 {row_index} 行"
        if "expected_fact" not in row:
            raise DatasetError(f"{where} 缺少字段 expected_fact")
        raw_fact = row.get("expected_fact")
        expected_fact = (
            None
            if raw_fact is None
            else _parse_triple(raw_fact, f"{where} expected_fact")
        )
        if "turn_day_offsets" in row:
            raise DatasetError(
                f"{where} turn_day_offsets 属于 dialogues.jsonl（对话层级）"
            )
        labels.append(
            QueryLabel(
                query_id=_require_str(row, "query_id", where),
                dialogue_id=_require_str(row, "dialogue_id", where),
                split=_require_str(row, "split", where),
                query=_require_str(row, "query", where),
                target_kind=_require_str(row, "target_kind", where),
                expected_turn_ids=tuple(
                    _require_int_list(row, "expected_turn_ids", where)
                ),
                expected_fact=expected_fact,
                tags=tuple(_require_str_list(row, "tags", where)),
            )
        )
    return labels


def find_sensitive_patterns(text: str) -> list[str]:
    """返回文本中命中的真实信息模式名列表（手机号/身份证号/邮箱）。"""
    hits: list[str] = []
    if _PHONE_RE.search(text):
        hits.append("手机号")
    if _ID_CARD_RE.search(text):
        hits.append("身份证号")
    if _EMAIL_RE.search(text):
        hits.append("邮箱")
    return hits


def _is_canonical_subject(subject: str) -> bool:
    if subject in predicates.SUBJECTS:
        return True
    prefix = predicates.FRIEND_SUBJECT_PREFIX
    if subject.startswith(prefix):
        name = subject[len(prefix) :].strip()
        return bool(name) and "\n" not in name
    return False


def _validate_triple(triple: FactTriple, where: str) -> list[str]:
    errors: list[str] = []
    if triple.predicate not in predicates.PREDICATES:
        errors.append(f"{where} predicate 不在受控词表：{triple.predicate}")
    if not _is_canonical_subject(triple.subject):
        errors.append(f"{where} subject 不是 canonical 写法：{triple.subject}")
    if predicates.normalize_object(triple.object) != triple.object:
        errors.append(f"{where} object 未归一化：{triple.object}")
    return errors


def _simulate_facts(
    corpus: list[Dialogue], fact_labels: list[FactLabel]
) -> tuple[
    dict[str, int],
    list[str],
    dict[str, int],
    dict[str, list[tuple[int, int, str, str, str]]],
    set[tuple[str, int]],
]:
    """按 expected_facts 推演 active fact 轨迹、动作计数与冲突涉及回合。"""
    labels_by_dialogue: dict[str, list[FactLabel]] = defaultdict(list)
    for label in fact_labels:
        labels_by_dialogue[label.dialogue_id].append(label)
    max_active: dict[str, int] = {}
    issues: list[str] = []
    counts = {
        "update": 0,
        "confirm": 0,
        "retract": 0,
        "multi_append": 0,
    }
    final_active: dict[str, list[tuple[int, int, str, str, str]]] = {}
    conflict_turns: set[tuple[str, int]] = set()
    for dialogue in corpus:
        active: dict[tuple[str, str, str], int] = {}
        seen_subject_predicate: set[tuple[str, str]] = set()
        dialogue_max = 0
        seq = 0
        labels = sorted(
            labels_by_dialogue.get(dialogue.dialogue_id, []),
            key=lambda label: label.turn_index,
        )
        for label in labels:
            for fact in label.expected_facts:
                key = (fact.subject, fact.predicate, fact.object)
                where = f"{label.dialogue_id} 第 {label.turn_index} 轮 {key}"
                predicate = predicates.PREDICATES.get(fact.predicate)
                is_multi = predicate is not None and predicate.cardinality == "multi"
                if fact.action == "add":
                    appended = (
                        is_multi
                        and (fact.subject, fact.predicate) in seen_subject_predicate
                        and key not in active
                    )
                    if appended:
                        counts["multi_append"] += 1
                        conflict_turns.add((label.dialogue_id, label.turn_index))
                    if key not in active:
                        seq += 1
                        active[key] = seq
                    seen_subject_predicate.add((fact.subject, fact.predicate))
                elif fact.action == "update":
                    for old_key in [
                        existing
                        for existing in active
                        if existing[0] == fact.subject
                        and existing[1] == fact.predicate
                        and existing != key
                    ]:
                        active.pop(old_key, None)
                    if key not in active:
                        seq += 1
                        active[key] = seq
                    seen_subject_predicate.add((fact.subject, fact.predicate))
                    counts["update"] += 1
                    conflict_turns.add((label.dialogue_id, label.turn_index))
                elif fact.action == "confirm":
                    if key not in active:
                        issues.append(f"{where} confirm 目标不在 active 集合")
                    counts["confirm"] += 1
                    conflict_turns.add((label.dialogue_id, label.turn_index))
                elif fact.action == "retract":
                    if key not in active:
                        issues.append(f"{where} retract 目标不在 active 集合")
                    else:
                        active.pop(key, None)
                    counts["retract"] += 1
                    conflict_turns.add((label.dialogue_id, label.turn_index))
                dialogue_max = max(dialogue_max, len(active))
        max_active[dialogue.dialogue_id] = dialogue_max
        turn_by_key = {
            (fact.subject, fact.predicate, fact.object): label.turn_index
            for label in labels
            for fact in label.expected_facts
        }
        final_active[dialogue.dialogue_id] = [
            (
                turn_by_key.get(key, 0),
                order,
                key[0],
                key[1],
                key[2],
            )
            for key, order in active.items()
        ]
    return max_active, issues, counts, final_active, conflict_turns


def injection_rank_at_end(
    dialogue_id: str,
    final_active: dict[str, list[tuple[int, int, str, str, str]]],
    target: FactTriple,
) -> int | None:
    """按注入排序近似（pinned → priority → 最近确认轮次 → 插入序）返回 1 基名次。"""
    facts = final_active.get(dialogue_id, [])

    def sort_key(item: tuple[int, int, str, str, str]) -> tuple[int, int, int, int]:
        turn_index, order, _subject, predicate_name, _object = item
        predicate = predicates.PREDICATES.get(predicate_name)
        pinned = int(predicate.pinned) if predicate else 0
        priority = predicate.priority if predicate else 0
        return (-pinned, -priority, -turn_index, order)

    for rank, item in enumerate(sorted(facts, key=sort_key), start=1):
        if (item[2], item[3], item[4]) == (
            target.subject,
            target.predicate,
            target.object,
        ):
            return rank
    return None


def dataset_stats(
    corpus: list[Dialogue], fact_labels: list[FactLabel], query_labels: list[QueryLabel]
) -> dict[str, Any]:
    dev_dialogues = [d for d in corpus if d.split == "dev"]
    heldout_dialogues = [d for d in corpus if d.split == "heldout"]
    dev_ids = {d.dialogue_id for d in dev_dialogues}
    dev_queries = [q for q in query_labels if q.split == "dev"]
    heldout_queries = [q for q in query_labels if q.split == "heldout"]
    dev_fact_labels = [label for label in fact_labels if label.dialogue_id in dev_ids]
    tag_counts = Counter(tag for query in dev_queries for tag in query.tags)

    max_active, issues, action_counts, final_active, conflict_turns = _simulate_facts(
        corpus, fact_labels
    )
    max_dialogue = max(max_active, key=lambda key: max_active[key], default=None)

    forbidden_keys = {
        (label.dialogue_id, forbidden.subject, forbidden.predicate, forbidden.object)
        for label in dev_fact_labels
        for forbidden in label.forbidden_facts
    }
    forbidden_total = len(forbidden_keys)
    chitchat_turns = sum(1 for label in dev_fact_labels if not label.expected_facts)
    time_expr_queries = sum(1 for q in dev_queries if "time_expr" in q.tags)
    conflict_action_turns = len([turn for turn in conflict_turns if turn[0] in dev_ids])
    conflicts_total = conflict_action_turns + time_expr_queries
    identifier_queries = [q for q in dev_queries if "identifier_sparse_raw" in q.tags]
    identifier_corpus_lower = " ".join(q.query.lower() for q in identifier_queries)

    return {
        "dialogues_dev": len(dev_dialogues),
        "dialogues_heldout": len(heldout_dialogues),
        "dev_turns": sum(len(d.turns) for d in dev_dialogues),
        "heldout_turns": sum(len(d.turns) for d in heldout_dialogues),
        "dev_queries": len(dev_queries),
        "heldout_queries": len(heldout_queries),
        "fact_label_rows": len(fact_labels),
        "expected_facts": sum(len(label.expected_facts) for label in fact_labels),
        "forbidden_old_facts": forbidden_total,
        "negatives": {
            "chitchat_turns": chitchat_turns,
            "forbidden_old_facts": forbidden_total,
            "total": chitchat_turns + forbidden_total,
        },
        "conflicts": {
            "update": action_counts["update"],
            "retract": action_counts["retract"],
            "confirm": action_counts["confirm"],
            "multi_append": action_counts["multi_append"],
            "fact_action_turns": conflict_action_turns,
            "time_expr_queries": time_expr_queries,
            "time_expr_rule_queries": tag_counts.get("time_expr_rule", 0),
            "time_expr_llm_queries": tag_counts.get("time_expr_llm", 0),
            "total": conflicts_total,
        },
        "regression_tag_counts": {
            tag: tag_counts.get(tag, 0) for tag in REGRESSION_TAGS
        },
        "identifier_queries": len(identifier_queries),
        "identifier_coverage": {
            pattern: pattern in identifier_corpus_lower
            for pattern in IDENTIFIER_PATTERNS
        },
        "max_active_facts": {
            "dialogue_id": max_dialogue,
            "count": max_active.get(max_dialogue, 0) if max_dialogue else 0,
        },
        "max_active_by_dialogue": max_active,
        "final_active_by_dialogue": final_active,
        "simulation_issues": issues,
    }


def validate_dataset(
    corpus: list[Dialogue], fact_labels: list[FactLabel], query_labels: list[QueryLabel]
) -> list[str]:
    errors: list[str] = []
    dialogue_by_id: dict[str, Dialogue] = {}
    for dialogue in corpus:
        if dialogue.dialogue_id in dialogue_by_id:
            errors.append(f"重复 dialogue_id：{dialogue.dialogue_id}")
        dialogue_by_id[dialogue.dialogue_id] = dialogue
        if dialogue.split not in SPLITS:
            errors.append(f"{dialogue.dialogue_id} split 非法：{dialogue.split}")
        turn_indices = [turn.turn_index for turn in dialogue.turns]
        if turn_indices != list(range(1, len(dialogue.turns) + 1)):
            errors.append(f"{dialogue.dialogue_id} turn_index 必须从 1 连续递增")
        turn_count = len(dialogue.turns)
        if "stale_summary_reflection" in dialogue.tags:
            if not 13 <= turn_count <= 16:
                errors.append(
                    f"{dialogue.dialogue_id} stale 回归用例轮数 {turn_count} 不在 13–16 内"
                )
        elif not 6 <= turn_count <= 12:
            errors.append(f"{dialogue.dialogue_id} 轮数 {turn_count} 不在 6–12 内")
        if (
            dialogue.turn_day_offsets is not None
            and len(dialogue.turn_day_offsets) != turn_count
        ):
            errors.append(
                f"{dialogue.dialogue_id} turn_day_offsets 长度 "
                f"{len(dialogue.turn_day_offsets)} 与对话轮数 {turn_count} 不一致"
            )
        elif dialogue.turn_day_offsets is not None and any(
            dialogue.turn_day_offsets[i] > dialogue.turn_day_offsets[i + 1]
            for i in range(turn_count - 1)
        ):
            errors.append(
                f"{dialogue.dialogue_id} turn_day_offsets 必须按轮次单调不减（后轮不能更早）"
            )
        for turn in dialogue.turns:
            for field_name, text in (
                ("user", turn.user),
                ("assistant", turn.assistant),
            ):
                hits = find_sensitive_patterns(text)
                if hits:
                    errors.append(
                        f"{dialogue.dialogue_id} 第 {turn.turn_index} 轮 {field_name} 含真实信息模式：{hits}"
                    )

    seen_fact_turns: set[tuple[str, int]] = set()
    covered_fact_turns: set[tuple[str, int]] = set()
    for label in fact_labels:
        where = f"facts {label.dialogue_id}#{label.turn_index}"
        dialogue = dialogue_by_id.get(label.dialogue_id)
        if dialogue is None:
            errors.append(f"{where} 引用不存在的 dialogue_id")
        else:
            valid_turn_ids = {turn.turn_index for turn in dialogue.turns}
            if label.turn_index not in valid_turn_ids:
                errors.append(f"{where} 引用不存在的 turn_index")
            else:
                covered_fact_turns.add((label.dialogue_id, label.turn_index))
        key = (label.dialogue_id, label.turn_index)
        if key in seen_fact_turns:
            errors.append(f"重复 fact 标注回合：{label.dialogue_id}#{label.turn_index}")
        seen_fact_turns.add(key)
        seen_expected: set[tuple[str, str, str, str]] = set()
        for expected in label.expected_facts:
            entry = (
                expected.subject,
                expected.predicate,
                expected.object,
                expected.action,
            )
            if entry in seen_expected:
                errors.append(f"{where} 重复 expected_fact：{entry}")
            seen_expected.add(entry)
            if expected.action not in ACTIONS:
                errors.append(f"{where} action 非法：{expected.action}")
            for text in (expected.subject, expected.object):
                hits = find_sensitive_patterns(text)
                if hits:
                    errors.append(f"{where} expected_fact 含真实信息模式：{hits}")
            errors.extend(
                _validate_triple(
                    FactTriple(expected.subject, expected.predicate, expected.object),
                    where,
                )
            )
        seen_forbidden: set[tuple[str, str, str]] = set()
        for forbidden in label.forbidden_facts:
            entry = (forbidden.subject, forbidden.predicate, forbidden.object)
            if entry in seen_forbidden:
                errors.append(f"{where} 重复 forbidden_fact：{entry}")
            seen_forbidden.add(entry)
            for text in (forbidden.subject, forbidden.object):
                hits = find_sensitive_patterns(text)
                if hits:
                    errors.append(f"{where} forbidden_fact 含真实信息模式：{hits}")
            errors.extend(_validate_triple(forbidden, f"{where} forbidden"))
    for dialogue in corpus:
        for turn in dialogue.turns:
            key = (dialogue.dialogue_id, turn.turn_index)
            if key not in covered_fact_turns:
                errors.append(
                    f"{dialogue.dialogue_id}#{turn.turn_index} 缺少 fact 标注行"
                )

    seen_query_ids: set[str] = set()
    query_texts_by_split: dict[str, set[str]] = {"dev": set(), "heldout": set()}
    for query in query_labels:
        where = f"queries {query.query_id}"
        if query.query_id in seen_query_ids:
            errors.append(f"重复 query_id：{query.query_id}")
        seen_query_ids.add(query.query_id)
        if query.split not in SPLITS:
            errors.append(f"{where} split 非法：{query.split}")
        for tag in query.tags:
            if not tag.strip():
                errors.append(f"{where} 含空 tag")
        hits = find_sensitive_patterns(query.query)
        if hits:
            errors.append(f"{where} query 含真实信息模式：{hits}")
        dialogue = dialogue_by_id.get(query.dialogue_id)
        turns_by_index = (
            {turn.turn_index: turn for turn in dialogue.turns}
            if dialogue is not None
            else {}
        )
        if dialogue is None:
            errors.append(f"{where} 引用不存在的 dialogue_id：{query.dialogue_id}")
        else:
            if query.split != dialogue.split:
                errors.append(
                    f"{where} split={query.split} 与对话 {dialogue.dialogue_id} split={dialogue.split} 不一致"
                )
            valid_turn_ids = set(turns_by_index)
            if not query.expected_turn_ids:
                errors.append(f"{where} expected_turn_ids 不能为空")
            if len(set(query.expected_turn_ids)) != len(query.expected_turn_ids):
                errors.append(f"{where} expected_turn_ids 含重复项")
            missing_turns = [
                turn_id
                for turn_id in query.expected_turn_ids
                if turn_id not in valid_turn_ids
            ]
            if missing_turns:
                errors.append(f"{where} expected_turn_ids 不存在：{missing_turns}")
        if query.target_kind not in TARGET_KINDS:
            errors.append(f"{where} target_kind 非法：{query.target_kind}")
        if query.target_kind == "chunk":
            if query.expected_fact is not None:
                errors.append(f"{where} chunk 查询必须 expected_fact=null")
        elif query.target_kind == "fact":
            if query.expected_fact is None:
                errors.append(f"{where} fact 查询必须提供 expected_fact")
            else:
                errors.extend(
                    _validate_triple(query.expected_fact, f"{where} expected_fact")
                )
                hits = find_sensitive_patterns(query.expected_fact.object)
                if hits:
                    errors.append(f"{where} expected_fact 含真实信息模式：{hits}")
                object_key = query.expected_fact.object.casefold()
                evidence_text = " ".join(
                    turns_by_index[turn_id].user.casefold()
                    for turn_id in query.expected_turn_ids
                    if turn_id in turns_by_index
                )
                if query.expected_turn_ids and object_key not in evidence_text:
                    errors.append(
                        f"{where} expected_turn_ids={list(query.expected_turn_ids)} "
                        f"的原文不含 expected_fact.object：{query.expected_fact.object}"
                    )
        offsets = dialogue.turn_day_offsets if dialogue is not None else None
        valid_offsets = (
            dialogue is not None
            and offsets is not None
            and len(offsets) == len(dialogue.turns)
        )
        if "time_expr_rule" in query.tags or "time_expr_llm" in query.tags:
            window = parse_time_window(query.query, _VALIDATION_NOW)
            if dialogue is not None and offsets is None:
                errors.append(f"{where} 引用对话缺少 turn_day_offsets（时间查询必备）")
            if "time_expr_rule" in query.tags:
                if window is None:
                    errors.append(
                        f"{where} 标为 time_expr_rule 但确定性解析器返回 None"
                    )
                if valid_offsets and window is not None and offsets is not None:

                    def _in_window(offset: int, bounds: tuple[int, int]) -> bool:
                        day = (_VALIDATION_NOW + timedelta(days=offset)).date()
                        moment = int(datetime.combine(day, time(12, 0)).timestamp())
                        return bounds[0] <= moment <= bounds[1]

                    for turn_id in query.expected_turn_ids:
                        if 1 <= turn_id <= len(offsets) and not _in_window(
                            offsets[turn_id - 1], window
                        ):
                            errors.append(
                                f"{where} expected_turn_ids={turn_id} 偏移 "
                                f"{offsets[turn_id - 1]} 天不在时间窗内"
                            )
                    if "time_chat_regression" in query.tags:
                        for turn_id, offset in enumerate(offsets, start=1):
                            if not _in_window(offset, window):
                                errors.append(
                                    f"{where} time_chat_regression 第 {turn_id} 轮"
                                    f"（偏移 {offset} 天）不在时间窗内"
                                )
            if "time_expr_llm" in query.tags:
                if window is not None:
                    errors.append(
                        f"{where} 标为 time_expr_llm 但确定性解析器能解析出窗口"
                    )
                elif valid_offsets and offsets is not None:
                    for turn_id in query.expected_turn_ids:
                        if 1 <= turn_id <= len(offsets) and offsets[turn_id - 1] == 0:
                            errors.append(
                                f"{where} time_expr_llm 目标轮 {turn_id} 偏移为 0（当天），未体现时间窗"
                            )
        if query.split in query_texts_by_split:
            query_texts_by_split[query.split].add(query.query.strip().lower())
    overlap = query_texts_by_split["dev"] & query_texts_by_split["heldout"]
    if overlap:
        errors.append(f"held-out 查询与 dev 查询文本重合：{sorted(overlap)}")

    stats = dataset_stats(corpus, fact_labels, query_labels)
    errors.extend(stats["simulation_issues"])

    if stats["dialogues_dev"] < REQUIRED_DEV_DIALOGUES:
        errors.append(f"dev 对话数 {stats['dialogues_dev']} < {REQUIRED_DEV_DIALOGUES}")
    if stats["dev_turns"] < REQUIRED_DEV_TURNS:
        errors.append(f"dev 总轮数 {stats['dev_turns']} < {REQUIRED_DEV_TURNS}")
    if stats["dev_queries"] < REQUIRED_DEV_QUERIES:
        errors.append(f"dev 查询数 {stats['dev_queries']} < {REQUIRED_DEV_QUERIES}")
    if stats["heldout_queries"] != REQUIRED_HELDOUT_QUERIES:
        errors.append(
            f"held-out 查询数 {stats['heldout_queries']} != {REQUIRED_HELDOUT_QUERIES}"
        )
    tag_counts = stats["regression_tag_counts"]
    for tag in REGRESSION_TAGS:
        if tag_counts.get(tag, 0) < 1:
            errors.append(f"dev 查询缺少回归 tag：{tag}")
    if stats["negatives"]["total"] < REQUIRED_NEGATIVES:
        errors.append(f"负例总数 {stats['negatives']['total']} < {REQUIRED_NEGATIVES}")
    conflicts = stats["conflicts"]
    for category in (
        "update",
        "retract",
        "confirm",
        "multi_append",
        "time_expr_queries",
        "time_expr_rule_queries",
        "time_expr_llm_queries",
    ):
        if conflicts[category] < 1:
            errors.append(f"更新/冲突用例缺少类别：{category}")
    if conflicts["total"] < REQUIRED_CONFLICTS:
        errors.append(f"更新/冲突用例总数 {conflicts['total']} < {REQUIRED_CONFLICTS}")
    for pattern, covered in stats["identifier_coverage"].items():
        if not covered:
            errors.append(f"identifier_sparse_raw 查询未覆盖：{pattern}")

    max_fact_dialogue = stats["max_active_facts"]["dialogue_id"]
    if stats["max_active_facts"]["count"] < REQUIRED_ACTIVE_FACTS:
        errors.append(
            f"没有对话达到 {REQUIRED_ACTIVE_FACTS} 条 active fact（最大 {stats['max_active_facts']['count']}）"
        )
    fact_81_queries = [
        q for q in query_labels if q.split == "dev" and "fact_81" in q.tags
    ]
    if not fact_81_queries:
        errors.append("缺少 fact_81 查询")
    else:
        for query in fact_81_queries:
            count = stats["max_active_by_dialogue"].get(query.dialogue_id, 0)
            if count < REQUIRED_ACTIVE_FACTS:
                errors.append(
                    f"{query.query_id} 的对话 {query.dialogue_id} active fact 仅 {count} 条（需 ≥81）"
                )
            if query.expected_fact is not None:
                rank = injection_rank_at_end(
                    query.dialogue_id,
                    stats["final_active_by_dialogue"],
                    query.expected_fact,
                )
                if rank is None:
                    errors.append(f"{query.query_id} 目标事实不在最终 active 集合")
                elif rank <= 80:
                    errors.append(
                        f"{query.query_id} 目标事实注入名次为 {rank}（需 > 80 才不在 top-80 注入内）"
                    )
    if max_fact_dialogue is None:
        errors.append("语料为空")

    stale_queries = [
        q
        for q in query_labels
        if q.split == "dev" and "stale_summary_reflection" in q.tags
    ]
    if not stale_queries:
        errors.append("缺少 stale_summary_reflection 查询")
    else:
        stale_ids = {q.dialogue_id for q in stale_queries}
        stale_retract_ok = {
            dialogue_id: any(
                label.dialogue_id == dialogue_id
                and any(fact.action == "retract" for fact in label.expected_facts)
                and label.turn_index > 12
                for label in fact_labels
            )
            for dialogue_id in stale_ids
        }
        for dialogue_id, ok in stale_retract_ok.items():
            if not ok:
                errors.append(
                    f"{dialogue_id} stale 回归对话缺少第 12 轮之后的 retract 标注"
                )
    return errors


def format_report(stats: dict[str, Any], errors: list[str]) -> str:
    lines = [
        "=== eval 数据集统计 ===",
        f"对话：dev={stats['dialogues_dev']}，held-out={stats['dialogues_heldout']}",
        f"轮数：dev={stats['dev_turns']}，held-out={stats['heldout_turns']}",
        f"查询：dev={stats['dev_queries']}，held-out={stats['heldout_queries']}",
        f"fact 标注行={stats['fact_label_rows']}，expected_facts={stats['expected_facts']}",
        (
            f"负例（dev）：闲聊/空预期轮={stats['negatives']['chitchat_turns']}，"
            f"被否定/被替代旧事实={stats['negatives']['forbidden_old_facts']}，"
            f"合计={stats['negatives']['total']}"
        ),
        (
            "更新/冲突（dev，冲突动作回合 + 时间查询）："
            f"update={stats['conflicts']['update']}，"
            f"retract={stats['conflicts']['retract']}，"
            f"confirm={stats['conflicts']['confirm']}，"
            f"multi_append={stats['conflicts']['multi_append']}，"
            f"冲突动作回合={stats['conflicts']['fact_action_turns']}，"
            f"time_expr 查询={stats['conflicts']['time_expr_queries']}"
            f"（rule={stats['conflicts']['time_expr_rule_queries']}，"
            f"llm={stats['conflicts']['time_expr_llm_queries']}），"
            f"合计={stats['conflicts']['total']}"
        ),
        "回归 tag 覆盖（dev 查询）："
        + "，".join(
            f"{tag}={count}" for tag, count in stats["regression_tag_counts"].items()
        ),
        "标识符覆盖（identifier_sparse_raw）："
        + "，".join(
            f"{pattern}={'OK' if covered else 'MISSING'}"
            for pattern, covered in stats["identifier_coverage"].items()
        ),
        (
            f"最大 active fact：{stats['max_active_facts']['dialogue_id']}="
            f"{stats['max_active_facts']['count']}"
        ),
        f"held-out 恰好 10 条：{'OK' if stats['heldout_queries'] == 10 else 'FAIL'}",
        "=== 校验结果 ===",
    ]
    if errors:
        lines.extend(f"FAIL {error}" for error in errors)
    else:
        lines.append("全部通过（0 项错误）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="eval 语料与标注校验（T6.1）")
    parser.add_argument(
        "--validate",
        action="store_true",
        help="加载 eval/corpus 与 eval/labels 并校验 schema、覆盖与统计",
    )
    args = parser.parse_args(argv)
    if not args.validate:
        parser.print_help()
        return 2
    try:
        corpus = load_corpus()
        fact_labels = load_fact_labels()
        query_labels = load_query_labels()
    except DatasetError as exc:
        print(f"加载失败：{exc}")
        return 1
    errors = validate_dataset(corpus, fact_labels, query_labels)
    stats = dataset_stats(corpus, fact_labels, query_labels)
    print(format_report(stats, errors))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
