"""eval 语料校验、记忆质量评测与死代码检测（T6.1/T6.2，方案 §10.1，§C V69–V71）。

用法（工作目录 `backend/`）：

    uv run python ../eval/metrics.py --validate
    uv run python ../eval/metrics.py --run --split dev [--no-profile-injection full|pinned-only]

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

`--run`（T6.2）：真库/真 Milvus/真 LLM 逐段运行评测（隔离与清理见 V70），输出抽取
precision/recall、误记率、profile/chunk 两路径 hit@1/hit@k、no-profile-injection 两档、
7 条回归断言、V40/V42 统计、8 个死代码机制开/关差异比例（V71）；原始分数与逐条判决落
`data/eval/<run_id>-<split>.json`。`--validate` 只做语料/标注校验、不连任何服务。
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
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
EVAL_TITLE_PREFIX = "__eval__"
TEMP_COSINE_FLOOR = 0.99
DEAD_CODE_MECHANISMS: tuple[str, ...] = (
    "cosine_floor",
    "time_boost_alpha",
    "vocab_interception",
    "stale_annotation",
    "summary_reextract",
    "sparse_raw_path",
    "fact_quota",
    "fact_index_stage",
)
ACCEPTANCE_1_QUERY_IDS: tuple[str, ...] = (
    "d01_name",
    "d01_allergy",
    "d01_likes_chunk",
)
ACCEPTANCE_3_QUERY_IDS: tuple[str, ...] = (
    "d05_movie",
    "d06_map",
    "d07_hotpot",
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


FactKey = tuple[str, str, str]


def _rate(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def compute_extraction_metrics(
    expected_by_dialogue: dict[str, set[FactKey]],
    actual_by_dialogue: dict[str, set[FactKey]],
) -> dict[str, Any]:
    """最终 active fact 集合比对：micro（总计）+ macro（按对话平均）。"""
    dialogue_ids = sorted(set(expected_by_dialogue) | set(actual_by_dialogue))
    per_dialogue: dict[str, dict[str, Any]] = {}
    total_expected = 0
    total_actual = 0
    total_tp = 0
    macro_precision: list[float] = []
    macro_recall: list[float] = []
    for dialogue_id in dialogue_ids:
        expected = set(expected_by_dialogue.get(dialogue_id, set()))
        actual = set(actual_by_dialogue.get(dialogue_id, set()))
        tp = len(expected & actual)
        fp = len(actual - expected)
        fn = len(expected - actual)
        if not expected and not actual:
            # 本就不该记任何事实、实际也没记：空-空按完美弃权计，不拖累 macro
            precision = 1.0
            recall = 1.0
        else:
            precision = _rate(tp, tp + fp)
            recall = _rate(tp, tp + fn)
        per_dialogue[dialogue_id] = {
            "expected": len(expected),
            "actual": len(actual),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
        }
        total_expected += len(expected)
        total_actual += len(actual)
        total_tp += tp
        macro_precision.append(precision)
        macro_recall.append(recall)
    return {
        "n_dialogues": len(dialogue_ids),
        "expected_total": total_expected,
        "actual_total": total_actual,
        "tp": total_tp,
        "fp": total_actual - total_tp,
        "fn": total_expected - total_tp,
        "micro": {
            "precision": _rate(total_tp, total_actual),
            "recall": _rate(total_tp, total_expected),
            "n_expected": total_expected,
            "n_actual": total_actual,
        },
        "macro": {
            "precision": sum(macro_precision) / len(macro_precision)
            if macro_precision
            else 0.0,
            "recall": sum(macro_recall) / len(macro_recall) if macro_recall else 0.0,
            "n": len(macro_precision),
        },
        "per_dialogue": per_dialogue,
    }


def compute_false_memory_rate(violations: int, negative_cases: int) -> dict[str, Any]:
    """误记率 = 被误记为 active 的负例条数 ÷ 负例总数。"""
    return {
        "violations": int(violations),
        "n": int(negative_cases),
        "rate": _rate(violations, negative_cases),
    }


def compute_false_memory_violations(
    fact_rows: Sequence[tuple[int, str, str, str, str, int]],
    chitchat_turn_ids: set[int],
    forbidden_triples: set[FactKey],
    active_facts: set[FactKey],
) -> dict[str, int]:
    """只统计当前 active 的误记（按 active fact 三元组去重）。

    违反任一负例条件（evidence 来自空预期轮，或三元组属于 forbidden 旧事实）的 active
    fact 只计一次；fact_rows 每项为 `(id, subject, predicate, object, status, evidence_turn_id)`。
    """
    active_rows = [row for row in fact_rows if row[4] == "active"]
    chitchat_triples = {
        (row[1], row[2], row[3])
        for row in active_rows
        if int(row[5]) in chitchat_turn_ids
    }
    forbidden_active_triples = forbidden_triples & active_facts
    violating = chitchat_triples | forbidden_active_triples
    return {
        "chitchat_active": len(chitchat_triples),
        "forbidden_active": len(forbidden_active_triples),
        "total": len(violating),
    }


def compute_retrieval_metrics(
    ranks: Sequence[int | None], k: int = 5
) -> dict[str, Any]:
    """ranks 为每条查询目标命中位置（1 基，None 未命中）；空集返回 n=0。"""
    n = len(ranks)
    hit1 = sum(1 for rank in ranks if rank == 1)
    hitk = sum(1 for rank in ranks if rank is not None and 1 <= rank <= k)
    return {
        "n": n,
        "k": k,
        "hit@1_count": hit1,
        "hit@k_count": hitk,
        "hit@1": _rate(hit1, n),
        "hit@k": _rate(hitk, n),
    }


def _aligned_output_pairs(
    enabled_outputs: Sequence[Any] | dict[str, Any],
    disabled_outputs: Sequence[Any] | dict[str, Any],
) -> list[tuple[Any, Any]]:
    if isinstance(enabled_outputs, dict) and isinstance(disabled_outputs, dict):
        keys = sorted(set(enabled_outputs) | set(disabled_outputs))
        return [(enabled_outputs.get(key), disabled_outputs.get(key)) for key in keys]
    if len(enabled_outputs) != len(disabled_outputs):
        raise ValueError("enabled_outputs 与 disabled_outputs 长度不一致")
    return list(zip(enabled_outputs, disabled_outputs, strict=True))


def dead_code_diff_ratio(
    enabled_outputs: Sequence[Any] | dict[str, Any],
    disabled_outputs: Sequence[Any] | dict[str, Any],
) -> float:
    """开/关两次最终输出发生变化的条目比例；空集返回 0.0。"""
    pairs = _aligned_output_pairs(enabled_outputs, disabled_outputs)
    if not pairs:
        return 0.0
    changed = sum(1 for enabled, disabled in pairs if enabled != disabled)
    return changed / len(pairs)


def dead_code_report(
    name: str,
    enabled_outputs: Sequence[Any] | dict[str, Any],
    disabled_outputs: Sequence[Any] | dict[str, Any],
    *,
    scope: str = "dev_queries",
) -> dict[str, Any]:
    pairs = _aligned_output_pairs(enabled_outputs, disabled_outputs)
    if isinstance(enabled_outputs, dict):
        keys = sorted(set(enabled_outputs) | set(disabled_outputs))
    else:
        keys = [str(index) for index in range(len(pairs))]
    changed_ids = [
        key
        for key, (enabled, disabled) in zip(keys, pairs, strict=True)
        if enabled != disabled
    ]
    return {
        "name": name,
        "scope": scope,
        "n": len(pairs),
        "changed": len(changed_ids),
        "ratio": _rate(len(changed_ids), len(pairs)),
        "changed_ids": changed_ids,
    }


def distribution_stats(scores: Sequence[float]) -> dict[str, Any]:
    values = list(scores)
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "min": ordered[0],
        "median": statistics.median(ordered),
        "max": ordered[-1],
    }


def cosine_floor_candidates(
    relevant_scores: Sequence[float], irrelevant_scores: Sequence[float]
) -> list[tuple[float, float]]:
    """返回按偏好排序的（阈值, balanced accuracy）候选：accuracy 降序，并列阈值降序。"""
    relevant = list(relevant_scores)
    irrelevant = list(irrelevant_scores)
    if not relevant and not irrelevant:
        raise ValueError("相关与不相关余弦样本均为空，无法标定 COSINE_FLOOR")
    if not irrelevant:
        threshold = round(max(0.0, min(relevant) - 0.01), 2)
        return [(threshold, 1.0)]
    if not relevant:
        threshold = round(min(1.0, max(irrelevant) + 0.01), 2)
        return [(threshold, 1.0)]
    values = sorted(set(relevant) | set(irrelevant))
    candidates: set[float] = set()
    rounded_values = {round(value, 2) for value in values}
    for value in rounded_values:
        candidates.update({round(value - 0.01, 2), value, round(value + 0.01, 2)})
    for left, right in itertools.pairwise(values):
        mid = round((left + right) / 2, 2)
        candidates.update({round(mid - 0.01, 2), mid, round(mid + 0.01, 2)})
    scored: list[tuple[float, float]] = []
    for raw_threshold in sorted(candidates):
        threshold = min(1.0, max(0.0, float(raw_threshold)))
        kept_relevant = sum(1 for score in relevant if score >= threshold)
        blocked_irrelevant = sum(1 for score in irrelevant if score < threshold)
        balanced = 0.5 * (
            kept_relevant / len(relevant) + blocked_irrelevant / len(irrelevant)
        )
        scored.append((threshold, balanced))
    scored.sort(key=lambda item: (-item[1], -item[0]))
    return scored


def choose_cosine_floor(
    relevant_scores: Sequence[float],
    irrelevant_scores: Sequence[float],
    *,
    max_threshold: float | None = None,
) -> float:
    """V72：以 dev 两类 dense 余弦分布选门槛（最大化 balanced accuracy，并列取更高阈值）。"""
    candidates = cosine_floor_candidates(relevant_scores, irrelevant_scores)
    if max_threshold is not None:
        candidates = [item for item in candidates if item[0] <= max_threshold + 1e-9]
        if not candidates:
            raise ValueError("max_threshold 过滤后无可用 COSINE_FLOOR 候选")
    return candidates[0][0]


def choose_alpha(dev_results_by_alpha: dict[float, dict[str, Any]]) -> float:
    """V72：在 time_chat_regression 仍 PASS 的 α 中取时间类 hit@1 最高者；并列优先保持 0.4。"""
    eligible = [
        (float(alpha), data)
        for alpha, data in dev_results_by_alpha.items()
        if data.get("time_chat_regression_pass")
    ]
    if not eligible:
        raise ValueError("没有满足 time_chat_regression 的 TIME_BOOST_ALPHA 候选")

    def rank(item: tuple[float, dict[str, Any]]) -> tuple[float, int, float]:
        alpha, data = item
        return (
            float(data.get("time_hit_at_1", 0.0)),
            1 if abs(alpha - 0.4) < 1e-9 else 0,
            alpha,
        )

    return max(eligible, key=rank)[0]


def select_topk_from_items(
    items: Sequence[dict[str, Any]],
    *,
    floor: float | None,
    alpha: float,
    time_range: tuple[int, int] | None,
    top_k: int,
) -> list[dict[str, Any]]:
    """按给定 floor/α 对候选池重排并取 top-k（与 episodic.retrieve 的口径一致）。"""
    kept: list[dict[str, Any]] = []
    for item in items:
        dense_cosine = item.get("dense_cosine")
        if floor is not None and dense_cosine is not None and dense_cosine < floor:
            continue
        created_at = int(item.get("created_at", 0))
        in_range = bool(
            time_range is not None and time_range[0] <= created_at <= time_range[1]
        )
        copy = dict(item)
        copy["kept_by_floor"] = True
        copy["in_time_range"] = in_range
        copy["final"] = float(item.get("rrf", 0.0)) * (
            1.0 + alpha * (1.0 if in_range else 0.0)
        )
        kept.append(copy)
    if time_range is None:
        kept.sort(key=lambda recall: (-recall["final"], -int(recall["created_at"])))
    else:
        center = (time_range[0] + time_range[1]) / 2
        kept.sort(
            key=lambda recall: (
                -recall["final"],
                abs(int(recall["created_at"]) - center),
            )
        )
    return kept[:top_k]


def recompute_query_result(
    query_ctx: dict[str, Any],
    *,
    floor: float | None,
    alpha: float,
    top_k: int,
) -> dict[str, Any]:
    """从候选池按给定配置重算单条查询结果（供标定验证，不访问 DB/Milvus）。"""
    time_range_raw = query_ctx.get("time_range")
    time_range = (
        (int(time_range_raw[0]), int(time_range_raw[1]))
        if time_range_raw is not None
        else None
    )
    recalls = select_topk_from_items(
        query_ctx.get("candidates", []),
        floor=floor,
        alpha=alpha,
        time_range=time_range,
        top_k=top_k,
    )
    expected_turns = set(query_ctx.get("expected_turn_ids") or [])
    expected_fact = query_ctx.get("expected_fact")
    rendered = (
        predicates.render_fact(
            expected_fact["subject"],
            expected_fact["predicate"],
            expected_fact["object"],
        )
        if expected_fact
        else None
    )
    chunk_rank = None
    any_rank = None
    for index, recall in enumerate(recalls, start=1):
        if recall.get("kind") == "chunk" and recall.get("turn_index") in expected_turns:
            if chunk_rank is None:
                chunk_rank = index
            if any_rank is None:
                any_rank = index
        elif (
            recall.get("kind") == "fact"
            and rendered is not None
            and recall.get("text") == rendered
            and any_rank is None
        ):
            any_rank = index
    return {
        "query_id": query_ctx["query_id"],
        "dialogue_id": query_ctx["dialogue_id"],
        "split": query_ctx["split"],
        "query": query_ctx["query"],
        "target_kind": query_ctx["target_kind"],
        "expected_turn_ids": list(query_ctx.get("expected_turn_ids") or []),
        "expected_fact": expected_fact,
        "tags": list(query_ctx.get("tags") or []),
        "time_range": list(time_range) if time_range is not None else None,
        "recalls": recalls,
        "chunk_rank": chunk_rank,
        "any_rank": any_rank,
        "profile_rank": query_ctx.get("profile_rank"),
        "profile_present": bool(query_ctx.get("profile_present")),
    }


def _time_chat_regression_pass(query_results: Sequence[dict[str, Any]]) -> bool:
    tagged = [
        item
        for item in query_results
        if item.get("split") == "dev"
        and "time_chat_regression" in (item.get("tags") or [])
    ]
    if not tagged:
        return False
    for item in tagged:
        recalls = item.get("recalls") or []
        if item.get("time_range") is None or not recalls:
            return False
        top1 = recalls[0]
        expected_turns = set(item.get("expected_turn_ids") or [])
        if not (
            top1.get("kind") == "chunk"
            and _recall_dialogue_turn_index(top1) in expected_turns
        ):
            return False
    return True


def compute_v42_parse_hit_rate(
    query_labels: Sequence[QueryLabel], now: datetime, *, split: str = "dev"
) -> dict[str, Any]:
    """指定 split 的时间查询中确定性解析器能给出窗口的比例（V42）。"""
    time_queries = [
        q for q in query_labels if q.split == split and "time_expr" in q.tags
    ]
    rule_hits = sum(
        1 for q in time_queries if parse_time_window(q.query, now) is not None
    )
    return {
        "n": len(time_queries),
        "rule_hits": rule_hits,
        "rate": _rate(rule_hits, len(time_queries)),
        "rule_tagged": sum(1 for q in time_queries if "time_expr_rule" in q.tags),
        "llm_tagged": sum(1 for q in time_queries if "time_expr_llm" in q.tags),
    }


def _recall_dialogue_turn_index(recall: dict[str, Any]) -> Any:
    if recall.get("turn_index") is not None:
        return recall.get("turn_index")
    return recall.get("turn_id")


def _recall_target_chunk(query_result: dict[str, Any]) -> dict[str, Any] | None:
    expected_turns = set(query_result.get("expected_turn_ids") or [])
    for recall in query_result.get("recalls") or []:
        if (
            recall.get("kind") == "chunk"
            and _recall_dialogue_turn_index(recall) in expected_turns
        ):
            return recall
    return None


def _chunk_rank(query_result: dict[str, Any]) -> int | None:
    expected_turns = set(query_result.get("expected_turn_ids") or [])
    for index, recall in enumerate(query_result.get("recalls") or [], start=1):
        if (
            recall.get("kind") == "chunk"
            and _recall_dialogue_turn_index(recall) in expected_turns
        ):
            return index
    return None


def _expected_rendered(query_result: dict[str, Any]) -> str | None:
    fact = query_result.get("expected_fact")
    if not fact:
        return None
    try:
        return predicates.render_fact(
            fact["subject"], fact["predicate"], fact["object"]
        )
    except (ValueError, KeyError, TypeError):
        return None


def evaluate_regression_assertions(
    query_results: Sequence[dict[str, Any]],
    dialogue_states: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """按 §10.1 的 7 个回归 tag 判定 PASS/FAIL（纯函数，供单测与驱动复用）。"""
    dev_results = [item for item in query_results if item.get("split") == "dev"]

    def tagged(tag: str) -> list[dict[str, Any]]:
        return [item for item in dev_results if tag in (item.get("tags") or [])]

    report: dict[str, dict[str, Any]] = {}

    checks: list[tuple[str, bool, str]] = []
    for item in tagged("soft_delete_chunk_annotation"):
        recall = _recall_target_chunk(item)
        ok = bool(recall and recall.get("annotation"))
        checks.append(
            (
                item["query_id"],
                ok,
                f"target_annotation={recall.get('annotation') if recall else None}",
            )
        )
    report["soft_delete_chunk_annotation"] = {
        "passed": bool(checks) and all(ok for _, ok, _ in checks),
        "n": len(checks),
        "details": [
            {"id": query_id, "ok": ok, "detail": detail}
            for query_id, ok, detail in checks
        ],
    }

    checks = []
    for item in tagged("stale_summary_reflection"):
        state = dialogue_states.get(item["dialogue_id"], {})
        active = {tuple(fact) for fact in state.get("active_facts", [])}
        forbidden_active = [
            triple
            for triple in state.get("forbidden_facts", [])
            if tuple(triple) in active
        ]
        summary_versions = int(state.get("summary_versions", 0))
        reflection_versions = int(state.get("reflection_versions", 0))
        latest_stale = bool(state.get("latest_summary_stale")) or bool(
            state.get("latest_reflection_stale")
        )
        ok = (
            summary_versions >= 2
            and reflection_versions >= 2
            and not latest_stale
            and not forbidden_active
        )
        checks.append(
            (
                item["query_id"],
                ok,
                (
                    f"summary_versions={summary_versions} "
                    f"reflection_versions={reflection_versions} "
                    f"latest_stale={latest_stale} forbidden_active={forbidden_active}"
                ),
            )
        )
    report["stale_summary_reflection"] = {
        "passed": bool(checks) and all(ok for _, ok, _ in checks),
        "n": len(checks),
        "details": [
            {"id": query_id, "ok": ok, "detail": detail}
            for query_id, ok, detail in checks
        ],
    }

    checks = []
    for item in tagged("time_chat_regression"):
        recalls = item.get("recalls") or []
        expected_turns = set(item.get("expected_turn_ids") or [])
        top1 = recalls[0] if recalls else {}
        ok = (
            item.get("time_range") is not None
            and top1.get("kind") == "chunk"
            and _recall_dialogue_turn_index(top1) in expected_turns
        )
        checks.append(
            (
                item["query_id"],
                ok,
                (
                    f"time_range={item.get('time_range')} "
                    f"top1_turn_index={_recall_dialogue_turn_index(top1)} "
                    f"top1_kind={top1.get('kind')}"
                ),
            )
        )
    report["time_chat_regression"] = {
        "passed": bool(checks) and all(ok for _, ok, _ in checks),
        "n": len(checks),
        "details": [
            {"id": query_id, "ok": ok, "detail": detail}
            for query_id, ok, detail in checks
        ],
    }

    checks = []
    for item in tagged("dual_channel_midrank"):
        recall = _recall_target_chunk(item)
        rank = _chunk_rank(item)
        ok = bool(
            recall
            and rank is not None
            and rank <= 5
            and recall.get("dense_cosine") is not None
            and recall.get("bm25") is not None
        )
        checks.append(
            (
                item["query_id"],
                ok,
                (
                    f"chunk_rank={rank} "
                    f"dense={bool(recall and recall.get('dense_cosine') is not None)} "
                    f"bm25={bool(recall and recall.get('bm25') is not None)}"
                ),
            )
        )
    report["dual_channel_midrank"] = {
        "passed": bool(checks) and all(ok for _, ok, _ in checks),
        "n": len(checks),
        "details": [
            {"id": query_id, "ok": ok, "detail": detail}
            for query_id, ok, detail in checks
        ],
    }

    checks = []
    for item in tagged("fact_81"):
        rendered = _expected_rendered(item)
        in_profile = bool(item.get("profile_present")) or (
            item.get("profile_rank") is not None
        )
        fact_rank = None
        if rendered is not None:
            for index, recall in enumerate(item.get("recalls") or [], start=1):
                if recall.get("kind") == "fact" and recall.get("text") == rendered:
                    fact_rank = index
                    break
        ok = bool(
            rendered is not None
            and not in_profile
            and fact_rank is not None
            and fact_rank <= 5
        )
        checks.append(
            (
                item["query_id"],
                ok,
                f"rendered={rendered} in_profile={in_profile} fact_rank={fact_rank}",
            )
        )
    report["fact_81"] = {
        "passed": bool(checks) and all(ok for _, ok, _ in checks),
        "n": len(checks),
        "details": [
            {"id": query_id, "ok": ok, "detail": detail}
            for query_id, ok, detail in checks
        ],
    }

    checks = []
    for item in tagged("scenario_chunk_quota"):
        recalls = item.get("recalls") or []
        chunk_count = sum(1 for recall in recalls if recall.get("kind") == "chunk")
        rank = _chunk_rank(item)
        ok = chunk_count >= 1 and rank is not None and rank <= 5
        checks.append(
            (
                item["query_id"],
                ok,
                f"top_chunks={chunk_count} target_chunk_rank={rank}",
            )
        )
    report["scenario_chunk_quota"] = {
        "passed": bool(checks) and all(ok for _, ok, _ in checks),
        "n": len(checks),
        "details": [
            {"id": query_id, "ok": ok, "detail": detail}
            for query_id, ok, detail in checks
        ],
    }

    checks = []
    for item in tagged("identifier_sparse_raw"):
        rank = _chunk_rank(item)
        recall = _recall_target_chunk(item)
        dense_hit = bool(
            recall
            and (
                recall.get("dense_cosine") is not None
                or "dense" in (recall.get("paths") or [])
            )
        )
        is_sku = "sku" in item["query"].lower()
        if is_sku:
            ok = rank == 1
            requirement = "hit@1"
        else:
            ok = rank is not None and rank <= 5
            requirement = "hit@5"
        checks.append(
            (
                item["query_id"],
                ok,
                (
                    f"query={item['query']!r} requirement={requirement} "
                    f"chunk_rank={rank} dense_hit={dense_hit}"
                ),
            )
        )
    report["identifier_sparse_raw"] = {
        "passed": bool(checks) and all(ok for _, ok, _ in checks),
        "n": len(checks),
        "details": [
            {"id": query_id, "ok": ok, "detail": detail}
            for query_id, ok, detail in checks
        ],
    }
    return report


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


_UNSET = object()
EVAL_RESULTS_DIR = REPO_ROOT / "data" / "eval"


@contextmanager
def _patched_attr(module: Any, name: str, value: Any):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


@contextmanager
def _cached_episodic_embeddings(cache: dict[str, list[float]]):
    from app.memory import episodic

    original = episodic.embed_texts

    async def wrapped(texts: Sequence[str], *, client: Any = None):
        missing = [text for text in texts if text not in cache]
        if missing:
            vectors = await original(missing, client=client)
            for text, vector in zip(missing, vectors, strict=True):
                cache[text] = vector
        return [cache[text] for text in texts]

    episodic.embed_texts = wrapped
    try:
        yield
    finally:
        episodic.embed_texts = original


@dataclass
class _PromptContext:
    facts: list[Any]
    summary: Any | None
    reflection: Any | None
    window: list[Any]


async def _load_prompt_context(session_id: int) -> _PromptContext:
    from app import prompt
    from app.db import connection
    from app.memory import short_term
    from app.memory.reflection import Reflection
    from app.memory.short_term import Summary

    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT id, subject, predicate, object, last_confirmed_at, recall_count "
            "FROM facts WHERE status = 'active' ORDER BY id"
        )
        facts = [
            prompt.FactRow(
                id=int(row[0]),
                subject=row[1],
                predicate=row[2],
                object=row[3],
                last_confirmed_at=row[4],
                recall_count=int(row[5]),
            )
            for row in await cur.fetchall()
        ]
        await cur.execute(
            "SELECT id, session_id, version, range_start, range_end, topic, "
            "open_items, tone, stale, stale_reason FROM summaries "
            "WHERE session_id = %s ORDER BY version DESC LIMIT 1",
            (session_id,),
        )
        row = await cur.fetchone()
        summary = (
            Summary(
                id=int(row[0]),
                session_id=int(row[1]),
                version=int(row[2]),
                range_start=int(row[3]),
                range_end=int(row[4]),
                topic=row[5],
                open_items=row[6],
                tone=row[7],
                stale=bool(row[8]),
                stale_reason=row[9],
            )
            if row is not None
            else None
        )
        await cur.execute(
            "SELECT id, session_id, version, range_start, range_end, content, "
            "stale, stale_reason FROM reflections "
            "WHERE session_id = %s ORDER BY version DESC LIMIT 1",
            (session_id,),
        )
        row = await cur.fetchone()
        reflection = (
            Reflection(
                id=int(row[0]),
                session_id=int(row[1]),
                version=int(row[2]),
                range_start=int(row[3]),
                range_end=int(row[4]),
                content=row[5],
                stale=bool(row[6]),
                stale_reason=row[7],
            )
            if row is not None
            else None
        )
    window = await short_term.build_window(session_id)
    return _PromptContext(
        facts=facts, summary=summary, reflection=reflection, window=window
    )


async def _load_stale_previous_versions(
    session_id: int,
) -> tuple[Any | None, Any | None, bool]:
    """返回（上一版摘要并标 stale、上一版反思并标 stale、是否存在可回退版本）。"""
    from app.db import connection
    from app.memory.reflection import Reflection
    from app.memory.short_term import Summary

    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT id, session_id, version, range_start, range_end, topic, "
            "open_items, tone, stale, stale_reason FROM summaries "
            "WHERE session_id = %s ORDER BY version DESC",
            (session_id,),
        )
        summary_rows = await cur.fetchall()
        await cur.execute(
            "SELECT id, session_id, version, range_start, range_end, content, "
            "stale, stale_reason FROM reflections "
            "WHERE session_id = %s ORDER BY version DESC",
            (session_id,),
        )
        reflection_rows = await cur.fetchall()
    has_previous = len(summary_rows) >= 2 or len(reflection_rows) >= 2
    old_summary = None
    if len(summary_rows) >= 2:
        row = summary_rows[1]
        old_summary = Summary(
            id=int(row[0]),
            session_id=int(row[1]),
            version=int(row[2]),
            range_start=int(row[3]),
            range_end=int(row[4]),
            topic=row[5],
            open_items=row[6],
            tone=row[7],
            stale=True,
            stale_reason=row[9],
        )
    old_reflection = None
    if len(reflection_rows) >= 2:
        row = reflection_rows[1]
        old_reflection = Reflection(
            id=int(row[0]),
            session_id=int(row[1]),
            version=int(row[2]),
            range_start=int(row[3]),
            range_end=int(row[4]),
            content=row[5],
            stale=True,
            stale_reason=row[7],
        )
    return old_summary, old_reflection, has_previous


def _assemble_with_context(
    ctx: _PromptContext,
    *,
    persona_text: str,
    query_text: str,
    recalls: Sequence[Any],
    cfg: Any,
    eval_now: datetime,
    facts_mode: str = "normal",
    summary: Any = _UNSET,
    reflection: Any = _UNSET,
) -> Any:
    from app import prompt

    facts = list(ctx.facts)
    if facts_mode == "none":
        facts = []
    elif facts_mode == "pinned_only":
        filtered = []
        for fact in facts:
            entry = predicates.get_predicate(fact.predicate)
            if entry is not None and entry.pinned:
                filtered.append(fact)
        facts = filtered
    elif facts_mode != "normal":
        raise ValueError(f"未知 facts_mode：{facts_mode}")
    chosen_summary = ctx.summary if summary is _UNSET else summary
    chosen_reflection = ctx.reflection if reflection is _UNSET else reflection
    return prompt.assemble_messages(
        persona_text=persona_text,
        facts=facts,
        reflection=chosen_reflection,
        summary=chosen_summary,
        recalls=list(recalls),
        window=ctx.window,
        current_turn_id=0,
        current_user_message=query_text,
        now=eval_now,
        cfg=cfg,
    )


def _profile_lines_from_sections(sections: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for key in ("pinned_profile", "profile"):
        for line in (sections.get(key) or "").splitlines():
            if line.startswith("- "):
                lines.append(line[2:])
    return lines


def _profile_rank(
    sections: dict[str, Any], expected_rendered: str | None
) -> int | None:
    if expected_rendered is None:
        return None
    lines = _profile_lines_from_sections(sections)
    try:
        return lines.index(expected_rendered) + 1
    except ValueError:
        return None


def _recall_any_match(
    recall: Any,
    recall_turn_index: int | None,
    expected_turns: set[int],
    expected_rendered: str | None,
) -> bool:
    if recall.kind == "chunk" and recall_turn_index in expected_turns:
        return True
    return bool(
        recall.kind == "fact"
        and expected_rendered is not None
        and recall.text == expected_rendered
    )


def _any_rank(
    recalls: Sequence[Any], query: QueryLabel, turn_index_by_id: dict[int, int]
) -> int | None:
    expected_turns = set(query.expected_turn_ids)
    rendered = (
        predicates.render_fact(
            query.expected_fact.subject,
            query.expected_fact.predicate,
            query.expected_fact.object,
        )
        if query.expected_fact is not None
        else None
    )
    for index, recall in enumerate(recalls, start=1):
        turn_index = turn_index_by_id.get(int(recall.turn_id))
        if _recall_any_match(recall, turn_index, expected_turns, rendered):
            return index
    return None


def _chunk_rank_recalls(
    recalls: Sequence[Any], query: QueryLabel, turn_index_by_id: dict[int, int]
) -> int | None:
    expected_turns = set(query.expected_turn_ids)
    for index, recall in enumerate(recalls, start=1):
        turn_index = turn_index_by_id.get(int(recall.turn_id))
        if recall.kind == "chunk" and turn_index in expected_turns:
            return index
    return None


def _serialize_recall(
    recall: Any, turn_index_by_id: dict[int, int] | None = None
) -> dict[str, Any]:
    return {
        "pk": int(recall.pk),
        "kind": recall.kind,
        "text": recall.text,
        "session_id": int(recall.session_id),
        "turn_id": int(recall.turn_id),
        "turn_index": (
            turn_index_by_id.get(int(recall.turn_id))
            if turn_index_by_id is not None
            else None
        ),
        "created_at": int(recall.created_at),
        "dense_cosine": recall.dense_cosine,
        "bm25": recall.bm25,
        "bm25_raw": recall.bm25_raw,
        "paths": list(recall.paths),
        "best_rank": recall.best_rank,
        "rrf": recall.rrf,
        "final": recall.final,
        "in_time_range": recall.in_time_range,
        "kept_by_floor": recall.kept_by_floor,
        "annotation": recall.annotation,
    }


async def _debug_selected_pks(
    queries: Sequence[str],
    time_range: tuple[int, int] | None,
    cfg: Any,
) -> tuple[int, ...]:
    from app.memory import episodic

    result = await episodic.debug_search(queries, time_range=time_range, cfg=cfg)
    return tuple(int(item["pk"]) for item in result["items"] if item.get("selected"))


def _vocab_probe(profile_module: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    candidates = {
        "unknown_predicate": profile_module.FactCandidate(
            "user", "pet", "团子", 1, "我养了一只叫团子的橘猫"
        ),
        "unknown_subject": profile_module.FactCandidate(
            "邻居", "likes", "狗", 1, "邻居喜欢狗"
        ),
        "valid_likes": profile_module.FactCandidate(
            "user", "likes", "香蕉", 1, "我喜欢香蕉"
        ),
        "valid_alias": profile_module.FactCandidate(
            "我妹妹", "likes", "画画", 1, "我妹妹喜欢画画"
        ),
    }

    def signature(candidate: Any) -> Any:
        if candidate is None:
            return None
        return (
            candidate.subject,
            candidate.predicate,
            candidate.object,
            candidate.evidence_turn_id,
            candidate.evidence_quote,
        )

    def lenient(candidate: Any) -> Any:
        predicate_entry = predicates.get_predicate(candidate.predicate)
        subject = predicates.canonical_subject(candidate.subject) or candidate.subject
        return profile_module.FactCandidate(
            subject=subject,
            predicate=predicate_entry.name
            if predicate_entry is not None
            else candidate.predicate,
            object=predicates.normalize_object(candidate.object),
            evidence_turn_id=candidate.evidence_turn_id,
            evidence_quote=(candidate.evidence_quote or "").strip(),
        )

    enabled = {
        key: signature(profile_module.validate_candidate(candidate))
        for key, candidate in candidates.items()
    }
    with _patched_attr(profile_module, "validate_candidate", lenient):
        disabled = {
            key: signature(profile_module.validate_candidate(candidate))
            for key, candidate in candidates.items()
        }
    return enabled, disabled


async def _create_eval_session(title: str) -> int:
    from app.db import connection, transaction

    async with connection() as conn, transaction(conn), conn.cursor() as cur:
        await cur.execute(
            "INSERT INTO sessions (title) VALUES (%s) RETURNING id", (title,)
        )
        row = await cur.fetchone()
    assert row is not None
    return int(row[0])


async def _insert_eval_turn(
    session_id: int,
    turn_index: int,
    user_text: str,
    assistant_text: str,
    created_at: datetime,
) -> int:
    from app.db import connection, transaction

    async with connection() as conn, transaction(conn), conn.cursor() as cur:
        await cur.execute(
            "INSERT INTO turns (session_id, turn_index, created_at) "
            "VALUES (%s, %s, %s) RETURNING id",
            (session_id, turn_index, created_at),
        )
        row = await cur.fetchone()
        assert row is not None
        turn_id = int(row[0])
        await cur.execute(
            "INSERT INTO messages (turn_id, role, content) VALUES (%s, 'user', %s)",
            (turn_id, user_text),
        )
        await cur.execute(
            "INSERT INTO messages (turn_id, role, content) VALUES (%s, 'assistant', %s)",
            (turn_id, assistant_text),
        )
        await cur.execute(
            "UPDATE sessions SET updated_at = now() WHERE id = %s", (session_id,)
        )
    return turn_id


async def _assert_jobs_drained(session_id: int) -> dict[str, list[dict[str, Any]]]:
    from app.db import connection

    async with connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT task_type, stage, status, error FROM memory_jobs "
            "WHERE session_id = %s ORDER BY id",
            (session_id,),
        )
        rows = await cur.fetchall()
    pending = [
        {
            "task_type": row[0],
            "stage": row[1],
            "status": row[2],
            "error": row[3],
        }
        for row in rows
        if row[2] in ("pending", "running")
    ]
    failed = [
        {
            "task_type": row[0],
            "stage": row[1],
            "status": row[2],
            "error": row[3],
        }
        for row in rows
        if row[2] in ("failed", "partial")
    ]
    if pending:
        raise RuntimeError(
            f"eval session {session_id} 有 {len(pending)} 个任务未排空"
            "（可能有常驻后端占用 worker advisory lock）"
        )
    return {"failed": failed}


async def _insert_assistant_placeholder_never() -> None:  # pragma: no cover
    return None


async def cleanup_eval_session(cfg: Any, session_id: int) -> dict[str, int]:
    """删除 eval session 的 PG 行（级联）与 Milvus 实体，返回残留计数。"""
    from app.clients import make_milvus_client
    from app.db import connection, transaction

    chunk_ids: list[int] = []
    fact_ids: list[int] = []
    client = make_milvus_client(cfg)
    try:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM turns WHERE session_id = %s", (session_id,)
            )
            turn_ids = [int(row[0]) for row in await cur.fetchall()]
            await cur.execute(
                "SELECT id FROM chunks WHERE session_id = %s", (session_id,)
            )
            chunk_ids = [int(row[0]) for row in await cur.fetchall()]
            if turn_ids:
                await cur.execute(
                    "SELECT id FROM facts WHERE evidence_turn_id = ANY(%s)",
                    (turn_ids,),
                )
                fact_ids = [int(row[0]) for row in await cur.fetchall()]
        ids = sorted(set(chunk_ids) | set(fact_ids))
        if ids:
            client.delete(cfg.milvus_collection, ids=ids)
        async with connection() as conn, transaction(conn), conn.cursor() as cur:
            if fact_ids:
                await cur.execute(
                    "UPDATE summaries SET stale_reason = NULL "
                    "WHERE stale_reason = ANY(%s)",
                    (fact_ids,),
                )
                await cur.execute(
                    "UPDATE reflections SET stale_reason = NULL "
                    "WHERE stale_reason = ANY(%s)",
                    (fact_ids,),
                )
                await cur.execute(
                    "UPDATE facts SET supersedes_id = NULL "
                    "WHERE id = ANY(%s) OR supersedes_id = ANY(%s)",
                    (fact_ids, fact_ids),
                )
                await cur.execute("DELETE FROM facts WHERE id = ANY(%s)", (fact_ids,))
            await cur.execute("DELETE FROM sessions WHERE id = %s", (session_id,))
        residue = {
            "sessions": 0,
            "turns": 0,
            "messages": 0,
            "chunks": 0,
            "facts": 0,
            "jobs": 0,
            "summaries": 0,
            "reflections": 0,
            "milvus": 0,
        }
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT count(*) FROM sessions WHERE id = %s", (session_id,)
            )
            residue["sessions"] = int((await cur.fetchone())[0])
            await cur.execute(
                "SELECT count(*) FROM turns WHERE session_id = %s", (session_id,)
            )
            residue["turns"] = int((await cur.fetchone())[0])
            await cur.execute(
                "SELECT count(*) FROM messages m JOIN turns t ON t.id = m.turn_id "
                "WHERE t.session_id = %s",
                (session_id,),
            )
            residue["messages"] = int((await cur.fetchone())[0])
            await cur.execute(
                "SELECT count(*) FROM chunks WHERE session_id = %s", (session_id,)
            )
            residue["chunks"] = int((await cur.fetchone())[0])
            await cur.execute(
                "SELECT count(*) FROM memory_jobs WHERE session_id = %s",
                (session_id,),
            )
            residue["jobs"] = int((await cur.fetchone())[0])
            await cur.execute(
                "SELECT count(*) FROM summaries WHERE session_id = %s",
                (session_id,),
            )
            residue["summaries"] = int((await cur.fetchone())[0])
            await cur.execute(
                "SELECT count(*) FROM reflections WHERE session_id = %s",
                (session_id,),
            )
            residue["reflections"] = int((await cur.fetchone())[0])
            if fact_ids:
                await cur.execute(
                    "SELECT count(*) FROM facts WHERE id = ANY(%s)", (fact_ids,)
                )
                residue["facts"] = int((await cur.fetchone())[0])
        milvus_rows = list(
            client.query(
                collection_name=cfg.milvus_collection,
                filter=f"session_id == {session_id}",
                output_fields=["pk"],
                limit=16384,
                consistency_level="Strong",
            )
        )
        residue["milvus"] = len(milvus_rows)
        if milvus_rows:
            leftover = [int(row["pk"]) for row in milvus_rows]
            client.delete(cfg.milvus_collection, ids=leftover)
            residue["milvus"] = len(
                list(
                    client.query(
                        collection_name=cfg.milvus_collection,
                        filter=f"session_id == {session_id}",
                        output_fields=["pk"],
                        limit=16384,
                        consistency_level="Strong",
                    )
                )
            )
        return residue
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


async def _seed_dialogue_turns(
    session_id: int, dialogue: Dialogue, eval_now: datetime
) -> tuple[dict[int, int], list[dict[str, Any]]]:
    """逐轮写入 turn/messages → 入队 → drain worker（生产链路）。"""
    from app.memory import jobs, pipeline

    turn_ids_by_index: dict[int, int] = {}
    offsets = dialogue.turn_day_offsets
    for turn in dialogue.turns:
        offset = offsets[turn.turn_index - 1] if offsets is not None else 0
        created_at = datetime.combine(
            eval_now.date() + timedelta(days=offset), time(12, 0)
        ).astimezone()
        turn_id = await _insert_eval_turn(
            session_id, turn.turn_index, turn.user, turn.assistant, created_at
        )
        turn_ids_by_index[turn.turn_index] = turn_id
        await jobs.enqueue_turn_jobs(turn_id)
        await jobs.enqueue_due_cross_turn_jobs(session_id, trigger_turn_id=turn_id)
        await pipeline.run_worker(drain=True)
        await _assert_jobs_drained(session_id)
    job_failures = (await _assert_jobs_drained(session_id))["failed"]
    return turn_ids_by_index, job_failures


async def _prepare_eval_state(cfg: Any) -> dict[str, Any]:
    """清理历史 __eval__ 残留并断言正式库/集合为空；返回原 persona 快照。"""
    from app.clients import make_milvus_client
    from app.db import connection

    client = make_milvus_client(cfg)
    try:
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id FROM sessions WHERE starts_with(title, %s) ORDER BY id",
                (f"{EVAL_TITLE_PREFIX}:",),
            )
            leftover_sessions = [int(row[0]) for row in await cur.fetchall()]
        for session_id in leftover_sessions:
            residue = await cleanup_eval_session(cfg, session_id)
            if any(residue.values()):
                raise RuntimeError(
                    f"清理历史 eval session {session_id} 失败：{residue}"
                )
        async with connection() as conn, conn.cursor() as cur:
            counts = {}
            for table in (
                "sessions",
                "turns",
                "messages",
                "chunks",
                "facts",
                "summaries",
                "reflections",
                "memory_jobs",
            ):
                await cur.execute(f"SELECT count(*) FROM {table}")
                counts[table] = int((await cur.fetchone())[0])
            if any(counts.values()):
                raise RuntimeError(
                    "eval 要求隔离的空库/空集合（仅保留 persona），当前非空："
                    f"{counts}；请先清理或在临时库/临时 collection 上运行"
                )
            await cur.execute(
                "SELECT name, personality, style, relationship, deep_thinking "
                "FROM persona WHERE id = 1"
            )
            row = await cur.fetchone()
            persona_snapshot = tuple(row) if row is not None else None
        milvus_rows = list(
            client.query(
                collection_name=cfg.milvus_collection,
                filter="pk >= 0",
                output_fields=["pk"],
                limit=1,
                consistency_level="Strong",
            )
        )
        if milvus_rows:
            raise RuntimeError(
                "eval 要求 Milvus collection 为空；当前存在实体，"
                "请先清理或在临时 collection 上运行"
            )
        return {
            "persona_snapshot": persona_snapshot,
            "cleaned_leftover_sessions": leftover_sessions,
        }
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


def format_run_report(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    extraction = metrics["extraction"]
    lines = [
        f"=== T6.2 eval run（split={result['split']}, run_id={result['run_id']}）===",
        (
            f"抽取：micro precision={extraction['micro']['precision']:.3f} "
            f"recall={extraction['micro']['recall']:.3f} "
            f"（n_expected={extraction['micro']['n_expected']}, "
            f"n_actual={extraction['micro']['n_actual']}, "
            f"tp={extraction['tp']}, fp={extraction['fp']}, fn={extraction['fn']}）；"
            f"macro precision={extraction['macro']['precision']:.3f} "
            f"recall={extraction['macro']['recall']:.3f} "
            f"（n_dialogues={extraction['macro']['n']}）"
        ),
        (
            f"误记率：{metrics['false_memory']['rate']:.3f}"
            f"（violations={metrics['false_memory']['violations']} / "
            f"n={metrics['false_memory']['n']}）"
        ),
        (
            f"检索 profile 档：hit@1={metrics['profile_path']['hit@1']:.3f} "
            f"hit@k(5)={metrics['profile_path']['hit@k']:.3f} "
            f"（n={metrics['profile_path']['n']}）；"
            f"其中进入档案段比例={metrics['profile_presence_rate']:.3f}"
        ),
        (
            f"检索 chunk 档：hit@1={metrics['chunk_path']['hit@1']:.3f} "
            f"hit@k(5)={metrics['chunk_path']['hit@k']:.3f} "
            f"（n={metrics['chunk_path']['n']}）"
        ),
        "no-profile-injection 两档：",
    ]
    requested_mode = result.get("requested_no_profile_injection")
    if requested_mode:
        key = requested_mode.replace("-", "_")
        selected = metrics["modes"][key]
        lines.insert(
            1,
            f"指定 --no-profile-injection 档：{requested_mode} "
            f"retrieval_any hit@1={selected['retrieval_any']['hit@1']:.3f} "
            f"hit@k(5)={selected['retrieval_any']['hit@k']:.3f} "
            f"profile hit@1={selected['profile_path']['hit@1']:.3f} "
            f"hit@k(5)={selected['profile_path']['hit@k']:.3f}",
        )
    for mode in ("full", "pinned_only"):
        mode_metrics = metrics["modes"][mode]
        lines.append(
            f"  {mode}：retrieval_any hit@1={mode_metrics['retrieval_any']['hit@1']:.3f} "
            f"hit@k(5)={mode_metrics['retrieval_any']['hit@k']:.3f} "
            f"（n={mode_metrics['retrieval_any']['n']}）；"
            f"profile hit@1={mode_metrics['profile_path']['hit@1']:.3f} "
            f"hit@k(5)={mode_metrics['profile_path']['hit@k']:.3f} "
            f"（n={mode_metrics['profile_path']['n']}）"
        )
        for label in ("验收1", "验收3"):
            acceptance_items = mode_metrics["acceptance"].get(label, [])
            parts = [
                f"{item['query_id']}:{item['query']!r} rank={item['rank']}"
                for item in acceptance_items
            ]
            passed = sum(1 for item in acceptance_items if item["hit@k"])
            lines.append(
                f"    {label}（{passed}/{len(acceptance_items)} hit@5）："
                + "；".join(parts)
            )
    is_dev = result["split"] == "dev"
    lines.append(
        "7 条回归断言：" if is_dev else "7 条回归断言（heldout 仅报数，不判定）："
    )
    for tag, payload in metrics["regressions"].items():
        if is_dev:
            status = "PASS" if payload["passed"] else "FAIL"
        else:
            status = "INFO"
        detail = "；".join(
            f"{item['id']}:{item['detail']}" for item in payload["details"]
        )
        lines.append(f"  [{status}] {tag}（n={payload['n']}）{detail}")
    v40 = metrics["v40_dense_miss"]
    lines.append(
        f"V40 无 dense 命中进入 top-5 占比：{v40['rate']:.3f}"
        f"（{v40['dense_miss']}/{v40['n']}）"
    )
    v42 = metrics["v42_time_parse"]
    lines.append(
        f"V42 时间表达式确定性解析命中率：{v42['rate']:.3f}"
        f"（{v42['rule_hits']}/{v42['n']}；"
        f"rule_tagged={v42['rule_tagged']}, llm_tagged={v42['llm_tagged']}）"
    )
    lines.append(
        "死代码开/关差异比例（均需 > 0）："
        if is_dev
        else "死代码开/关差异比例（heldout 仅报数，不判定）："
    )
    for name in DEAD_CODE_MECHANISMS:
        payload = metrics["dead_code"]["mechanisms"][name]
        if is_dev:
            mark = "OK" if payload["ratio"] > 0 else "FAIL"
        else:
            mark = "INFO"
        lines.append(
            f"  [{mark}] {name}：ratio={payload['ratio']:.3f}"
            f"（{payload['changed']}/{payload['n']}, scope={payload['scope']}）"
        )
    cleanup = result["cleanup"]
    total_residue = sum(
        value for residue in cleanup.values() for value in residue.values()
    )
    lines.append(
        "清理残留：sessions/turns/messages/chunks/facts/jobs/summaries/reflections/milvus "
        f"全部为 0（判定={total_residue}）"
    )
    lines.append(f"原始分数与逐条判决：{result['raw_results_path']}")
    lines.append(
        f"passed={result['passed']}；persona_unchanged={result['persona_unchanged']}；"
        f"job_failure_count={result.get('job_failure_count', 0)}"
    )
    return "\n".join(lines)


async def run_eval(
    split: str = "dev", *, no_profile_injection: str | None = None
) -> dict[str, Any]:
    """真库/真 Milvus/真 LLM 评测驱动（T6.2，V70/V71）。"""
    if split not in SPLITS:
        raise ValueError(f"未知 split：{split}")
    if no_profile_injection not in (None, "full", "pinned-only"):
        raise ValueError(f"未知 --no-profile-injection：{no_profile_injection}")
    from app import prompt
    from app.clients import (
        close_app_clients,
        make_app_clients,
        set_shared_clients,
    )
    from app.config import get_settings
    from app.db import close_pool, connection
    from app.memory import episodic, profile

    cfg = get_settings()
    corpus = load_corpus()
    fact_labels = load_fact_labels()
    query_labels = load_query_labels()
    eval_now = datetime.now().astimezone()
    run_id = eval_now.strftime("%Y%m%d-%H%M%S")
    selected_dialogues = [d for d in corpus if d.split == split]
    {d.dialogue_id for d in selected_dialogues}
    labels_by_dialogue: dict[str, list[FactLabel]] = defaultdict(list)
    for label in fact_labels:
        labels_by_dialogue[label.dialogue_id].append(label)
    queries_by_dialogue: dict[str, list[QueryLabel]] = defaultdict(list)
    for query in query_labels:
        if query.split == split:
            queries_by_dialogue[query.dialogue_id].append(query)

    clients = make_app_clients(cfg)
    set_shared_clients(clients)
    embedding_cache: dict[str, list[float]] = {}
    query_results: list[dict[str, Any]] = []
    dialogue_states: dict[str, dict[str, Any]] = {}
    cleanup_residues: dict[str, dict[str, int]] = {}
    dead_code_enabled: dict[str, dict[str, Any]] = {
        name: {} for name in DEAD_CODE_MECHANISMS
    }
    dead_code_disabled: dict[str, dict[str, Any]] = {
        name: {} for name in DEAD_CODE_MECHANISMS
    }
    extraction_expected: dict[str, set[FactKey]] = {}
    extraction_actual: dict[str, set[FactKey]] = {}
    false_memory_violations = 0
    false_memory_negative_cases = 0
    job_failures: dict[str, list[dict[str, Any]]] = {}
    _expected_active_all, _, _, final_active, _ = _simulate_facts(corpus, fact_labels)

    prepared = await _prepare_eval_state(cfg)
    persona_before = prepared["persona_snapshot"]
    try:
        with _cached_episodic_embeddings(embedding_cache):
            for dialogue in selected_dialogues:
                session_id = await _create_eval_session(
                    f"{EVAL_TITLE_PREFIX}:{dialogue.dialogue_id}:{run_id}"
                )
                try:
                    (
                        turn_ids_by_index,
                        dialogue_job_failures,
                    ) = await _seed_dialogue_turns(session_id, dialogue, eval_now)
                    job_failures[dialogue.dialogue_id] = dialogue_job_failures
                    turn_index_by_id = {
                        turn_id: turn_index
                        for turn_index, turn_id in turn_ids_by_index.items()
                    }

                    async with connection() as conn, conn.cursor() as cur:
                        await cur.execute(
                            "SELECT id, subject, predicate, object, status, "
                            "evidence_turn_id FROM facts ORDER BY id"
                        )
                        fact_rows_all = await cur.fetchall()
                        await cur.execute(
                            "SELECT count(*), max(version), "
                            "bool_or(stale) FILTER (WHERE version = "
                            "(SELECT max(version) FROM summaries s2 "
                            "WHERE s2.session_id = s.session_id)) "
                            "FROM summaries s WHERE session_id = %s",
                            (session_id,),
                        )
                        summary_agg = await cur.fetchone()
                        await cur.execute(
                            "SELECT count(*), max(version), "
                            "bool_or(stale) FILTER (WHERE version = "
                            "(SELECT max(version) FROM reflections r2 "
                            "WHERE r2.session_id = r.session_id)) "
                            "FROM reflections r WHERE session_id = %s",
                            (session_id,),
                        )
                        reflection_agg = await cur.fetchone()
                    active_facts = {
                        (row[1], row[2], row[3])
                        for row in fact_rows_all
                        if row[4] == "active"
                    }
                    extraction_actual[dialogue.dialogue_id] = active_facts
                    expected_final = {
                        (item[2], item[3], item[4])
                        for item in final_active.get(dialogue.dialogue_id, [])
                    }
                    extraction_expected[dialogue.dialogue_id] = expected_final
                    forbidden_triples: set[FactKey] = set()
                    for label in labels_by_dialogue.get(dialogue.dialogue_id, []):
                        forbidden_triples.update(
                            (f.subject, f.predicate, f.object)
                            for f in label.forbidden_facts
                        )
                    false_memory_negative_cases += len(forbidden_triples)
                    false_memory_negative_cases += sum(
                        1
                        for label in labels_by_dialogue.get(dialogue.dialogue_id, [])
                        if not label.expected_facts
                    )
                    chitchat_turn_ids = {
                        turn_ids_by_index[label.turn_index]
                        for label in labels_by_dialogue.get(dialogue.dialogue_id, [])
                        if not label.expected_facts
                        and label.turn_index in turn_ids_by_index
                    }
                    false_memory_violations += compute_false_memory_violations(
                        fact_rows_all,
                        chitchat_turn_ids,
                        forbidden_triples,
                        active_facts,
                    )["total"]
                    dialogue_state = {
                        "dialogue_id": dialogue.dialogue_id,
                        "session_id": session_id,
                        "active_facts": [
                            list(triple) for triple in sorted(active_facts)
                        ],
                        "forbidden_facts": [
                            list(triple) for triple in sorted(forbidden_triples)
                        ],
                        "summary_versions": int(summary_agg[1] or 0),
                        "latest_summary_stale": bool(summary_agg[2] or False),
                        "reflection_versions": int(reflection_agg[1] or 0),
                        "latest_reflection_stale": bool(reflection_agg[2] or False),
                        "job_failures": job_failures[dialogue.dialogue_id],
                    }
                    dialogue_states[dialogue.dialogue_id] = dialogue_state

                    (
                        old_summary,
                        old_reflection,
                        _,
                    ) = await _load_stale_previous_versions(session_id)
                    persona = await prompt.load_persona()
                    persona_text = prompt.render_persona(persona)
                    recent_turns = [
                        f"user: {turn.user}\nassistant: {turn.assistant}"
                        for turn in dialogue.turns[-cfg.rewrite_context_turns :]
                    ]
                    for query in queries_by_dialogue.get(dialogue.dialogue_id, []):
                        rewritten: list[str] | None = None
                        if "time_expr_llm" in query.tags:
                            rewritten = await episodic.rewrite_queries(
                                query.query, recent_turns
                            )
                            eval_queries = rewritten or [query.query]
                        else:
                            eval_queries = [query.query]
                        time_range = parse_time_window(query.query, eval_now)
                        recalls = await episodic.retrieve(
                            eval_queries, time_range=time_range, cfg=cfg
                        )
                        ctx = await _load_prompt_context(session_id)
                        pr_normal = await prompt.build_prompt(
                            session_id,
                            0,
                            query.query,
                            recalls=recalls,
                            persona_text=persona_text,
                            now=eval_now,
                            cfg=cfg,
                        )
                        normal_system = pr_normal.messages[0]["content"]
                        expected_rendered = (
                            predicates.render_fact(
                                query.expected_fact.subject,
                                query.expected_fact.predicate,
                                query.expected_fact.object,
                            )
                            if query.expected_fact is not None
                            else None
                        )
                        profile_rank_normal = _profile_rank(
                            pr_normal.sections, expected_rendered
                        )
                        mode_payloads: dict[str, dict[str, Any]] = {}
                        for mode_name, facts_mode in (
                            ("full", "none"),
                            ("pinned_only", "pinned_only"),
                        ):
                            assembled_mode = _assemble_with_context(
                                ctx,
                                persona_text=persona_text,
                                query_text=query.query,
                                recalls=recalls,
                                cfg=cfg,
                                eval_now=eval_now,
                                facts_mode=facts_mode,
                            )
                            mode_payloads[mode_name] = {
                                "profile_rank": _profile_rank(
                                    assembled_mode.sections, expected_rendered
                                ),
                                "chunk_rank": _chunk_rank_recalls(
                                    recalls, query, turn_index_by_id
                                ),
                                "any_rank": _any_rank(recalls, query, turn_index_by_id),
                            }
                        query_result = {
                            "query_id": query.query_id,
                            "dialogue_id": query.dialogue_id,
                            "split": query.split,
                            "query": query.query,
                            "target_kind": query.target_kind,
                            "expected_turn_ids": list(query.expected_turn_ids),
                            "expected_fact": (
                                {
                                    "subject": query.expected_fact.subject,
                                    "predicate": query.expected_fact.predicate,
                                    "object": query.expected_fact.object,
                                }
                                if query.expected_fact is not None
                                else None
                            ),
                            "tags": list(query.tags),
                            "rewritten_queries": rewritten,
                            "queries": list(eval_queries),
                            "time_range": (
                                list(time_range) if time_range is not None else None
                            ),
                            "recalls": [
                                _serialize_recall(recall, turn_index_by_id)
                                for recall in recalls
                            ],
                            "chunk_rank": _chunk_rank_recalls(
                                recalls, query, turn_index_by_id
                            ),
                            "any_rank": _any_rank(recalls, query, turn_index_by_id),
                            "profile_rank": profile_rank_normal,
                            "profile_present": profile_rank_normal is not None,
                            "modes": {
                                "normal": {
                                    "profile_rank": profile_rank_normal,
                                    "profile_present": profile_rank_normal is not None,
                                    "chunk_rank": _chunk_rank_recalls(
                                        recalls, query, turn_index_by_id
                                    ),
                                    "any_rank": _any_rank(
                                        recalls, query, turn_index_by_id
                                    ),
                                },
                                **mode_payloads,
                            },
                        }
                        query_results.append(query_result)

                        # ---- dead-code 开/关对比（单个 query，逐机制） ----
                        qid = query.query_id
                        pk_baseline = tuple(
                            item["pk"]
                            for item in (
                                await episodic.debug_search(
                                    eval_queries, time_range=time_range, cfg=cfg
                                )
                            )["items"]
                            if item.get("selected")
                        )
                        floor_on = cfg.model_copy(
                            update={
                                "retrieve_cosine_floor": cfg.retrieve_cosine_floor
                                if cfg.retrieve_cosine_floor is not None
                                else TEMP_COSINE_FLOOR
                            }
                        )
                        floor_off = cfg.model_copy(
                            update={"retrieve_cosine_floor": None}
                        )
                        dead_code_enabled["cosine_floor"][
                            qid
                        ] = await _debug_selected_pks(
                            eval_queries, time_range, floor_on
                        )
                        dead_code_disabled["cosine_floor"][
                            qid
                        ] = await _debug_selected_pks(
                            eval_queries, time_range, floor_off
                        )
                        alpha_off = cfg.model_copy(update={"time_boost_alpha": 0.0})
                        dead_code_enabled["time_boost_alpha"][qid] = pk_baseline
                        dead_code_disabled["time_boost_alpha"][
                            qid
                        ] = await _debug_selected_pks(
                            eval_queries, time_range, alpha_off
                        )
                        with _patched_attr(episodic, "PATHS", ("dense", "sparse")):
                            dead_code_disabled["sparse_raw_path"][
                                qid
                            ] = await _debug_selected_pks(eval_queries, time_range, cfg)
                        dead_code_enabled["sparse_raw_path"][qid] = pk_baseline
                        quota_off = cfg.model_copy(
                            update={"retrieve_fact_candidates": cfg.retrieve_candidates}
                        )
                        dead_code_enabled["fact_quota"][qid] = pk_baseline
                        dead_code_disabled["fact_quota"][
                            qid
                        ] = await _debug_selected_pks(
                            eval_queries, time_range, quota_off
                        )
                        original_search = episodic._search_path

                        def _no_fact_search(
                            client,
                            search_cfg,
                            path,
                            data,
                            kind,
                            limit,
                            _original=original_search,
                        ):
                            if kind == "fact":
                                return []
                            return _original(
                                client, search_cfg, path, data, kind, limit
                            )

                        with _patched_attr(episodic, "_search_path", _no_fact_search):
                            dead_code_disabled["fact_index_stage"][
                                qid
                            ] = await _debug_selected_pks(eval_queries, time_range, cfg)
                        dead_code_enabled["fact_index_stage"][qid] = pk_baseline

                        dead_code_enabled["stale_annotation"][qid] = normal_system
                        stripped_recalls = [
                            replace(recall, annotation=None)
                            if recall.annotation
                            else recall
                            for recall in recalls
                        ]
                        assembled_no_annotation = _assemble_with_context(
                            ctx,
                            persona_text=persona_text,
                            query_text=query.query,
                            recalls=stripped_recalls,
                            cfg=cfg,
                            eval_now=eval_now,
                        )
                        dead_code_disabled["stale_annotation"][qid] = (
                            assembled_no_annotation.messages[0]["content"]
                        )

                        dead_code_enabled["summary_reextract"][qid] = normal_system
                        assembled_stale_summary = _assemble_with_context(
                            ctx,
                            persona_text=persona_text,
                            query_text=query.query,
                            recalls=recalls,
                            cfg=cfg,
                            eval_now=eval_now,
                            summary=(
                                old_summary if old_summary is not None else ctx.summary
                            ),
                            reflection=(
                                old_reflection
                                if old_reflection is not None
                                else ctx.reflection
                            ),
                        )
                        dead_code_disabled["summary_reextract"][qid] = (
                            assembled_stale_summary.messages[0]["content"]
                        )
                finally:
                    residue = await cleanup_eval_session(cfg, session_id)
                    cleanup_residues[dialogue.dialogue_id] = residue
                    if any(residue.values()):
                        raise RuntimeError(
                            f"eval session {session_id} 清理不完整：{residue}"
                        )

            vocab_enabled, vocab_disabled = _vocab_probe(profile)
            for key, output in vocab_enabled.items():
                dead_code_enabled["vocab_interception"][f"probe:{key}"] = output
            for key, output in vocab_disabled.items():
                dead_code_disabled["vocab_interception"][f"probe:{key}"] = output

        # ---------- 聚合指标 ----------
        extraction_metrics = compute_extraction_metrics(
            extraction_expected, extraction_actual
        )
        fact_query_results = [
            item for item in query_results if item["target_kind"] == "fact"
        ]
        chunk_query_results = [
            item for item in query_results if item["target_kind"] == "chunk"
        ]
        profile_path = compute_retrieval_metrics(
            [item["modes"]["normal"]["profile_rank"] for item in fact_query_results]
        )
        chunk_path = compute_retrieval_metrics(
            [item["modes"]["normal"]["chunk_rank"] for item in chunk_query_results]
        )
        profile_presence_rate = _rate(
            sum(
                1
                for item in fact_query_results
                if item["modes"]["normal"]["profile_present"]
            ),
            len(fact_query_results),
        )
        modes_report: dict[str, Any] = {}
        for mode_name in ("full", "pinned_only"):
            acceptance: dict[str, list[dict[str, Any]]] = {}
            for label, ids in (
                ("验收1", ACCEPTANCE_1_QUERY_IDS),
                ("验收3", ACCEPTANCE_3_QUERY_IDS),
            ):
                entries = []
                for item in query_results:
                    if item["query_id"] not in ids:
                        continue
                    rank = item["modes"][mode_name]["any_rank"]
                    entries.append(
                        {
                            "query_id": item["query_id"],
                            "query": item["query"],
                            "rank": rank,
                            "hit@1": rank == 1,
                            "hit@k": rank is not None and rank <= 5,
                        }
                    )
                acceptance[label] = entries
            modes_report[mode_name] = {
                "retrieval_any": compute_retrieval_metrics(
                    [item["modes"][mode_name]["any_rank"] for item in query_results]
                ),
                "chunk_path": compute_retrieval_metrics(
                    [
                        item["modes"][mode_name]["chunk_rank"]
                        for item in chunk_query_results
                    ]
                ),
                "profile_path": compute_retrieval_metrics(
                    [
                        item["modes"][mode_name]["profile_rank"]
                        for item in fact_query_results
                    ]
                ),
                "acceptance": acceptance,
            }

        selected_recalls = [
            recall for item in query_results for recall in item["recalls"]
        ]
        dense_miss = sum(
            1 for recall in selected_recalls if recall.get("dense_cosine") is None
        )
        v40 = compute_false_memory_rate(dense_miss, len(selected_recalls))
        v42 = compute_v42_parse_hit_rate(query_labels, eval_now, split=split)
        regressions = evaluate_regression_assertions(query_results, dialogue_states)
        mechanism_reports = {
            name: dead_code_report(
                name,
                dead_code_enabled[name],
                dead_code_disabled[name],
                scope="probe_candidates"
                if name == "vocab_interception"
                else f"{split}_queries",
            )
            for name in DEAD_CODE_MECHANISMS
        }
        dead_code = {
            "mechanisms": mechanism_reports,
            "passed": all(
                payload["ratio"] > 0 for payload in mechanism_reports.values()
            ),
        }
        # persona / 非 eval 数据未被触碰断言
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT name, personality, style, relationship, deep_thinking "
                "FROM persona WHERE id = 1"
            )
            row = await cur.fetchone()
            persona_after = tuple(row) if row is not None else None
        persona_unchanged = persona_after == persona_before
        residual_clean = all(
            not any(residue.values()) for residue in cleanup_residues.values()
        )
        job_failure_count = sum(
            len(state.get("job_failures", [])) for state in dialogue_states.values()
        )
        passed = True
        if split == "dev":
            passed = (
                all(payload["passed"] for payload in regressions.values())
                and dead_code["passed"]
                and residual_clean
                and persona_unchanged
                and job_failure_count == 0
            )
        result: dict[str, Any] = {
            "run_id": run_id,
            "split": split,
            "requested_no_profile_injection": no_profile_injection,
            "evaluated_at": eval_now.isoformat(),
            "config": {
                "retrieve_cosine_floor": cfg.retrieve_cosine_floor,
                "temp_cosine_floor": TEMP_COSINE_FLOOR,
                "time_boost_alpha": cfg.time_boost_alpha,
                "retrieve_top_k": cfg.retrieve_top_k,
                "retrieve_candidates": cfg.retrieve_candidates,
                "retrieve_fact_candidates": cfg.retrieve_fact_candidates,
                "w_vec": cfg.w_vec,
                "w_bm25": cfg.w_bm25,
                "w_bm25_raw": cfg.w_bm25_raw,
                "rrf_k": cfg.rrf_k,
            },
            "metrics": {
                "extraction": extraction_metrics,
                "false_memory": compute_false_memory_rate(
                    false_memory_violations, false_memory_negative_cases
                ),
                "profile_path": profile_path,
                "profile_presence_rate": profile_presence_rate,
                "chunk_path": chunk_path,
                "modes": modes_report,
                "regressions": regressions,
                "v40_dense_miss": {
                    **v40,
                    "dense_miss": dense_miss,
                    "n": len(selected_recalls),
                },
                "v42_time_parse": v42,
                "dead_code": dead_code,
            },
            "dialogues": list(dialogue_states.values()),
            "queries": query_results,
            "cleanup": cleanup_residues,
            "persona_unchanged": persona_unchanged,
            "job_failure_count": job_failure_count,
            "passed": passed,
        }
        EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        raw_path = EVAL_RESULTS_DIR / f"{run_id}-{split}.json"
        raw_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        result["raw_results_path"] = str(raw_path.relative_to(REPO_ROOT)).replace(
            "\\", "/"
        )
        # raw json 也带上相对路径便于复现（重写一次）
        raw_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result
    finally:
        set_shared_clients(None)
        await close_app_clients(clients)
        await close_pool()


def _read_env_field(path: Path, field: str) -> str | None:
    if not path.exists():
        return None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip() == field:
            return value.strip()
    return None


def _update_env_field(path: Path, field: str, value: str) -> tuple[str | None, bool]:
    if not path.exists():
        return None, False
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    pattern = re.compile(rf"^{re.escape(field)}=(.*)$")
    old_value: str | None = None
    replaced = False
    new_lines: list[str] = []
    for raw_line in lines:
        stripped = raw_line.rstrip("\r\n")
        ending = raw_line[len(stripped) :]
        match = pattern.match(stripped)
        if match:
            old_value = match.group(1).strip()
            new_lines.append(f"{field}={value}{ending or '\n'}")
            replaced = True
        else:
            new_lines.append(raw_line)
    if not replaced:
        if new_lines and not new_lines[-1].endswith(("\n", "\r")):
            new_lines.append("\n")
        new_lines.append(f"{field}={value}\n")
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("".join(new_lines))
    return old_value, True


async def export_cosine_distribution(split: str = "dev") -> dict[str, Any]:
    """V72/S7：只在 dev 上采集候选 dense 余弦分布与标定所需候选池（真库/真 LLM）。"""
    if split != "dev":
        raise ValueError("S7/参数标定只允许 dev，禁止使用 held-out 调参")
    from app import prompt
    from app.clients import close_app_clients, make_app_clients, set_shared_clients
    from app.config import get_settings
    from app.db import close_pool, connection
    from app.memory import episodic

    cfg = get_settings()
    corpus = load_corpus()
    fact_labels = load_fact_labels()
    query_labels = load_query_labels()
    eval_now = datetime.now().astimezone()
    run_id = eval_now.strftime("%Y%m%d-%H%M%S")
    labels_by_dialogue: dict[str, list[FactLabel]] = defaultdict(list)
    for label in fact_labels:
        labels_by_dialogue[label.dialogue_id].append(label)
    queries_by_dialogue: dict[str, list[QueryLabel]] = defaultdict(list)
    for query in query_labels:
        if query.split == split:
            queries_by_dialogue[query.dialogue_id].append(query)
    selected_dialogues = [d for d in corpus if d.split == split]

    clients = make_app_clients(cfg)
    set_shared_clients(clients)
    embedding_cache: dict[str, list[float]] = {}
    cfg_pool = cfg.model_copy(
        update={"retrieve_cosine_floor": None, "time_boost_alpha": 0.0}
    )
    prepared = await _prepare_eval_state(cfg)
    persona_before = prepared["persona_snapshot"]
    relevant_scores: list[float] = []
    irrelevant_scores: list[float] = []
    dense_miss = {"total": 0, "relevant": 0, "irrelevant": 0}
    query_contexts: dict[str, dict[str, Any]] = {}
    dialogue_states: dict[str, dict[str, Any]] = {}
    cleanup_residues: dict[str, dict[str, int]] = {}
    job_failures_all: list[dict[str, Any]] = []
    try:
        with _cached_episodic_embeddings(embedding_cache):
            for dialogue in selected_dialogues:
                session_id = await _create_eval_session(
                    f"{EVAL_TITLE_PREFIX}:{dialogue.dialogue_id}:{run_id}"
                )
                try:
                    turn_ids_by_index, job_failures = await _seed_dialogue_turns(
                        session_id, dialogue, eval_now
                    )
                    job_failures_all.extend(job_failures)
                    turn_index_by_id = {
                        turn_id: turn_index
                        for turn_index, turn_id in turn_ids_by_index.items()
                    }
                    async with connection() as conn, conn.cursor() as cur:
                        await cur.execute(
                            "SELECT id, subject, predicate, object, status, "
                            "evidence_turn_id FROM facts ORDER BY id"
                        )
                        fact_rows_all = await cur.fetchall()
                        await cur.execute(
                            "SELECT max(version), "
                            "bool_or(stale) FILTER (WHERE version = "
                            "(SELECT max(version) FROM summaries s2 "
                            "WHERE s2.session_id = s.session_id)) "
                            "FROM summaries s WHERE session_id = %s",
                            (session_id,),
                        )
                        summary_agg = await cur.fetchone()
                        await cur.execute(
                            "SELECT max(version), "
                            "bool_or(stale) FILTER (WHERE version = "
                            "(SELECT max(version) FROM reflections r2 "
                            "WHERE r2.session_id = r.session_id)) "
                            "FROM reflections r WHERE session_id = %s",
                            (session_id,),
                        )
                        reflection_agg = await cur.fetchone()
                    active_facts = {
                        (row[1], row[2], row[3])
                        for row in fact_rows_all
                        if row[4] == "active"
                    }
                    forbidden_triples = {
                        (f.subject, f.predicate, f.object)
                        for label in labels_by_dialogue.get(dialogue.dialogue_id, [])
                        for f in label.forbidden_facts
                    }
                    dialogue_states[dialogue.dialogue_id] = {
                        "dialogue_id": dialogue.dialogue_id,
                        "session_id": session_id,
                        "active_facts": [list(t) for t in sorted(active_facts)],
                        "forbidden_facts": [list(t) for t in sorted(forbidden_triples)],
                        "summary_versions": int(summary_agg[0] or 0),
                        "latest_summary_stale": bool(summary_agg[1] or False),
                        "reflection_versions": int(reflection_agg[0] or 0),
                        "latest_reflection_stale": bool(reflection_agg[1] or False),
                        "job_failures": job_failures,
                    }
                    persona = await prompt.load_persona()
                    persona_text = prompt.render_persona(persona)
                    recent_turns = [
                        f"user: {turn.user}\nassistant: {turn.assistant}"
                        for turn in dialogue.turns[-cfg.rewrite_context_turns :]
                    ]
                    for query in queries_by_dialogue.get(dialogue.dialogue_id, []):
                        rewritten: list[str] | None = None
                        if "time_expr_llm" in query.tags:
                            rewritten = await episodic.rewrite_queries(
                                query.query, recent_turns
                            )
                            eval_queries = rewritten or [query.query]
                        else:
                            eval_queries = [query.query]
                        time_range = parse_time_window(query.query, eval_now)
                        debug = await episodic.debug_search(
                            eval_queries, time_range=time_range, cfg=cfg_pool
                        )
                        candidates: list[dict[str, Any]] = []
                        for raw_item in debug["items"]:
                            item = dict(raw_item)
                            item.pop("selected", None)
                            item["turn_index"] = turn_index_by_id.get(
                                int(item["turn_id"])
                            )
                            candidates.append(item)
                        expected_turns = set(query.expected_turn_ids)
                        expected_fact = (
                            {
                                "subject": query.expected_fact.subject,
                                "predicate": query.expected_fact.predicate,
                                "object": query.expected_fact.object,
                            }
                            if query.expected_fact is not None
                            else None
                        )
                        expected_rendered = (
                            predicates.render_fact(
                                expected_fact["subject"],
                                expected_fact["predicate"],
                                expected_fact["object"],
                            )
                            if expected_fact
                            else None
                        )
                        for candidate in candidates:
                            relevant = bool(
                                (
                                    candidate.get("kind") == "chunk"
                                    and candidate.get("turn_index") in expected_turns
                                )
                                or (
                                    candidate.get("kind") == "fact"
                                    and expected_rendered is not None
                                    and candidate.get("text") == expected_rendered
                                )
                            )
                            dense_cosine = candidate.get("dense_cosine")
                            if dense_cosine is None:
                                dense_miss["total"] += 1
                                dense_miss[
                                    "relevant" if relevant else "irrelevant"
                                ] += 1
                            elif relevant:
                                relevant_scores.append(float(dense_cosine))
                            else:
                                irrelevant_scores.append(float(dense_cosine))
                        pr_empty = await prompt.build_prompt(
                            session_id,
                            0,
                            query.query,
                            recalls=[],
                            persona_text=persona_text,
                            now=eval_now,
                            cfg=cfg,
                        )
                        profile_rank = _profile_rank(
                            pr_empty.sections, expected_rendered
                        )
                        query_contexts[query.query_id] = {
                            "query_id": query.query_id,
                            "dialogue_id": query.dialogue_id,
                            "split": query.split,
                            "query": query.query,
                            "target_kind": query.target_kind,
                            "expected_turn_ids": list(query.expected_turn_ids),
                            "expected_fact": expected_fact,
                            "tags": list(query.tags),
                            "time_range": (
                                list(time_range) if time_range is not None else None
                            ),
                            "profile_rank": profile_rank,
                            "profile_present": profile_rank is not None,
                            "candidates": candidates,
                        }
                finally:
                    residue = await cleanup_eval_session(cfg, session_id)
                    cleanup_residues[dialogue.dialogue_id] = residue
                    if any(residue.values()):
                        raise RuntimeError(
                            f"calibration session {session_id} 清理不完整：{residue}"
                        )
        async with connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT name, personality, style, relationship, deep_thinking "
                "FROM persona WHERE id = 1"
            )
            row = await cur.fetchone()
            persona_after = tuple(row) if row is not None else None
        return {
            "run_id": run_id,
            "split": split,
            "eval_now": eval_now.isoformat(),
            "relevant_scores": relevant_scores,
            "irrelevant_scores": irrelevant_scores,
            "relevant_stats": distribution_stats(relevant_scores),
            "irrelevant_stats": distribution_stats(irrelevant_scores),
            "dense_miss": dense_miss,
            "query_contexts": query_contexts,
            "dialogue_states": dialogue_states,
            "cleanup": cleanup_residues,
            "persona_unchanged": persona_after == persona_before,
            "job_failure_count": len(job_failures_all),
            "cfg_snapshot": {
                "retrieve_cosine_floor": cfg.retrieve_cosine_floor,
                "time_boost_alpha": cfg.time_boost_alpha,
                "retrieve_top_k": cfg.retrieve_top_k,
                "retrieve_candidates": cfg.retrieve_candidates,
                "retrieve_fact_candidates": cfg.retrieve_fact_candidates,
                "w_vec": cfg.w_vec,
                "w_bm25": cfg.w_bm25,
                "w_bm25_raw": cfg.w_bm25_raw,
                "rrf_k": cfg.rrf_k,
            },
        }
    finally:
        set_shared_clients(None)
        await close_app_clients(clients)
        await close_pool()


async def calibrate_parameters(split: str = "dev") -> dict[str, Any]:
    """T6.3：S7 分布 → floor/α 选择 → 回归与死代码复核 → 写 .env/.env.example。"""
    if split != "dev":
        raise ValueError("参数标定只允许 dev，禁止使用 held-out 调参")
    data = await export_cosine_distribution(split)
    relevant = data["relevant_scores"]
    irrelevant = data["irrelevant_scores"]
    candidates = cosine_floor_candidates(relevant, irrelevant)
    cfg_snapshot = data["cfg_snapshot"]
    top_k = int(cfg_snapshot["retrieve_top_k"])
    old_floor = cfg_snapshot["retrieve_cosine_floor"]
    old_alpha = float(cfg_snapshot["time_boost_alpha"])
    contexts: dict[str, dict[str, Any]] = data["query_contexts"]
    states: dict[str, dict[str, Any]] = data["dialogue_states"]

    def results_for(
        floor_value: float | None, alpha_value: float
    ) -> list[dict[str, Any]]:
        return [
            recompute_query_result(
                context, floor=floor_value, alpha=alpha_value, top_k=top_k
            )
            for context in contexts.values()
        ]

    def pk_outputs(
        floor_value: float | None, alpha_value: float
    ) -> dict[str, tuple[int, ...]]:
        outputs: dict[str, tuple[int, ...]] = {}
        for query_id, context in contexts.items():
            result = recompute_query_result(
                context, floor=floor_value, alpha=alpha_value, top_k=top_k
            )
            outputs[query_id] = tuple(int(recall["pk"]) for recall in result["recalls"])
        return outputs

    alpha_grid = (0.3, 0.4, 0.5)

    def evaluate_threshold(floor_value: float) -> dict[str, Any]:
        alpha_results_t: dict[float, dict[str, Any]] = {}
        for alpha_candidate in alpha_grid:
            grid_results = results_for(floor_value, alpha_candidate)
            time_results = [
                item for item in grid_results if "time_expr" in item["tags"]
            ]
            time_metrics = compute_retrieval_metrics(
                [item["any_rank"] for item in time_results]
            )
            alpha_results_t[alpha_candidate] = {
                "time_hit_at_1": time_metrics["hit@1"],
                "time_hit_at_k": time_metrics["hit@k"],
                "time_query_count": time_metrics["n"],
                "time_chat_regression_pass": _time_chat_regression_pass(grid_results),
            }
        try:
            alpha_t = choose_alpha(alpha_results_t)
        except ValueError:
            return {
                "feasible": False,
                "reasons": ["no_alpha_satisfies_time_chat_regression"],
            }
        calibrated_results_t = results_for(floor_value, alpha_t)
        regressions_t = evaluate_regression_assertions(calibrated_results_t, states)
        failed_tags = [
            tag for tag, payload in regressions_t.items() if not payload["passed"]
        ]
        floor_pks = pk_outputs(floor_value, alpha_t)
        floor_ratio = dead_code_diff_ratio(floor_pks, pk_outputs(None, alpha_t))
        alpha_ratio = dead_code_diff_ratio(floor_pks, pk_outputs(floor_value, 0.0))
        reasons: list[str] = []
        if failed_tags:
            reasons.append("failed_regressions:" + ",".join(failed_tags))
        if floor_ratio <= 0:
            reasons.append("floor_diff_ratio_zero")
        if alpha_ratio <= 0:
            reasons.append("alpha_diff_ratio_zero")
        return {
            "feasible": not reasons,
            "reasons": reasons,
            "alpha": alpha_t,
            "alpha_results": alpha_results_t,
            "results": calibrated_results_t,
            "regressions": regressions_t,
            "floor_diff_ratio": floor_ratio,
            "alpha_diff_ratio": alpha_ratio,
            "pks": floor_pks,
        }

    selected: dict[str, Any] | None = None
    selected_floor: float | None = None
    selected_balanced: float | None = None
    infeasible_highlights: list[dict[str, Any]] = []
    infeasible_total = 0
    for candidate_floor, balanced in candidates:
        evaluation = evaluate_threshold(candidate_floor)
        if evaluation["feasible"]:
            selected = evaluation
            selected_floor = candidate_floor
            selected_balanced = balanced
            break
        infeasible_total += 1
        if len(infeasible_highlights) < 8:
            infeasible_highlights.append(
                {
                    "floor": candidate_floor,
                    "balanced_accuracy": round(balanced, 4),
                    "reasons": evaluation["reasons"],
                }
            )
    if selected is None:
        floor: float | None = None
        alpha: float | None = None
        alpha_results: dict[float, dict[str, Any]] = {}
        calibrated_results: list[dict[str, Any]] = []
        regressions: dict[str, dict[str, Any]] = {}
        floor_diff_ratio = 0.0
        alpha_diff_ratio = 0.0
        before_after_ratio = 0.0
    else:
        floor = selected_floor
        alpha = selected["alpha"]
        alpha_results = selected["alpha_results"]
        calibrated_results = selected["results"]
        regressions = selected["regressions"]
        floor_diff_ratio = selected["floor_diff_ratio"]
        alpha_diff_ratio = selected["alpha_diff_ratio"]
        calibrated_pks = selected["pks"]
        before_after_ratio = dead_code_diff_ratio(
            pk_outputs(old_floor, old_alpha), calibrated_pks
        )
    selected_recalls = [
        recall for item in calibrated_results for recall in item["recalls"]
    ]
    dense_miss_selected = sum(
        1 for recall in selected_recalls if recall.get("dense_cosine") is None
    )
    v40 = {
        "dense_miss": dense_miss_selected,
        "n": len(selected_recalls),
        "rate": _rate(dense_miss_selected, len(selected_recalls)),
    }
    eval_now = datetime.fromisoformat(data["eval_now"])
    query_labels = load_query_labels()
    v42 = compute_v42_parse_hit_rate(query_labels, eval_now, split=split)
    v43: list[dict[str, Any]] = []
    for item in calibrated_results:
        if "identifier_sparse_raw" not in item["tags"]:
            continue
        expected_turns = set(item["expected_turn_ids"])
        target_recall = next(
            (
                recall
                for recall in item["recalls"]
                if recall.get("kind") == "chunk"
                and recall.get("turn_index") in expected_turns
            ),
            None,
        )
        dense_hit = bool(
            target_recall is not None
            and (
                target_recall.get("dense_cosine") is not None
                or "dense" in (target_recall.get("paths") or [])
            )
        )
        v43.append(
            {
                "query_id": item["query_id"],
                "query": item["query"],
                "chunk_rank": item["chunk_rank"],
                "dense_hit": dense_hit,
                "requirement": "hit@1" if "sku" in item["query"].lower() else "hit@5",
            }
        )
    cleanup_ok = all(not any(residue.values()) for residue in data["cleanup"].values())
    red_lines_ok = (
        selected is not None
        and all(payload["passed"] for payload in regressions.values())
        and floor_diff_ratio > 0
        and alpha_diff_ratio > 0
        and cleanup_ok
        and data["persona_unchanged"]
        and data["job_failure_count"] == 0
    )
    env_info: dict[str, Any] = {}
    if red_lines_ok:
        assert floor is not None and alpha is not None
        env_path = REPO_ROOT / ".env"
        example_path = REPO_ROOT / ".env.example"
        floor_text = f"{floor:.2f}"
        alpha_text = f"{alpha:.1f}"
        env_floor_old, _ = _update_env_field(
            env_path, "RETRIEVE_COSINE_FLOOR", floor_text
        )
        env_alpha_old, _ = _update_env_field(env_path, "TIME_BOOST_ALPHA", alpha_text)
        example_floor_old, _ = _update_env_field(
            example_path, "RETRIEVE_COSINE_FLOOR", floor_text
        )
        example_alpha_old, _ = _update_env_field(
            example_path, "TIME_BOOST_ALPHA", alpha_text
        )
        env_info = {
            "fields": {
                "RETRIEVE_COSINE_FLOOR": {
                    "value": floor_text,
                    "env_old": env_floor_old,
                    "env_example_old": example_floor_old,
                },
                "TIME_BOOST_ALPHA": {
                    "value": alpha_text,
                    "env_old": env_alpha_old,
                    "env_example_old": example_alpha_old,
                },
            },
            "consistent": (
                _read_env_field(env_path, "RETRIEVE_COSINE_FLOOR") == floor_text
                and _read_env_field(example_path, "RETRIEVE_COSINE_FLOOR") == floor_text
                and _read_env_field(env_path, "TIME_BOOST_ALPHA") == alpha_text
                and _read_env_field(example_path, "TIME_BOOST_ALPHA") == alpha_text
            ),
        }
    result: dict[str, Any] = {
        "run_id": data["run_id"],
        "split": split,
        "evaluated_at": eval_now.isoformat(),
        "status": "ok" if red_lines_ok else "conflict",
        "cosine_distribution": {
            "relevant": data["relevant_stats"],
            "irrelevant": data["irrelevant_stats"],
            "dense_miss": data["dense_miss"],
        },
        "cosine_floor": floor,
        "alpha": alpha,
        "selection_rule": (
            "可行性约束下最大化 balanced accuracy（7 回归+V43 PASS 且 floor/alpha "
            "开/关差异比例 > 0；并列取更高阈值）"
        ),
        "floor_balanced_accuracy": selected_balanced,
        "floor_candidates_total": len(candidates),
        "floor_candidates_infeasible": infeasible_total,
        "infeasible_highlights": infeasible_highlights,
        "alpha_grid": {
            str(candidate): payload for candidate, payload in alpha_results.items()
        },
        "alpha_old": old_alpha,
        "floor_old": old_floor,
        "regressions": regressions,
        "floor_diff_ratio": floor_diff_ratio,
        "alpha_diff_ratio": alpha_diff_ratio,
        "before_after_topk_change_ratio": before_after_ratio,
        "v40_dense_miss": v40,
        "v42_time_parse": v42,
        "v43_identifier": v43,
        "cleanup": data["cleanup"],
        "persona_unchanged": data["persona_unchanged"],
        "job_failure_count": data["job_failure_count"],
        "env": env_info,
        "query_count": len(contexts),
    }
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_rel = f"data/eval/{result['run_id']}-calibrate-{split}.json"
    result["raw_results_path"] = raw_rel
    (REPO_ROOT / raw_rel).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def format_calibration_report(result: dict[str, Any]) -> str:
    dist = result["cosine_distribution"]
    relevant = dist["relevant"]
    irrelevant = dist["irrelevant"]
    overlap = (
        relevant["n"] > 0
        and irrelevant["n"] > 0
        and irrelevant["max"] >= relevant["min"]
    )
    floor_selected = result.get("cosine_floor")
    if floor_selected is None:
        floor_line = "COSINE_FLOOR：无满足约束的可行阈值（status=conflict）"
    else:
        floor_line = (
            f"COSINE_FLOOR 选定：{floor_selected:.2f}"
            f"（旧值={result.get('floor_old')}；"
            f"balanced_accuracy={result.get('floor_balanced_accuracy')}）；"
            f"规则={result.get('selection_rule')}；"
            f"候选总数={result.get('floor_candidates_total')}，"
            f"被约束否决的高阈值数={result.get('floor_candidates_infeasible')}"
        )
    lines = [
        f"=== T6.3 参数标定（split={result['split']}, run_id={result['run_id']}）===",
        "S7 dense 余弦分布（dev 候选，dense=miss 不入分布）：",
        (
            f"  相关：n={relevant['n']} min={relevant['min']} "
            f"median={relevant['median']} max={relevant['max']}"
        ),
        (
            f"  不相关：n={irrelevant['n']} min={irrelevant['min']} "
            f"median={irrelevant['median']} max={irrelevant['max']}"
        ),
        (
            f"  分界候选区：min_相关={relevant['min']} / max_不相关={irrelevant['max']}；"
            f"两类重叠={overlap}；dense_miss={dist['dense_miss']}"
        ),
        floor_line,
    ]
    for item in result.get("infeasible_highlights", [])[:5]:
        lines.append(
            f"  否决 floor={item['floor']:.2f}（balanced={item['balanced_accuracy']}）："
            f"{','.join(item['reasons'])}"
        )
    lines.append("TIME_BOOST_ALPHA 网格：")
    for alpha_text, payload in result["alpha_grid"].items():
        lines.append(
            f"  alpha={alpha_text}：time hit@1={payload['time_hit_at_1']:.3f} "
            f"hit@k(5)={payload['time_hit_at_k']:.3f} "
            f"（n={payload['time_query_count']}）；"
            f"time_chat_regression_pass={payload['time_chat_regression_pass']}"
        )
    lines.append(
        f"TIME_BOOST_ALPHA 选定：{result['alpha']}（旧值={result['alpha_old']}）"
    )
    lines.append("7 条回归断言（标定参数下）：")
    for tag, payload in result["regressions"].items():
        status = "PASS" if payload["passed"] else "FAIL"
        lines.append(f"  [{status}] {tag}（n={payload['n']}）")
    lines.append(
        f"死代码断言：floor 开/关差异比例={result['floor_diff_ratio']:.3f}；"
        f"alpha 开/关差异比例={result['alpha_diff_ratio']:.3f}"
    )
    lines.append(
        f"标定前后 top-k 变化比例={result['before_after_topk_change_ratio']:.3f}"
    )
    v40 = result["v40_dense_miss"]
    lines.append(
        f"V40 标定后 dense=miss 进入 top-5 占比：{v40['rate']:.3f}"
        f"（{v40['dense_miss']}/{v40['n']}）"
    )
    v42 = result["v42_time_parse"]
    lines.append(
        f"V42 时间表达式解析命中率：{v42['rate']:.3f}（{v42['rule_hits']}/{v42['n']}）"
    )
    lines.append("V43 订单号/标识符查询：")
    for item in result["v43_identifier"]:
        lines.append(
            f"  {item['query_id']} {item['query']!r}：chunk_rank={item['chunk_rank']} "
            f"requirement={item['requirement']} dense_hit={item['dense_hit']}"
        )
    cleanup_total = sum(
        value for residue in result["cleanup"].values() for value in residue.values()
    )
    lines.append(
        f"清理残留判定={cleanup_total}；persona_unchanged={result['persona_unchanged']}；"
        f"job_failure_count={result['job_failure_count']}"
    )
    if result["env"]:
        fields = result["env"]["fields"]
        lines.append(
            "配置写回：.env / .env.example 字段一致="
            f"{result['env']['consistent']}；"
            + "，".join(
                f"{field}={payload['value']}（env旧={payload['env_old']!r}, "
                f"example旧={payload['env_example_old']!r}）"
                for field, payload in fields.items()
            )
        )
    else:
        lines.append("配置未写回（红线未通过，按 V72 停下登记）")
    lines.append(f"status={result['status']}；raw={result['raw_results_path']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="eval 语料校验、记忆质量评测与参数标定（T6.1/T6.2/T6.3）"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="加载 eval/corpus 与 eval/labels 并校验 schema、覆盖与统计",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="真库/真 Milvus/真 LLM 跑评测并输出指标、回归断言与死代码对比",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="T6.3：dev 上导出 S7 余弦分布、标定 COSINE_FLOOR 与 TIME_BOOST_ALPHA 并写回配置",
    )
    parser.add_argument(
        "--split",
        choices=sorted(SPLITS),
        default="dev",
        help="评测切分（默认 dev；held-out 只报数不调参）",
    )
    parser.add_argument(
        "--no-profile-injection",
        choices=("full", "pinned-only"),
        default=None,
        help="指定时强调展示该 no-profile-injection 档结果（默认三档都计算并打印）",
    )
    args = parser.parse_args(argv)
    if not args.validate and not args.run and not args.calibrate:
        parser.print_help()
        return 2
    if args.calibrate and args.run:
        parser.error("--calibrate 与 --run 请分开执行（校准写回配置后再用 --run 复跑）")
    exit_code = 0
    if args.validate:
        try:
            corpus = load_corpus()
            fact_labels = load_fact_labels()
            query_labels = load_query_labels()
        except DatasetError as exc:
            print(f"加载失败：{exc}")
            exit_code = 1
        else:
            errors = validate_dataset(corpus, fact_labels, query_labels)
            stats = dataset_stats(corpus, fact_labels, query_labels)
            print(format_report(stats, errors))
            if errors:
                exit_code = 1
    if args.calibrate and exit_code == 0:
        import asyncio

        from app.event_loop import use_selector_event_loop

        use_selector_event_loop()
        try:
            calibration = asyncio.run(calibrate_parameters(args.split))
        except Exception as exc:  # noqa: BLE001 - CLI 友好退出
            print(f"标定失败：{type(exc).__name__}: {exc}")
            return 1
        print(format_calibration_report(calibration))
        return 0 if calibration["status"] == "ok" else 1
    if args.run and exit_code == 0:
        import asyncio

        from app.event_loop import use_selector_event_loop

        use_selector_event_loop()
        try:
            result = asyncio.run(
                run_eval(
                    args.split,
                    no_profile_injection=args.no_profile_injection,
                )
            )
        except Exception as exc:  # noqa: BLE001 - CLI 友好退出
            print(f"评测失败：{type(exc).__name__}: {exc}")
            return 1
        print(format_run_report(result))
        if not result["passed"]:
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
