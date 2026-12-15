"""受控词表 + subject 注册表 + 确定性归一化（方案 §5.2、风险 14、§C V1/V2）。

- predicate 词表：`cardinality` / `pinned` / `priority`，外加 `display_name`（V1：fact 渲染文本要中文名）
- subject 注册表：canonical + alias → canonical；表外一律返回 `None` 并记 `unknown_subject`
- object 归一化：NFKC（全半角统一）→ trim → 大小写折叠 → 显式别名表
- 显式别名表放**代码常量**（V2）：表小、很少变、改动进 git 可见；将来要非开发人员维护再迁 PG 表
"""

from __future__ import annotations

import logging
import unicodedata
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)


# predicate 谓语 一个完整的句子由主语 (Subject)和谓语 (Predicate)两大部分构成
# 主语是句子谈论的对象 而谓语则是关于这个对象所说的一切
@dataclass(frozen=True)
class Predicate:
    name: str
    display_name: str
    cardinality: Literal["single", "multi"]
    # 基数 一个 subject在这个predicate下能有几个 object
    pinned: bool
    # pinned 用方案给的权重（姓名 100 / 生日 95 / 过敏 95）；非 pinned 用档位 3=高 2=中 1=低。
    # 注入排序按 (pinned DESC, priority DESC, last_confirmed_at DESC)。
    priority: int
    # 优先级数字 注入排序的权重 数字越大越优先


# §5.2：single = 姓名 / 生日 / 职业 / 城市；multi = 喜欢 / 讨厌 / 家人 / 过敏
PREDICATES: dict[str, Predicate] = {
    predicate.name: predicate
    for predicate in (
        Predicate("name", "姓名", "single", True, 100),
        Predicate("birthday", "生日", "single", True, 95),
        Predicate("allergy", "过敏", "multi", True, 95),
        Predicate("occupation", "职业", "single", False, 3),
        Predicate("city", "城市", "single", False, 3),
        Predicate("family", "家人", "multi", False, 3),
        Predicate("likes", "喜欢", "multi", False, 2),
        Predicate("dislikes", "讨厌", "multi", False, 2),
    )
}

_PREDICATE_BY_DISPLAY: dict[str, Predicate] = {
    predicate.display_name: predicate for predicate in PREDICATES.values()
}

# canonical subject → 中文名
SUBJECTS: dict[str, str] = {
    "user": "用户",
    "user.sister": "用户的妹妹",
    "user.mother": "用户的妈妈",
}

# 归一化后的别名 → canonical（风险 14：人工扩表，不许自造）
SUBJECT_ALIASES: dict[str, str] = {
    "我": "user",
    "用户": "user",
    "本人": "user",
    "妹妹": "user.sister",
    "我妹妹": "user.sister",
    "小妹": "user.sister",
    "妈妈": "user.mother",
    "我妈": "user.mother",
    "母亲": "user.mother",
}

FRIEND_SUBJECT_PREFIX = "user.friend."
# 最长前缀优先；名字段为空则不认
FRIEND_PREFIXES: tuple[str, ...] = ("我的朋友", "我朋友", "朋友")

# object 显式别名表：键是归一化后的写法，值是 canonical。默认为空，按需人工扩表。
OBJECT_ALIASES: dict[str, str] = {}


def _normalize(value: str) -> str:
    """确定性归一化：NFKC（全半角统一，含全角空格）→ trim → 大小写折叠。"""
    return unicodedata.normalize("NFKC", value).strip().casefold()


def get_predicate(name: str) -> Predicate | None:
    """按 canonical name 或 display_name 取谓词；表外返回 `None` 并记 `unknown_predicate`。"""
    key = _normalize(name)
    predicate = PREDICATES.get(key) or _PREDICATE_BY_DISPLAY.get(key)
    if predicate is None:
        logger.warning("unknown_predicate: %s", name)
    return predicate


def canonical_subject(alias: str) -> str | None:
    """alias → canonical subject；表外返回 `None` 并记 `unknown_subject`。"""
    key = _normalize(alias)
    canonical = SUBJECT_ALIASES.get(key)
    if canonical is None and key in SUBJECTS:
        canonical = key
    if canonical is None:
        for prefix in FRIEND_PREFIXES:
            if key.startswith(prefix):
                name = key[len(prefix) :].strip()
                if name:
                    canonical = f"{FRIEND_SUBJECT_PREFIX}{name}"
                break
    if canonical is None and key.startswith(FRIEND_SUBJECT_PREFIX):
        # 已是 canonical 写法（如抽取模型直接回写 user.friend.小明）时保持幂等
        name = key[len(FRIEND_SUBJECT_PREFIX) :].strip()
        if name:
            canonical = f"{FRIEND_SUBJECT_PREFIX}{name}"
    if canonical is None:
        logger.warning("unknown_subject: %s", alias)
    return canonical


def normalize_object(value: str) -> str:
    """object 写入前归一化（§5.2）：确定性处理 + 显式别名表，不交给模型即兴归并。"""
    key = _normalize(value)
    return OBJECT_ALIASES.get(key, key)


def subject_display_name(canonical: str) -> str:
    """canonical subject → 中文名；`user.friend.<name>` 走前缀规则。"""
    if canonical in SUBJECTS:
        return SUBJECTS[canonical]
    if canonical.startswith(FRIEND_SUBJECT_PREFIX):
        name = canonical[len(FRIEND_SUBJECT_PREFIX) :]
        if name:
            return f"用户的朋友{name}"
    raise ValueError(f"未知 subject：{canonical}")


def render_fact(subject: str, predicate: str, object: str) -> str:
    """§5.2 渲染文本 `"{subject 中文名} {predicate 中文名} {object}"`。

    `object` 传库中已归一化的值；本函数只渲染，不做归一化。表外 subject / predicate 直接抛错。
    """
    entry = get_predicate(predicate)
    if entry is None:
        raise ValueError(f"未知 predicate：{predicate}")
    return f"{subject_display_name(subject)} {entry.display_name} {object}"
