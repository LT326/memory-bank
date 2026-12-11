"""`text_raw` 写入规则（方案 §5.3，docs/spike-results.md §S2 裁决方向 (a)）。

`standard` analyzer 在 `-`/`_` 处切分，但字母与数字之间不切分：
文档里的 `SKU-20261208-A7` 切成 `sku / 20261208 / a7`，而无连字符查询
`SKU20261208A7` 只有 `sku20261208a7` 一个 token，零词项重叠 → BM25 0 命中。

写入侧把标识符的去分隔符变体追加到 `text_raw` 末尾，两种写法即可命中同一文档。
"""

from __future__ import annotations

import re

# 标识符：含 - 或 _ 且含数字的 ASCII 片段（订单号 / 编号 / 日期串）。
# 要求含数字是为了排除 well-known、up-to-date 这类纯英文连字符词——它们不是标识符，
# 追加变体只会给第三路召回加噪声。
_IDENTIFIER_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+(?![A-Za-z0-9])"
)
_SEPARATOR_RE = re.compile(r"[-_]")


def identifier_variants(text: str) -> list[str]:
    """返回 text 中标识符的去分隔符变体，按出现顺序去重。"""
    variants: list[str] = []
    for match in _IDENTIFIER_RE.finditer(text):
        token = match.group()
        stripped = _SEPARATOR_RE.sub("", token)
        if any(char.isdigit() for char in stripped) and stripped not in variants:
            variants.append(stripped)
    return variants


def build_text_raw(text: str) -> str:
    """`text_raw` 的写入内容：原文 + 标识符的去分隔符变体。"""
    variants = identifier_variants(text)
    if not variants:
        return text
    return f"{text} {' '.join(variants)}"
