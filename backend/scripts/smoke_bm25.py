"""中文 BM25 冒烟：hit@1 断言 + analyzer 分词打印（方案 §5.3 / 硬验收 4 / S2、S3）。

验收命令（工作目录 backend）：`uv run python scripts/smoke_bm25.py`
任一断言失败 → 退出码 1，实际输出记入 `docs/spike-results.md` §S2 / §S3。
"""

from __future__ import annotations

import random
import sys

from pymilvus import MilvusClient

from app.clients import make_milvus_client
from app.config import get_settings
from app.text_norm import build_text_raw

# 冒烟专用主键段：避开 PostgreSQL 的 chunk / fact id，脚本收尾按 pk 删除时不会误删真实数据
SMOKE_PK_BASE = 9_000_000_001
# dense 字段非空且 T1.6 只验 BM25 两路，用确定性伪随机单位向量占位，不调用百炼
RANDOM_SEED = 20261211

SAMPLES = [
    {"text": "我昨天在京东买了一个机械键盘，手感很好"},
    {"text": "我的订单号是 SKU-20261208-A7，麻烦帮我查一下物流"},
    {"text": "我最近在玩 Balatro，真的很上头"},
    {"text": "今天中午吃的牛肉面有点咸"},
]

# 查询 → 期望命中的样本下标
QUERY_TARGET_INDEX = {
    "我昨天在京东买了一个机械键盘": 0,
    "SKU-20261208-A7": 1,
    "SKU20261208A7": 1,
}

CHINESE_QUERY = "我昨天在京东买了一个机械键盘"
ORDER_QUERIES = ("SKU-20261208-A7", "SKU20261208A7")


def _client() -> MilvusClient:
    return make_milvus_client(get_settings())


def _collection_name() -> str:
    return get_settings().milvus_collection


def _dense_vector(dim: int) -> list[float]:
    rnd = random.Random(RANDOM_SEED)
    vec = [rnd.uniform(-1.0, 1.0) for _ in range(dim)]
    norm = sum(x * x for x in vec) ** 0.5
    return [x / norm for x in vec]


def insert_samples(client: MilvusClient) -> list[int]:
    """按 §5.3 写入样本，一律 upsert；text_raw 走 §S2 裁决的写入规则。"""
    cfg = get_settings()
    rows = []
    for index, sample in enumerate(SAMPLES):
        rows.append(
            {
                "pk": SMOKE_PK_BASE + index,
                "kind": "chunk",
                "text": sample["text"],
                "text_raw": build_text_raw(sample["text"]),
                "dense": _dense_vector(cfg.embedding_dim),
                "session_id": 1,
                "turn_id": index + 1,
                "created_at": 1_763_000_000 + index,
            }
        )
    client.upsert(_collection_name(), rows)
    return [row["pk"] for row in rows]


def search_hits(client: MilvusClient, query: str, field: str, limit: int) -> list[dict]:
    """BM25 检索。必须 Strong 一致性：Bounded 下刚写入的数据可能读不到。"""
    result = client.search(
        collection_name=_collection_name(),
        data=[query],
        anns_field=field,
        limit=limit,
        output_fields=["pk", "text"],
        consistency_level="Strong",
    )
    return list(result[0])


def hit_at_1(client: MilvusClient, query: str, field: str) -> bool:
    """top-1 是否等于该查询的期望样本。"""
    expected_pk = SMOKE_PK_BASE + QUERY_TARGET_INDEX[query]
    hits = search_hits(client, query, field, limit=1)
    return bool(hits) and hits[0]["pk"] == expected_pk


def print_analyzer_tokens(text: str) -> None:
    """打印 collection 上两个 analyzer 对同一文本的 token（服务端实际行为）。"""
    client = _client()
    name = _collection_name()
    for field, analyzer in (("text", "chinese"), ("text_raw", "standard")):
        tokens = client.run_analyzer(
            texts=[text], collection_name=name, field_name=field
        )
        print(f"  [{analyzer}] {tokens[0]}")


def main() -> int:
    client = _client()
    name = _collection_name()

    pks = insert_samples(client)
    print(f"upserted samples: {pks}")
    for pk in pks:
        print(f"  pk={pk} text={SAMPLES[pk - SMOKE_PK_BASE]['text']}")

    print("\n=== analyzer 分词（同一中文句） ===")
    print(f"text: {CHINESE_QUERY}")
    print_analyzer_tokens(CHINESE_QUERY)

    print("\n=== 订单号两种写法 × 两个 sparse 字段 ===")
    order_results: dict[tuple[str, str], bool] = {}
    for query in ORDER_QUERIES:
        for field in ("sparse", "sparse_raw"):
            ok = hit_at_1(client, query, field)
            order_results[(query, field)] = ok
            print(f"  query={query!r:20} field={field:11} hit@1={ok}")

    print("\n=== 中文查询在两路上的命中 ===")
    for field in ("sparse", "sparse_raw"):
        hits = search_hits(client, CHINESE_QUERY, field, limit=len(SAMPLES))
        print(f"  field={field:11} hits={len(hits)} pks={[h['pk'] for h in hits]}")
    raw_hits = search_hits(client, CHINESE_QUERY, "sparse_raw", limit=len(SAMPLES))

    print("\n=== 冷门英文游戏名（信息项，不参与断言） ===")
    for query in ("Balatro", "balatro"):
        hits = search_hits(client, query, "sparse_raw", limit=1)
        print(
            f"  query={query!r:10} field=sparse_raw  top1_pk={hits[0]['pk'] if hits else None}"
        )

    failures: list[str] = []

    if not hit_at_1(client, CHINESE_QUERY, "sparse"):
        failures.append("中文句查询在 sparse 上 hit@1 不为 True")
    for query in ORDER_QUERIES:
        if not order_results[(query, "sparse_raw")]:
            failures.append(f"订单号 {query!r} 在 sparse_raw 上 hit@1 不为 True")
    if len(raw_hits) > 1:
        failures.append(f"中文查询在 sparse_raw 上命中数 {len(raw_hits)} > 1")

    client.delete(name, ids=pks)
    print(f"\ncleanup: deleted {len(pks)} samples")

    print("\n=== 断言结果 ===")
    if failures:
        for failure in failures:
            print(f"  FAIL {failure}")
        return 1
    print("  全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
