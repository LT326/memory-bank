"""建 Milvus collection：字段表按方案 §5.3，建完建索引并 load。

验收命令（工作目录 backend）：`uv run python scripts/init_milvus.py`
"""

from __future__ import annotations

import sys

from pymilvus import (
    CollectionSchema,
    DataType,
    FieldSchema,
    Function,
    FunctionType,
    MilvusClient,
)

from app.clients import make_milvus_client
from app.config import get_settings

# §5.3：必须显式写死 COSINE——Milvus 默认 L2，其数值不能当余弦用（dense 余弦下限门槛依赖它）
DENSE_METRIC_TYPE = "COSINE"
# 两个 sparse 字段都是 BM25 Function 的输出，索引 metric 只能是 BM25，不是 IP
SPARSE_METRIC_TYPE = "BM25"
SPARSE_INDEX_TYPE = "SPARSE_INVERTED_INDEX"

TEXT_MAX_LENGTH = 65535
KIND_MAX_LENGTH = 16


def build_schema() -> CollectionSchema:
    """按 §5.3 字段表构造 schema，含两个 BM25 Function。

    BM25 Function 与 analyzer 只能在 create_collection 时定义，建表后不能补加。
    """
    dim = get_settings().embedding_dim

    fields = [
        FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema(name="kind", dtype=DataType.VARCHAR, max_length=KIND_MAX_LENGTH),
        FieldSchema(
            name="text",
            dtype=DataType.VARCHAR,
            max_length=TEXT_MAX_LENGTH,
            enable_analyzer=True,
            analyzer_params={"type": "chinese"},
        ),
        FieldSchema(
            name="text_raw",
            dtype=DataType.VARCHAR,
            max_length=TEXT_MAX_LENGTH,
            enable_analyzer=True,
            analyzer_params={"type": "standard"},
        ),
        FieldSchema(name="dense", dtype=DataType.FLOAT_VECTOR, dim=dim),
        FieldSchema(name="sparse", dtype=DataType.SPARSE_FLOAT_VECTOR),
        FieldSchema(name="sparse_raw", dtype=DataType.SPARSE_FLOAT_VECTOR),
        FieldSchema(name="session_id", dtype=DataType.INT64),
        FieldSchema(name="turn_id", dtype=DataType.INT64),
        FieldSchema(name="created_at", dtype=DataType.INT64),
    ]

    functions = [
        Function(
            name="bm25_text",
            function_type=FunctionType.BM25,
            input_field_names=["text"],
            output_field_names=["sparse"],
        ),
        Function(
            name="bm25_text_raw",
            function_type=FunctionType.BM25,
            input_field_names=["text_raw"],
            output_field_names=["sparse_raw"],
        ),
    ]

    return CollectionSchema(
        fields=fields, functions=functions, enable_dynamic_field=False
    )


def init_collection(client: MilvusClient, name: str) -> None:
    """建 collection → 建索引 → load。"""
    schema = build_schema()

    index_params = client.prepare_index_params()
    index_params.add_index(field_name="dense", metric_type=DENSE_METRIC_TYPE)
    index_params.add_index(
        field_name="sparse",
        index_type=SPARSE_INDEX_TYPE,
        metric_type=SPARSE_METRIC_TYPE,
    )
    index_params.add_index(
        field_name="sparse_raw",
        index_type=SPARSE_INDEX_TYPE,
        metric_type=SPARSE_METRIC_TYPE,
    )

    client.create_collection(collection_name=name, schema=schema)
    client.create_index(collection_name=name, index_params=index_params)
    client.load_collection(collection_name=name)


def print_description(client: MilvusClient, name: str) -> None:
    """打印 collection 描述，供验收核对。"""
    desc = client.describe_collection(name)

    print(f"collection: {desc.get('collection_name', name)}")
    print("fields:")
    for field in desc["fields"]:
        params = field.get("params", {})
        extra = [DataType(field["type"]).name]
        if field.get("is_primary"):
            extra.append("primary")
        if "dim" in params:
            extra.append(f"dim={params['dim']}")
        if "max_length" in params:
            extra.append(f"max_length={params['max_length']}")
        if params.get("enable_analyzer") == "true":
            extra.append(f"analyzer={params.get('analyzer_params')}")
        if field.get("is_function_output"):
            extra.append("function_output")
        print(f"  - {field['name']}: {' '.join(extra)}")

    print("functions:")
    for fn in desc.get("functions", []):
        print(
            f"  - {fn['name']}: {FunctionType(fn['type']).name} "
            f"{fn['input_field_names']} -> {fn['output_field_names']}"
        )

    print("indexes:")
    for field_name in ("dense", "sparse", "sparse_raw"):
        for index_name in client.list_indexes(name, field_name=field_name):
            index = client.describe_index(name, index_name)
            print(
                f"  - {index['field_name']}: index_type={index['index_type']} "
                f"metric_type={index['metric_type']}"
            )


def main() -> int:
    cfg = get_settings()
    client = make_milvus_client(cfg)
    if client.has_collection(cfg.milvus_collection):
        print(
            f"collection {cfg.milvus_collection!r} 已存在，跳过创建"
            "（analyzer 与 BM25 Function 建表后不能补加，如需重建请先手工 drop）"
        )
    else:
        init_collection(client, cfg.milvus_collection)
    print_description(client, cfg.milvus_collection)
    return 0


if __name__ == "__main__":
    sys.exit(main())
