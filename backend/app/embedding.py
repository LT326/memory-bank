"""百炼向量化（方案 §6.2 百炼、风险 6、7）。"""

from __future__ import annotations

from app.clients import make_dashscope_client
from app.config import get_settings


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """按 `EMBEDDING_BATCH_SIZE` 分片请求，返回顺序与输入一致。

    维度显式跟随 `EMBEDDING_DIM`（风险 6：写入与查询必须同维度）；单次最多 10 行（风险 7）。
    """
    cfg = get_settings()
    client = make_dashscope_client(cfg)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), cfg.embedding_batch_size):
        batch = texts[start : start + cfg.embedding_batch_size]
        response = await client.embeddings.create(
            model=cfg.embedding_model,
            input=batch,
            dimensions=cfg.embedding_dim,
        )
        vectors.extend(
            item.embedding for item in sorted(response.data, key=lambda i: i.index)
        )
    if len(vectors) != len(texts):
        raise ValueError(f"返回 {len(vectors)} 条向量，输入 {len(texts)} 行")
    return vectors
