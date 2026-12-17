"""embed_texts 单测：全 mock，不打真实百炼。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app import embedding


class FakeItem:
    def __init__(self, index: int, vector: list[float]) -> None:
        self.index = index
        self.embedding = vector


class FakeResponse:
    def __init__(self, items: list[FakeItem]) -> None:
        self.data = items


class FakeEmbeddings:
    def __init__(self, drop: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.drop = drop

    async def create(
        self, model: str, input: list[str], dimensions: int
    ) -> FakeResponse:
        self.calls.append(list(input))
        items = [
            FakeItem(position, [float(text.split()[-1])] * dimensions)
            for position, text in enumerate(input)
        ]
        return FakeResponse(items[: len(items) - self.drop] if self.drop else items)


class FakeClient:
    def __init__(self, drop: int = 0) -> None:
        self.embeddings = FakeEmbeddings(drop)


def _patch_client(monkeypatch: pytest.MonkeyPatch, drop: int = 0) -> FakeClient:
    client = FakeClient(drop)
    monkeypatch.setattr(embedding, "make_dashscope_client", lambda cfg: client)
    monkeypatch.setattr(
        embedding,
        "get_settings",
        lambda: SimpleNamespace(
            embedding_batch_size=10,
            embedding_model="test-embedding",
            embedding_dim=4,
        ),
    )
    return client


def test_embed_texts_batches_and_preserves_order(monkeypatch):
    client = _patch_client(monkeypatch)
    texts = [f"line {index}" for index in range(11)]

    vectors = asyncio.run(embedding.embed_texts(texts))

    assert [len(call) for call in client.embeddings.calls] == [10, 1]
    assert [vector[0] for vector in vectors] == [float(index) for index in range(11)]


def test_embed_texts_rejects_short_response(monkeypatch):
    _patch_client(monkeypatch, drop=1)

    with pytest.raises(ValueError):
        asyncio.run(embedding.embed_texts(["line 0", "line 1"]))
