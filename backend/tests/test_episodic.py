"""episodic 纯函数单测：不起 Milvus / PG，也不读 `.env`（CI 可跑）。

`rrf_fuse` 的 `cfg` 用 `SimpleNamespace` 顶替 `Settings`——它只读四个权重/常数，
这样测试不依赖 `.env`（CI 里没有）。
"""

from __future__ import annotations

from types import SimpleNamespace

from app.memory import episodic


def _cfg(**overrides: float) -> SimpleNamespace:
    values = {"w_vec": 1.0, "w_bm25": 1.0, "w_bm25_raw": 0.8, "rrf_k": 60}
    values.update(overrides)
    return SimpleNamespace(**values)


def _hit(pk: int, kind: str = "chunk", score: float = 1.0) -> episodic.Hit:
    return episodic.Hit(
        pk=pk,
        kind=kind,
        text=f"t{pk}",
        session_id=1,
        turn_id=1,
        created_at=0,
        score=score,
    )


def _recall(pk: int, dense_cosine: float | None = None) -> episodic.Recall:
    return episodic.Recall(
        pk=pk,
        kind="chunk",
        text=f"t{pk}",
        session_id=1,
        turn_id=1,
        created_at=0,
        dense_cosine=dense_cosine,
    )


def test_apply_time_boost():
    assert episodic.apply_time_boost(0.03, False, 0.5) == 0.03
    assert episodic.apply_time_boost(0.03, True, 0.5) == 0.045


def test_passes_floor_skips_dense_miss():
    assert episodic.passes_floor(_recall(1), 0.99) is True
    assert episodic.passes_floor(_recall(2, 0.5), 0.99) is False
    assert episodic.passes_floor(_recall(3, 0.995), 0.99) is True
    assert episodic.passes_floor(_recall(4, 0.5), None) is True


def test_rrf_fuse_weights_and_ranks():
    hits = {
        (0, "dense"): [_hit(1, score=0.9), _hit(2, score=0.5)],
        (0, "sparse"): [_hit(2, score=3.0)],
    }

    recalls = {recall.pk: recall for recall in episodic.rrf_fuse(hits, _cfg())}

    assert recalls[1].rrf == 1.0 / 61
    assert recalls[2].rrf == 1.0 / 62 + 1.0 / 61
    assert recalls[2].paths == ("dense", "sparse")
    assert recalls[2].dense_cosine == 0.5
    assert recalls[2].bm25 == 3.0


def test_rrf_fuse_keeps_lists_separate_per_query():
    hits = {
        (0, "dense"): [_hit(1, score=0.9)],
        (1, "dense"): [_hit(1, score=0.8)],
    }

    recalls = {recall.pk: recall for recall in episodic.rrf_fuse(hits, _cfg())}

    assert recalls[1].rrf == 1.0 / 61 + 1.0 / 61
