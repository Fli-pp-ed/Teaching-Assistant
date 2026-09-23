import pytest

from app.models import Chunk, SearchResult
from app.reranker import CrossEncoderReranker, resolve_reranker


class FakeCrossEncoder:
    def predict(self, pairs):
        assert len(pairs) == 2
        return [-2.0, 3.0]


def test_cross_encoder_reranker_sorts_and_preserves_retrieval_score():
    reranker = CrossEncoderReranker("fake", model=FakeCrossEncoder())
    results = [
        SearchResult(Chunk("1", "a.pdf", 1, "背景"), 0.9),
        SearchResult(Chunk("2", "a.pdf", 2, "正确依据"), 0.3),
    ]

    ranked = reranker.rerank("问题", results, top_k=1)

    assert ranked[0].chunk.page == 2
    assert ranked[0].score == pytest.approx(0.952574, rel=1e-5)
    assert ranked[0].chunk.metadata["retrieval_score"] == "0.300000"


def test_reranker_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("RAG_RERANKER_PROVIDER", raising=False)

    assert resolve_reranker() is None
