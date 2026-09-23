import math
import os
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Protocol

from .models import Chunk, SearchResult


class Reranker(Protocol):
    provider: str
    model_name: str

    def rerank(
        self, question: str, results: List[SearchResult], top_k: int
    ) -> List[SearchResult]: ...


class CrossEncoderReranker:
    """Lazy sentence-transformers CrossEncoder adapter for second-stage ranking."""

    provider = "cross-encoder"

    def __init__(self, model_name: str, model=None):
        self.model_name = model_name
        self._model = model

    def _resolve_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "Cross-Encoder 重排序需要安装 requirements-neural.txt"
                ) from exc
            cache_folder = Path(
                os.getenv(
                    "RAG_MODEL_CACHE",
                    str(Path(__file__).resolve().parent.parent / "runtime" / "model_cache"),
                )
            )
            cache_folder.mkdir(parents=True, exist_ok=True)
            self._model = CrossEncoder(
                self.model_name, cache_folder=str(cache_folder)
            )
        return self._model

    def rerank(
        self, question: str, results: List[SearchResult], top_k: int
    ) -> List[SearchResult]:
        if not results:
            return []
        raw_scores = self._resolve_model().predict(
            [(question, item.chunk.text) for item in results]
        )
        rescored = []
        for item, raw_score in zip(results, raw_scores):
            value = float(raw_score)
            score = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, value))))
            metadata = {**item.chunk.metadata, "retrieval_score": f"{item.score:.6f}"}
            rescored.append(
                SearchResult(chunk=replace(item.chunk, metadata=metadata), score=score)
            )
        return sorted(rescored, key=lambda item: item.score, reverse=True)[:top_k]


def resolve_reranker(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Optional[Reranker]:
    selected = (provider or os.getenv("RAG_RERANKER_PROVIDER", "none")).strip().lower()
    if selected in {"", "none", "disabled"}:
        return None
    if selected not in {"cross-encoder", "cross_encoder"}:
        raise ValueError(f"不支持的重排序提供方：{selected}")
    return CrossEncoderReranker(
        model_name
        or os.getenv("RAG_RERANKER_MODEL", "BAAI/bge-reranker-base").strip()
    )
