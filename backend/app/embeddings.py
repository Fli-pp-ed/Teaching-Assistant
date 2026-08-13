import hashlib
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

from llama_index.core.base.embeddings.base import BaseEmbedding, Embedding


class CharacterHashEmbedding(BaseEmbedding):
    """Deterministic dense embedding for an offline Chinese RAG baseline.

    Character 2-4 grams are projected into a fixed-size signed hashing vector
    and L2-normalized. The class follows LlamaIndex's embedding interface, so a
    hosted or HuggingFace embedding can replace it without changing FAISS code.
    """

    model_name: str = "character-hash-2-4gram"
    dimensions: int = 1024

    @classmethod
    def class_name(cls) -> str:
        return "CharacterHashEmbedding"

    def _get_query_embedding(self, query: str) -> Embedding:
        return self._embed(query)

    async def _aget_query_embedding(self, query: str) -> Embedding:
        return self._embed(query)

    def _get_text_embedding(self, text: str) -> Embedding:
        return self._embed(text)

    async def _aget_text_embedding(self, text: str) -> Embedding:
        return self._embed(text)

    def _embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dimensions
        for term in _terms(text):
            digest = hashlib.sha256(term.encode("utf-8")).digest()
            index = int.from_bytes(digest[:8], "big") % self.dimensions
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


@dataclass(frozen=True)
class EmbeddingRuntime:
    """Resolved embedding plus the metadata required to rebuild an index."""

    model: BaseEmbedding
    provider: str
    model_name: str
    dimensions: int


def resolve_embedding(
    provider: str | None = None,
    model_name: str | None = None,
    dimensions: int | None = None,
) -> EmbeddingRuntime:
    """Create the configured embedding without coupling retrieval to a vendor.

    ``hash`` is dependency-free and deterministic. ``huggingface`` enables a
    real Chinese neural embedding after installing requirements-neural.txt.
    """

    resolved_provider = (
        provider or os.getenv("RAG_EMBEDDING_PROVIDER", "hash")
    ).strip().lower()
    if resolved_provider == "hash":
        resolved_dimensions = dimensions or int(
            os.getenv("RAG_EMBEDDING_DIMENSIONS", "1024")
        )
        embedding = CharacterHashEmbedding(dimensions=resolved_dimensions)
        return EmbeddingRuntime(
            model=embedding,
            provider="hash",
            model_name=embedding.model_name,
            dimensions=resolved_dimensions,
        )

    if resolved_provider in {"huggingface", "hf"}:
        resolved_model = model_name or os.getenv(
            "RAG_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"
        )
        try:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "启用中文神经 Embedding 前，请安装 "
                "backend/requirements-neural.txt 中的依赖。"
            ) from exc
        cache_folder = Path(
            os.getenv(
                "RAG_MODEL_CACHE",
                str(Path(__file__).resolve().parent.parent / "runtime" / "model_cache"),
            )
        )
        cache_folder.mkdir(parents=True, exist_ok=True)
        embedding = HuggingFaceEmbedding(
            model_name=resolved_model,
            cache_folder=str(cache_folder),
        )
        resolved_dimensions = dimensions or len(
            embedding.get_query_embedding("向量维度检测")
        )
        return EmbeddingRuntime(
            model=embedding,
            provider="huggingface",
            model_name=resolved_model,
            dimensions=resolved_dimensions,
        )

    raise ValueError(
        f"不支持的 Embedding 提供方：{resolved_provider}；可选 hash、huggingface。"
    )


def _terms(text: str) -> List[str]:
    compact = re.sub(r"\s+", "", text.lower())
    punctuation = "，。！？、；：,.!?;:()（）[]【】"
    return [
        term
        for size in (2, 3, 4)
        for index in range(max(0, len(compact) - size + 1))
        if (term := compact[index : index + size]).strip(punctuation)
    ]
