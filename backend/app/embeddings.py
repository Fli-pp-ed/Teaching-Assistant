import hashlib
import math
import re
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


def _terms(text: str) -> List[str]:
    compact = re.sub(r"\s+", "", text.lower())
    punctuation = "，。！？、；：,.!?;:()（）[]【】"
    return [
        term
        for size in (2, 3, 4)
        for index in range(max(0, len(compact) - size + 1))
        if (term := compact[index : index + size]).strip(punctuation)
    ]
