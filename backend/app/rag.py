import os
import re
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable, List, Optional

import faiss
from llama_index.core import (
    Document,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import MetadataMode, TextNode
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore

from .embeddings import CharacterHashEmbedding, EmbeddingRuntime, resolve_embedding
from .models import Answer, Chunk, Page, SearchResult
from .reranker import Reranker, resolve_reranker


class CourseRAG:
    """Course retriever implemented with LlamaIndex and a local FAISS index."""

    def __init__(
        self,
        min_score: float = 0.02,  # 相似度最低阈值
        generator: Optional[Callable[[str, List[SearchResult]], str]] = None,
        embedding: Optional[BaseEmbedding] = None,
        embedding_runtime: Optional[EmbeddingRuntime] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        reranker: Optional[Reranker] = None,
        rerank_candidates: Optional[int] = None,
    ):
        self.min_score = min_score
        self.generator = generator
        if embedding_runtime is not None:
            runtime = embedding_runtime
        elif embedding is not None:
            model_name = str(getattr(embedding, "model_name", embedding.class_name()))
            runtime = EmbeddingRuntime(
                model=embedding,
                provider="hash" if isinstance(embedding, CharacterHashEmbedding) else "custom",
                model_name=model_name,
                dimensions=int(
                    getattr(
                        embedding,
                        "dimensions",
                        len(embedding.get_query_embedding("向量维度检测")),
                    )
                ),
            )
        else:
            runtime = resolve_embedding()
        self.embedding = runtime.model
        self.embedding_provider = runtime.provider
        self.embedding_model = runtime.model_name
        self.embedding_dimensions = runtime.dimensions
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.reranker = reranker if reranker is not None else resolve_reranker()
        self.reranker_provider = (
            getattr(self.reranker, "provider", "none") if self.reranker else "none"
        )
        self.reranker_model = (
            getattr(self.reranker, "model_name", None) if self.reranker else None
        )
        self.rerank_candidates = rerank_candidates or int(
            os.getenv("RAG_RERANK_CANDIDATES", "12")
        )
        self._index: Optional[VectorStoreIndex] = None

    @property
    def backend(self) -> str:
        return "llamaindex-faiss"

    def index(self, chunks: Iterable[Chunk]) -> None:
        chunks = list(chunks)
        if not chunks:
            raise ValueError("Cannot build an index without document chunks")
        nodes = [
            TextNode(
                id_=chunk.id,
                text=chunk.text,
                metadata={
                    **chunk.metadata,
                    "source": chunk.source,
                    "page": chunk.page,
                },
                excluded_embed_metadata_keys=[
                    *chunk.metadata.keys(),
                    "source",
                    "page",
                ],
            )
            for chunk in chunks
        ]
        self._build_index(nodes)

    def index_pages(self, pages: Iterable[Page]) -> dict[str, int]:
        documents = []
        for page in pages:
            metadata = {
                **page.metadata,
                "source": page.source,
                "page": page.page,
            }
            documents.append(
                Document(
                    text=page.text,
                    metadata=metadata,
                    excluded_embed_metadata_keys=list(metadata),
                    excluded_llm_metadata_keys=[
                        "formula_count",
                        "chart_count",
                        "visual_elements",
                    ],
                )
            )
        if not documents:
            raise ValueError("Cannot build an index without document pages")
        splitter = SentenceSplitter(  #LlamaIndex的SentenceSplitter分词器
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        nodes = splitter.get_nodes_from_documents(documents)
        self._build_index(nodes)
        return dict(
            Counter(str(node.metadata.get("source", "unknown")) for node in nodes)
        )

    def _build_index(self, nodes: List[TextNode]) -> None:
        faiss_index = faiss.IndexFlatIP(self.embedding_dimensions)
        vector_store = FaissVectorStore(faiss_index=faiss_index)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self._index = VectorStoreIndex(
            nodes,
            storage_context=storage_context,
            embed_model=self.embedding,
            show_progress=False,
        )

    def search(self, question: str, top_k: int = 5) -> List[SearchResult]:
        if self._index is None:
            raise RuntimeError("Call index() before search()")
        if not question.strip():
            raise ValueError("Question cannot be empty")

        candidate_k = (
            max(top_k, self.rerank_candidates) if self.reranker else max(1, top_k)
        )
        retriever = self._index.as_retriever(similarity_top_k=candidate_k)
        node_results = retriever.retrieve(question)
        results = []
        for node_result in node_results:
            node = node_result.node
            metadata = node.metadata
            results.append(
                SearchResult(
                    chunk=Chunk(
                        id=node.node_id,
                        source=str(metadata.get("source", "unknown")),
                        page=int(metadata.get("page", 1)),
                        text=node.get_content(metadata_mode=MetadataMode.NONE),
                        metadata={
                            key: str(value)
                            for key, value in metadata.items()
                            if key not in {"source", "page"}
                        },
                    ),
                    score=float(node_result.score or 0.0),
                )
            )
        if self.reranker:
            candidates = [
                SearchResult(
                    chunk=replace(
                        item.chunk,
                        metadata={
                            **item.chunk.metadata,
                            "retrieval_score": f"{item.score:.6f}",
                        },
                    ),
                    score=item.score,
                )
                for item in results
            ]
            return self.reranker.rerank(question, candidates, top_k)
        return results[:top_k]

    def persist(self, persist_dir: Path) -> None:
        if self._index is None:
            raise RuntimeError("Call index() before persist()")
        persist_dir = Path(persist_dir)
        self._index.storage_context.persist(persist_dir=str(persist_dir))
        (persist_dir / "course_rag_config.json").write_text(
            json.dumps(
                {
                    "backend": self.backend,
                    "embedding_provider": self.embedding_provider,
                    "embedding_model": self.embedding_model,
                    "dimensions": self.embedding_dimensions,
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap,
                    "min_score": self.min_score,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        persist_dir: Path,
        generator: Optional[Callable[[str, List[SearchResult]], str]] = None,
    ) -> "CourseRAG":
        persist_dir = Path(persist_dir)
        config = json.loads(
            (persist_dir / "course_rag_config.json").read_text(encoding="utf-8")
        )
        provider = config.get("embedding_provider", "hash")
        model_name = config.get("embedding_model", config.get("embedding"))
        runtime = resolve_embedding(
            provider=provider,
            model_name=model_name,
            dimensions=int(config["dimensions"]),
        )
        instance = cls(
            min_score=float(config["min_score"]),
            generator=generator,
            embedding_runtime=runtime,
            chunk_size=int(config["chunk_size"]),
            chunk_overlap=int(config["chunk_overlap"]),
        )
        vector_store = FaissVectorStore.from_persist_dir(str(persist_dir))
        storage_context = StorageContext.from_defaults(
            vector_store=vector_store,
            persist_dir=str(persist_dir),
        )
        instance._index = load_index_from_storage(
            storage_context,
            embed_model=runtime.model,
        )
        return instance

    def answer(self, question: str, top_k: int = 3) -> Answer:
        results = self.search(question, top_k=top_k)
        useful = [result for result in results if result.score >= self.min_score]
        if not useful:
            return Answer(
                text="当前课程资料中没有找到足够依据，无法可靠回答这个问题。",
                sources=[],
                grounded=False,
            )

        generation = None
        if self.generator:
            if hasattr(self.generator, "generate"):
                generated = self.generator.generate(question, useful)
                answer_text = generated.text
                generation = generated.as_dict()
            else:
                answer_text = self.generator(question, useful)
        else:
            statements = _select_statements(question, useful)
            answer_text = "根据课程资料中的相关原文：" + " ".join(statements)
        return Answer(
            text=answer_text,
            sources=useful,
            grounded=True,
            generation=generation,
        )


def _select_statements(question: str, results: List[SearchResult]) -> List[str]:
    candidates = []
    question_terms = set(_ngrams(question, 2))
    definition_subject = _definition_subject(question)
    asks_for_explanation = any(word in question for word in ("什么", "哪些", "如何", "怎么", "区别"))
    selection_limit = (
        1
        if any(pattern in question for pattern in ("什么是", "指的是什么", "如何定义"))
        else 2
    )
    for result in results:
        sentences = re.split(r"(?<=[。！？!?；;])\s*|\n+", result.chunk.text)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            overlap = len(question_terms.intersection(_ngrams(sentence, 2)))
            answer_cue_bonus = (
                3
                if asks_for_explanation
                and any(cue in sentence for cue in ("是指", "包括", "分为", "通过", "区别在于"))
                else 0
            )
            compact_sentence = re.sub(r"\s+", "", sentence)
            definition_bonus = (
                8
                if definition_subject
                and (
                    f"{definition_subject}是" in compact_sentence
                    or f"{definition_subject}，是" in compact_sentence
                )
                else 0
            )
            candidates.append(
                (overlap + answer_cue_bonus + definition_bonus, result.score, sentence)
            )

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected: List[str] = []
    for _, _, sentence in candidates:
        if sentence not in selected:
            selected.append(sentence)
        if len(selected) == selection_limit:
            break
    return selected


def _definition_subject(question: str) -> Optional[str]:
    compact = re.sub(r"[\s？?]+$", "", question)
    for pattern in (r"^什么是(.+)$", r"^(.+?)(?:指的)?是什么$"):
        match = re.match(pattern, compact)
        if match:
            return match.group(1).strip("，,。")
    return None


def _ngrams(text: str, size: int) -> List[str]:
    compact = re.sub(r"\s+", "", text.lower())
    return [compact[i : i + size] for i in range(max(0, len(compact) - size + 1))]
