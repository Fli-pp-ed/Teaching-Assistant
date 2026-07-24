import re
import json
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
from llama_index.vector_stores.faiss import FaissVectorStore

from .embeddings import CharacterHashEmbedding
from .models import Answer, Chunk, Page, SearchResult


class CourseRAG:
    """Course retriever implemented with LlamaIndex and a local FAISS index."""

    def __init__(
        self,
        min_score: float = 0.02, #相似度最低阈值
        generator: Optional[Callable[[str, List[SearchResult]], str]] = None,
        embedding: Optional[CharacterHashEmbedding] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ):
        self.min_score = min_score
        self.generator = generator
        self.embedding = embedding or CharacterHashEmbedding()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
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

    def index_pages(self, pages: Iterable[Page]) -> None:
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
                )
            )
        if not documents:
            raise ValueError("Cannot build an index without document pages")
        splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        self._build_index(splitter.get_nodes_from_documents(documents))

    def _build_index(self, nodes: List[TextNode]) -> None:
        faiss_index = faiss.IndexFlatIP(self.embedding.dimensions)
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

        retriever = self._index.as_retriever(similarity_top_k=max(1, top_k))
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
        return results

    def persist(self, persist_dir: Path) -> None:
        if self._index is None:
            raise RuntimeError("Call index() before persist()")
        persist_dir = Path(persist_dir)
        self._index.storage_context.persist(persist_dir=str(persist_dir))
        (persist_dir / "course_rag_config.json").write_text(
            json.dumps(
                {
                    "backend": self.backend,
                    "embedding": self.embedding.model_name,
                    "dimensions": self.embedding.dimensions,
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
        embedding = CharacterHashEmbedding(dimensions=int(config["dimensions"]))
        instance = cls(
            min_score=float(config["min_score"]),
            generator=generator,
            embedding=embedding,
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
            embed_model=embedding,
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

        if self.generator:
            answer_text = self.generator(question, useful)
        else:
            statements = _select_statements(question, useful)
            answer_text = "根据课程资料中的相关原文：" + " ".join(statements)
        return Answer(text=answer_text, sources=useful, grounded=True)


def _select_statements(question: str, results: List[SearchResult]) -> List[str]:
    candidates = []
    question_terms = set(_ngrams(question, 2))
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
            candidates.append((overlap + answer_cue_bonus, result.score, sentence))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected: List[str] = []
    for _, _, sentence in candidates:
        if sentence not in selected:
            selected.append(sentence)
        if len(selected) == selection_limit:
            break
    return selected


def _ngrams(text: str, size: int) -> List[str]:
    compact = re.sub(r"\s+", "", text.lower())
    return [compact[i : i + size] for i in range(max(0, len(compact) - size + 1))]
