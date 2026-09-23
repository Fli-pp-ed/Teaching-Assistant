from pathlib import Path

import pytest

from app.documents import load_document
from app.embeddings import CharacterHashEmbedding, resolve_embedding
from app.models import Chunk
from app.rag import CourseRAG


def test_text_document_keeps_source_and_page(tmp_path: Path):
    path = tmp_path / "lesson.txt"
    path.write_text("Transformer uses self-attention.", encoding="utf-8")

    pages = load_document(path)

    assert pages[0].source == "lesson.txt"
    assert pages[0].page == 1
    assert "self-attention" in pages[0].text


def test_pdf_document_keeps_real_page_number(tmp_path: Path):
    import fitz

    path = tmp_path / "slides.pdf"
    document = fitz.open()
    document.new_page().insert_text((72, 72), "Page one")
    document.new_page().insert_text((72, 72), "Transformer uses attention")
    document.save(path)
    document.close()

    pages = load_document(path)

    assert pages[1].page == 2
    assert "Transformer" in pages[1].text


def test_embedding_is_deterministic_and_normalized():
    embedding = CharacterHashEmbedding(dimensions=128)

    first = embedding.get_text_embedding("监督学习使用带标签的数据")
    second = embedding.get_query_embedding("监督学习使用带标签的数据")

    assert first == second
    assert len(first) == 128
    assert sum(value * value for value in first) == pytest.approx(1.0)


def test_retrieval_finds_relevant_chinese_chunk():
    rag = CourseRAG()
    rag.index(
        [
            Chunk("1", "ai.txt", 1, "监督学习使用带标签的数据训练模型。"),
            Chunk("2", "ai.txt", 2, "强化学习通过奖励信号学习策略。"),
        ]
    )

    results = rag.search("监督学习需要什么数据？", top_k=1)

    assert results[0].chunk.page == 1
    assert results[0].score > 0


def test_reranker_rescores_a_larger_candidate_pool_before_truncating():
    class KeywordReranker:
        provider = "test"
        model_name = "keyword"

        def rerank(self, question, results, top_k):
            ordered = sorted(
                results,
                key=lambda item: "正确答案" in item.chunk.text,
                reverse=True,
            )
            return ordered[:top_k]

    rag = CourseRAG(reranker=KeywordReranker(), rerank_candidates=3)
    rag.index(
        [
            Chunk("1", "lesson.txt", 1, "监督学习使用带标签的数据。"),
            Chunk("2", "lesson.txt", 2, "监督学习问题的补充背景。"),
            Chunk("3", "lesson.txt", 3, "监督学习的正确答案位于这里。"),
        ]
    )

    results = rag.search("监督学习", top_k=1)

    assert results[0].chunk.page == 3
    assert results[0].chunk.metadata["retrieval_score"]
    assert rag.reranker_provider == "test"


def test_llamaindex_sentence_splitter_preserves_page_metadata():
    pages = load_document(Path(__file__).parent / "fixtures" / "sample.txt")
    rag = CourseRAG(chunk_size=24, chunk_overlap=6)

    rag.index_pages(pages)
    results = rag.search("监督学习使用什么数据？", top_k=1)

    assert results[0].chunk.source == "sample.txt"
    assert results[0].chunk.page == 1
    assert rag.backend == "llamaindex-faiss"


def test_answer_contains_traceable_source():
    rag = CourseRAG(min_score=0.05)
    rag.index([Chunk("1", "chapter2.pdf", 18, "涌现能力是模型规模增大后突然出现的新能力。")])

    answer = rag.answer("什么是涌现能力？")

    assert answer.grounded is True
    assert answer.sources[0].chunk.source == "chapter2.pdf"
    assert answer.sources[0].chunk.page == 18


def test_configured_generator_receives_retrieved_evidence():
    captured = {}

    def generator(question, results):
        captured["question"] = question
        captured["source"] = results[0].chunk.source
        return "模型基于资料生成的回答。[资料1]"

    rag = CourseRAG(min_score=0.01, generator=generator)
    rag.index([Chunk("1", "chapter2.pdf", 18, "涌现能力会随模型规模增大而出现。")])

    answer = rag.answer("什么是涌现能力？")

    assert answer.text.endswith("[资料1]")
    assert captured == {"question": "什么是涌现能力？", "source": "chapter2.pdf"}


def test_unknown_question_refuses_to_invent():
    rag = CourseRAG(min_score=0.2)
    rag.index([Chunk("1", "ai.txt", 1, "机器学习是人工智能的一个分支。")])

    answer = rag.answer("食堂今天几点关门？")

    assert answer.grounded is False
    assert "没有找到" in answer.text


def test_answer_prefers_sentence_that_lists_requested_items():
    rag = CourseRAG(min_score=0.01)
    rag.index(
        [
            Chunk(
                "1",
                "exam.txt",
                1,
                "课程报告不属于期末闭卷考试题型。题型包括选择题、简答题和分析题。",
            )
        ]
    )

    answer = rag.answer("考试题型有哪些？")

    assert "题型包括选择题、简答题和分析题" in answer.text


def test_answer_prefers_definition_over_same_topic_exam_sentence():
    rag = CourseRAG(min_score=0.01)
    rag.index(
        [
            Chunk("1", "exam.txt", 1, "考试范围包括人工智能基础和机器学习。"),
            Chunk(
                "2",
                "lesson.txt",
                1,
                "人工智能是研究、开发用于模拟和扩展人的智能的技术科学。",
            ),
        ]
    )

    answer = rag.answer("什么是人工智能？", top_k=2)

    assert "人工智能是研究" in answer.text


def test_faiss_index_can_be_persisted_and_loaded(tmp_path: Path):
    chunks = [
        Chunk("1", "ai.pdf", 3, "监督学习使用带标签的数据。"),
        Chunk("2", "ai.pdf", 8, "强化学习依据奖励信号学习策略。"),
    ]
    rag = CourseRAG()
    rag.index(chunks)
    rag.persist(tmp_path / "faiss_index")

    loaded = CourseRAG.load(tmp_path / "faiss_index")
    result = loaded.search("监督学习需要什么数据？", top_k=1)[0]

    assert result.chunk.page == 3
    assert "带标签" in result.chunk.text


def test_embedding_factory_defaults_to_offline_hash(monkeypatch):
    monkeypatch.delenv("RAG_EMBEDDING_PROVIDER", raising=False)

    runtime = resolve_embedding()

    assert runtime.provider == "hash"
    assert runtime.model_name == "character-hash-2-4gram"
    assert runtime.dimensions == 1024


def test_persisted_index_records_embedding_provider(tmp_path: Path):
    rag = CourseRAG(embedding=CharacterHashEmbedding(dimensions=128))
    rag.index([Chunk("1", "ai.txt", 1, "监督学习使用带标签的数据。")])
    persist_dir = tmp_path / "faiss_index"
    rag.persist(persist_dir)

    import json

    config = json.loads(
        (persist_dir / "course_rag_config.json").read_text(encoding="utf-8")
    )
    loaded = CourseRAG.load(persist_dir)

    assert config["embedding_provider"] == "hash"
    assert config["embedding_model"] == "character-hash-2-4gram"
    assert loaded.embedding_dimensions == 128
