from app.embedding_benchmark import benchmark_embeddings
from app.embeddings import CharacterHashEmbedding, EmbeddingRuntime
from app.models import Page


def runtime(dimensions: int) -> EmbeddingRuntime:
    embedding = CharacterHashEmbedding(dimensions=dimensions)
    return EmbeddingRuntime(
        model=embedding,
        provider="hash",
        model_name=f"hash-{dimensions}",
        dimensions=dimensions,
    )


def test_embedding_benchmark_compares_providers_without_touching_production_index():
    report = benchmark_embeddings(
        course_id="ai_intro",
        pages=[Page("lesson.pdf", 3, "监督学习使用带标签的数据。")],
        cases=[
            {
                "question": "监督学习使用什么数据？",
                "expected_sources": ["lesson.pdf"],
                "expected_pages": [3],
                "expected_terms": ["带标签"],
            }
        ],
        runtimes={"hash-small": runtime(128), "hash-large": runtime(256)},
        top_k=3,
    )

    assert report["course_id"] == "ai_intro"
    assert report["case_count"] == 1
    assert [item["name"] for item in report["providers"]] == [
        "hash-small",
        "hash-large",
    ]
    assert all(item["summary"]["source_hit_rate"] == 1.0 for item in report["providers"])
    assert all(item["summary"]["page_hit_rate"] == 1.0 for item in report["providers"])
    assert all(item["indexing_ms"] >= 0 for item in report["providers"])
