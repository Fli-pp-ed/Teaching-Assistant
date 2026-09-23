from app.evaluation import evaluate_cases, evaluate_retrieval_cases
from app.models import Answer, Chunk, SearchResult


class FakeService:
    def ask(self, course_id: str, question: str, top_k: int = 3) -> Answer:
        if "食堂" in question:
            return Answer("没有找到足够依据", [], False)
        result = SearchResult(
            Chunk("1", "chapter.pdf", 3, "监督学习使用带标签的数据。"),
            0.91,
        )
        return Answer("监督学习使用带标签的数据。", [result], True)

    def search(self, course_id: str, question: str, top_k: int = 3):
        if "食堂" in question:
            return []
        return [
            SearchResult(
                Chunk("1", "chapter.pdf", 3, "监督学习使用带标签的数据。"),
                0.91,
            )
        ]


def test_evaluation_reports_source_hit_and_refusal_accuracy():
    report = evaluate_cases(
        FakeService(),
        course_id="ai_intro",
        cases=[
            {
                "question": "监督学习使用什么数据？",
                "answerable": True,
                "expected_sources": ["chapter.pdf"],
                "expected_terms": ["带标签"],
            },
            {
                "question": "食堂几点关门？",
                "answerable": False,
                "expected_sources": [],
            },
        ],
    )

    assert report["summary"] == {
        "total": 2,
        "grounded_accuracy": 1.0,
        "source_hit_rate": 1.0,
        "answer_term_hit_rate": 1.0,
        "refusal_accuracy": 1.0,
    }
    assert report["results"][0]["source_hit"] is True
    assert report["results"][0]["answer_term_hit"] is True


def test_retrieval_evaluation_runs_without_a_generation_model():
    report = evaluate_retrieval_cases(
        FakeService(),
        course_id="ai_intro",
        cases=[
            {
                "question": "监督学习使用什么数据？",
                "expected_sources": ["chapter.pdf"],
                "expected_pages": [3],
                "expected_terms": ["带标签"],
            },
            {
                "question": "食堂几点关门？",
                "answerable": False,
                "expected_sources": [],
                "expected_pages": [],
            },
        ],
    )

    assert report["mode"] == "retrieval"
    assert report["summary"] == {
        "total": 2,
        "answerable": 1,
        "source_hit_rate": 1.0,
        "page_hit_rate": 1.0,
        "retrieval_term_hit_rate": 1.0,
        "mean_reciprocal_rank": 1.0,
    }
    assert report["results"][0]["matched_rank"] == 1


def test_retrieval_evaluation_breaks_metrics_down_by_question_category():
    report = evaluate_retrieval_cases(
        FakeService(),
        course_id="ai_intro",
        cases=[
            {
                "question": "监督学习使用什么数据？",
                "category": "definition",
                "expected_sources": ["chapter.pdf"],
                "expected_pages": [3],
            }
        ],
    )

    assert report["results"][0]["category"] == "definition"
    assert report["category_summary"]["definition"]["page_hit_rate"] == 1.0
