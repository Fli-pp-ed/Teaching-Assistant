import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from .course_service import CourseService


def evaluate_retrieval_cases(
    service: CourseService,
    course_id: str,
    cases: Iterable[Dict[str, Any]],
    top_k: int = 5,
) -> Dict[str, Any]:
    """Evaluate source/page retrieval without making paid model calls."""
    results: List[Dict[str, Any]] = []
    for case in cases:
        retrieved = service.search(course_id, str(case["question"]), top_k=top_k)
        expected_sources = set(case.get("expected_sources", []))
        expected_pages = {int(page) for page in case.get("expected_pages", [])}
        expected_terms = [str(term) for term in case.get("expected_terms", [])]
        answerable = bool(case.get("answerable", True))
        returned_sources = [result.chunk.source for result in retrieved]
        returned_pages = [result.chunk.page for result in retrieved]
        retrieved_text = "\n".join(result.chunk.text for result in retrieved)

        source_hit = (
            bool(expected_sources.intersection(returned_sources))
            if expected_sources
            else not answerable
        )
        page_hit = (
            bool(expected_pages.intersection(returned_pages))
            if expected_pages
            else not answerable
        )
        term_hit = (
            all(term in retrieved_text for term in expected_terms)
            if expected_terms
            else None
        )
        matched_rank = next(
            (
                rank
                for rank, result in enumerate(retrieved, start=1)
                if (
                    (not expected_sources or result.chunk.source in expected_sources)
                    and (not expected_pages or result.chunk.page in expected_pages)
                )
            ),
            None,
        )
        results.append(
            {
                "question": case["question"],
                "category": str(case.get("category", "general")),
                "answerable": answerable,
                "source_hit": source_hit,
                "page_hit": page_hit,
                "retrieval_term_hit": term_hit,
                "matched_rank": matched_rank,
                "returned_sources": returned_sources,
                "returned_pages": returned_pages,
            }
        )

    answerable_results = [result for result in results if result["answerable"]]
    term_results = [
        result
        for result in answerable_results
        if result["retrieval_term_hit"] is not None
    ]

    def ratio(matches: float, denominator: int) -> float:
        return round(matches / denominator, 4) if denominator else 1.0

    category_summary = {}
    for category in sorted({result["category"] for result in results}):
        category_results = [
            result
            for result in answerable_results
            if result["category"] == category
        ]
        category_terms = [
            result
            for result in category_results
            if result["retrieval_term_hit"] is not None
        ]
        category_summary[category] = {
            "total": len(category_results),
            "source_hit_rate": ratio(
                sum(result["source_hit"] for result in category_results),
                len(category_results),
            ),
            "page_hit_rate": ratio(
                sum(result["page_hit"] for result in category_results),
                len(category_results),
            ),
            "retrieval_term_hit_rate": ratio(
                sum(result["retrieval_term_hit"] for result in category_terms),
                len(category_terms),
            ),
            "mean_reciprocal_rank": ratio(
                sum(
                    1 / result["matched_rank"]
                    for result in category_results
                    if result["matched_rank"]
                ),
                len(category_results),
            ),
        }

    return {
        "mode": "retrieval",
        "summary": {
            "total": len(results),
            "answerable": len(answerable_results),
            "source_hit_rate": ratio(
                sum(result["source_hit"] for result in answerable_results),
                len(answerable_results),
            ),
            "page_hit_rate": ratio(
                sum(result["page_hit"] for result in answerable_results),
                len(answerable_results),
            ),
            "retrieval_term_hit_rate": ratio(
                sum(result["retrieval_term_hit"] for result in term_results),
                len(term_results),
            ),
            "mean_reciprocal_rank": ratio(
                sum(
                    1 / result["matched_rank"]
                    for result in answerable_results
                    if result["matched_rank"]
                ),
                len(answerable_results),
            ),
        },
        "category_summary": category_summary,
        "results": results,
    }


def evaluate_cases(
    service: CourseService,
    course_id: str,
    cases: Iterable[Dict[str, Any]],
    top_k: int = 3,
) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    for case in cases:
        answer = service.ask(course_id, str(case["question"]), top_k=top_k)
        expected_sources = set(case.get("expected_sources", []))
        expected_terms = [str(term) for term in case.get("expected_terms", [])]
        returned_sources = [result.chunk.source for result in answer.sources]
        answerable = bool(case.get("answerable", True))
        source_hit = (
            bool(expected_sources.intersection(returned_sources))
            if expected_sources
            else not answerable and not answer.grounded
        )
        answer_term_hit = (
            all(term in answer.text for term in expected_terms)
            if expected_terms
            else None
        )
        results.append(
            {
                "question": case["question"],
                "answerable": answerable,
                "grounded": answer.grounded,
                "grounded_correct": answer.grounded == answerable,
                "source_hit": source_hit,
                "answer_term_hit": answer_term_hit,
                "returned_sources": returned_sources,
                "answer": answer.text,
            }
        )

    total = len(results)
    answerable_results = [result for result in results if result["answerable"]]
    refusal_results = [result for result in results if not result["answerable"]]
    term_results = [
        result for result in results if result["answer_term_hit"] is not None
    ]

    def ratio(matches: int, denominator: int) -> float:
        return round(matches / denominator, 4) if denominator else 1.0

    return {
        "summary": {
            "total": total,
            "grounded_accuracy": ratio(
                sum(result["grounded_correct"] for result in results), total
            ),
            "source_hit_rate": ratio(
                sum(result["source_hit"] for result in answerable_results),
                len(answerable_results),
            ),
            "answer_term_hit_rate": ratio(
                sum(result["answer_term_hit"] for result in term_results),
                len(term_results),
            ),
            "refusal_accuracy": ratio(
                sum(not result["grounded"] for result in refusal_results),
                len(refusal_results),
            ),
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="运行课程 RAG 评测")
    parser.add_argument("--course", default="demo_course")
    parser.add_argument(
        "--cases", default="evaluation/demo_questions.json", type=Path
    )
    parser.add_argument("--output", default="evaluation_report.json", type=Path)
    parser.add_argument("--top-k", default=3, type=int)
    parser.add_argument(
        "--mode", choices=["generation", "retrieval"], default="generation"
    )
    args = parser.parse_args()
    backend_root = Path(__file__).resolve().parent.parent
    service = CourseService(backend_root / "data", backend_root / "index")
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if args.mode == "retrieval":
        report = evaluate_retrieval_cases(
            service, args.course, cases, top_k=args.top_k
        )
    else:
        report = evaluate_cases(service, args.course, cases, top_k=args.top_k)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"完整报告：{args.output.resolve()}")


if __name__ == "__main__":
    main()
