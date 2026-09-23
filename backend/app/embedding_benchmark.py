import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable

from .documents import load_directory
from .embeddings import EmbeddingRuntime, resolve_embedding
from .evaluation import evaluate_retrieval_cases
from .models import Page
from .rag import CourseRAG


class _InMemorySearchService:
    def __init__(self, rag: CourseRAG):
        self.rag = rag

    def search(self, course_id: str, question: str, top_k: int = 5):
        return self.rag.search(question, top_k=top_k)


def benchmark_embeddings(
    course_id: str,
    pages: Iterable[Page],
    cases: Iterable[Dict[str, Any]],
    runtimes: Dict[str, EmbeddingRuntime],
    top_k: int = 5,
) -> Dict[str, Any]:
    """Compare embeddings in memory without replacing the production FAISS index."""
    page_list = list(pages)
    case_list = list(cases)
    providers = []
    for name, runtime in runtimes.items():
        rag = CourseRAG(generator=None, embedding_runtime=runtime)
        started = perf_counter()
        chunk_counts = rag.index_pages(page_list)
        indexing_ms = round((perf_counter() - started) * 1000)
        evaluation = evaluate_retrieval_cases(
            _InMemorySearchService(rag),
            course_id=course_id,
            cases=case_list,
            top_k=top_k,
        )
        providers.append(
            {
                "name": name,
                "provider": runtime.provider,
                "model": runtime.model_name,
                "dimensions": runtime.dimensions,
                "indexing_ms": indexing_ms,
                "chunks": sum(chunk_counts.values()),
                "summary": evaluation["summary"],
            }
        )
    return {
        "course_id": course_id,
        "case_count": len(case_list),
        "top_k": top_k,
        "providers": providers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="隔离比较 Hash 与 BGE Embedding，不修改生产索引"
    )
    parser.add_argument("--course", default="digital_signal_processing")
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("evaluation/digital_signal_processing_questions.json"),
    )
    parser.add_argument(
        "--providers", default="hash,huggingface", help="逗号分隔：hash,huggingface"
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/embedding_comparison_report.json"),
    )
    args = parser.parse_args()
    backend_root = Path(__file__).resolve().parent.parent
    course_directory = backend_root / "data" / args.course
    if not course_directory.is_dir():
        raise SystemExit(f"课程不存在：{args.course}")
    cases_path = args.cases if args.cases.is_absolute() else backend_root / args.cases
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    pages = load_directory(course_directory)

    runtimes = {}
    errors = []
    for provider in [item.strip() for item in args.providers.split(",") if item.strip()]:
        try:
            runtimes[provider] = resolve_embedding(provider=provider)
        except (RuntimeError, ValueError, OSError) as exc:
            errors.append({"name": provider, "error": str(exc)})
    if not runtimes:
        raise SystemExit("没有可用的 Embedding，请检查依赖和提供方名称")

    report = benchmark_embeddings(
        args.course, pages, cases, runtimes, top_k=args.top_k
    )
    report["errors"] = errors
    output_path = args.output if args.output.is_absolute() else backend_root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"完整报告：{output_path.resolve()}")


if __name__ == "__main__":
    main()
