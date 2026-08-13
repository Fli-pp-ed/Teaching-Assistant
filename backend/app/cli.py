import argparse
from pathlib import Path

from .documents import load_directory
from .llm import resolve_generator
from .rag import CourseRAG


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="课程资料最小 RAG 演示")
    parser.add_argument("--data", type=Path, default=Path("data/demo_course"))
    parser.add_argument("--index", type=Path, default=Path("index/demo_course"))
    parser.add_argument("--rebuild", action="store_true", help="强制重建 FAISS 索引")
    parser.add_argument("--question", help="提问；不传入时进入交互模式")
    parser.add_argument("--top-k", type=int, default=3)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    generator = resolve_generator()
    if generator is None:
        raise SystemExit(
            "尚未配置模型 API。请设置 LLM_API_URL、LLM_API_KEY 和 LLM_MODEL；"
            "未来使用本地服务时可设置 LLM_PROVIDER=local。"
        )
    config_file = args.index / "course_rag_config.json"
    if config_file.exists() and not args.rebuild:
        rag = CourseRAG.load(args.index, generator=generator)
        print(f"已从 {args.index} 加载 LlamaIndex + FAISS 索引。")
    else:
        pages = load_directory(args.data)
        if not pages:
            raise SystemExit(f"目录中没有可索引的 PDF/PPTX/TXT/Markdown：{args.data}")
        rag = CourseRAG(generator=generator)
        rag.index_pages(pages)
        rag.persist(args.index)
        print(f"已索引 {len(pages)} 页并保存到 {args.index}。")
    print(f"检索后端：{rag.backend}")
    print(f"回答模式：{generator.provider} API（{generator.model}）")

    if args.question:
        _print_answer(rag, args.question, args.top_k)
        return

    print("输入 exit 退出。")
    while True:
        question = input("\n问题：").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if question:
            _print_answer(rag, question, args.top_k)


def _print_answer(rag: CourseRAG, question: str, top_k: int) -> None:
    answer = rag.answer(question, top_k=top_k)
    print(f"\n回答：{answer.text}")
    if answer.sources:
        print("\n资料来源：")
        for index, result in enumerate(answer.sources, start=1):
            chunk = result.chunk
            unit = "张" if chunk.source.lower().endswith(".pptx") else "页"
            print(f"{index}. {chunk.source}，第 {chunk.page} {unit}（相关度 {result.score:.3f}）")
            print(f"   {chunk.text[:120].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
