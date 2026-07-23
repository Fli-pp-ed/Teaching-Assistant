import argparse
from pathlib import Path

from .documents import load_directory
from .llm import OpenAICompatibleGenerator
from .rag import CourseRAG
from .splitter import split_pages


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="课程资料最小 RAG 演示")
    parser.add_argument("--data", type=Path, default=Path("data/demo_course"))
    parser.add_argument("--question", help="提问；不传入时进入交互模式")
    parser.add_argument("--top-k", type=int, default=3)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    pages = load_directory(args.data)
    chunks = split_pages(pages)
    if not chunks:
        raise SystemExit(f"目录中没有可索引的 PDF/TXT/Markdown：{args.data}")

    generator = OpenAICompatibleGenerator.from_env()
    rag = CourseRAG(generator=generator)
    rag.index(chunks)
    print(f"已索引 {len(pages)} 页、{len(chunks)} 个片段。")
    print("回答模式：" + ("大模型生成" if generator else "离线原文摘录"))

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
            print(f"{index}. {chunk.source}，第 {chunk.page} 页（相关度 {result.score:.3f}）")
            print(f"   {chunk.text[:120].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
