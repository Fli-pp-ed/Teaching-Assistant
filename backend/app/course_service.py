import json
import threading
from pathlib import Path
from typing import Dict, List

from .documents import SUPPORTED_SUFFIXES, load_directory
from .llm import OpenAICompatibleGenerator
from .models import Answer
from .rag import CourseRAG


class CourseNotFoundError(KeyError):
    pass


class UnsupportedDocumentError(ValueError):
    pass


class CourseService:
    def __init__(self, data_root: Path, index_root: Path):
        self.data_root = Path(data_root)
        self.index_root = Path(index_root)
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.index_root.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, CourseRAG] = {}
        self._lock = threading.RLock()

    def list_courses(self) -> List[dict]:
        courses = []
        for directory in sorted(self.data_root.iterdir()):
            if not directory.is_dir():
                continue
            metadata = self._read_course_metadata(directory)
            courses.append(
                {
                    **metadata,
                    "document_count": self._document_count(directory),
                    "indexed": (
                        self.index_root
                        / metadata["id"]
                        / "course_rag_config.json"
                    ).exists(),
                }
            )
        return courses

    def get_course(self, course_id: str) -> dict:
        directory = self._course_directory(course_id)
        metadata = self._read_course_metadata(directory)
        return {
            **metadata,
            "document_count": self._document_count(directory),
            "indexed": (
                self.index_root / course_id / "course_rag_config.json"
            ).exists(),
        }

    def ask(self, course_id: str, question: str, top_k: int = 3) -> Answer:
        rag = self._get_or_create_rag(course_id)
        return rag.answer(question, top_k=top_k)

    def rebuild(self, course_id: str) -> dict:
        directory = self._course_directory(course_id)
        pages = load_directory(directory)
        if not pages:
            raise ValueError("课程目录中没有可索引的资料")

        rag = CourseRAG(generator=OpenAICompatibleGenerator.from_env())
        rag.index_pages(pages)
        rag.persist(self.index_root / course_id)
        with self._lock:
            self._cache[course_id] = rag
        return self.get_course(course_id)

    def save_document(self, course_id: str, filename: str, content: bytes) -> dict:
        directory = self._course_directory(course_id)
        safe_name = Path(filename).name
        suffix = Path(safe_name).suffix.lower()
        if not safe_name or suffix not in SUPPORTED_SUFFIXES:
            supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
            raise UnsupportedDocumentError(f"仅支持以下文件类型：{supported}")
        if len(content) > 20 * 1024 * 1024:
            raise ValueError("单个文件不能超过 20 MB")
        if not content:
            raise ValueError("文件内容为空")

        (directory / safe_name).write_bytes(content)
        return self.rebuild(course_id)

    def _get_or_create_rag(self, course_id: str) -> CourseRAG:
        self._course_directory(course_id)
        with self._lock:
            if course_id in self._cache:
                return self._cache[course_id]

            persist_dir = self.index_root / course_id
            if (persist_dir / "course_rag_config.json").exists():
                rag = CourseRAG.load(
                    persist_dir,
                    generator=OpenAICompatibleGenerator.from_env(),
                )
                self._cache[course_id] = rag
                return rag

        self.rebuild(course_id)
        return self._cache[course_id]

    def _course_directory(self, course_id: str) -> Path:
        if not course_id or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for character in course_id):
            raise CourseNotFoundError(course_id)
        directory = self.data_root / course_id
        if not directory.is_dir():
            raise CourseNotFoundError(course_id)
        return directory

    def _read_course_metadata(self, directory: Path) -> dict:
        metadata_path = directory / "course.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        else:
            metadata = {}
        return {
            "id": str(metadata.get("id", directory.name)),
            "name": str(metadata.get("name", directory.name)),
            "teacher": str(metadata.get("teacher", "未设置")),
            "semester": str(metadata.get("semester", "未设置")),
            "description": str(metadata.get("description", "课程资料智能问答")),
        }

    @staticmethod
    def _document_count(directory: Path) -> int:
        return sum(
            1
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        )
