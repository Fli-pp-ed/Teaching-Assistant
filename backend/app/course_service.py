import json
import re
import shutil
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .documents import (
    LegacyPowerPointError,
    SUPPORTED_SUFFIXES,
    load_directory,
    load_document,
)
from .embeddings import resolve_embedding
from .llm import GenerationNotConfiguredError, Generator, StreamEvent, resolve_generator
from .models import Answer
from .ocr import OCRExtractor, resolve_ocr
from .rag import CourseRAG


class CourseNotFoundError(KeyError):
    pass


class UnsupportedDocumentError(ValueError):
    pass


class CourseService:
    def __init__(
        self,
        data_root: Path,
        index_root: Path,
        generator: Optional[Generator] = None,
        ocr: Optional[OCRExtractor] = None,
        auto_configure: bool = True,
    ):
        self.data_root = Path(data_root)
        self.index_root = Path(index_root)
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.index_root.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, CourseRAG] = {}
        self._lock = threading.RLock()
        self.generator = (
            generator
            if generator is not None
            else (resolve_generator() if auto_configure else None)
        )
        self.ocr = (
            ocr if ocr is not None else (resolve_ocr() if auto_configure else None)
        )

    def list_courses(
        self,
        teacher: Optional[str] = None,
        semester: Optional[str] = None,
        query: Optional[str] = None,
    ) -> List[dict]:
        courses = []
        for directory in sorted(self.data_root.iterdir()):
            if not directory.is_dir():
                continue
            metadata = self._read_course_metadata(directory)
            course = {
                **metadata,
                "document_count": self._document_count(directory),
                "indexed": (
                    self.index_root / metadata["id"] / "course_rag_config.json"
                ).exists(),
            }
            if teacher and course["teacher"] != teacher:
                continue
            if semester and course["semester"] != semester:
                continue
            if query:
                haystack = " ".join(
                    [course["id"], course["name"], course["teacher"], course["semester"]]
                ).lower()
                if query.lower() not in haystack:
                    continue
            courses.append(course)
        return courses

    def create_course(self, metadata: dict) -> dict:
        course_id = str(metadata.get("id", "")).strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,63}", course_id):
            raise ValueError("课程 ID 只能使用 2–64 位小写字母、数字、下划线或连字符")
        directory = self.data_root / course_id
        if directory.exists():
            raise FileExistsError(course_id)
        normalized = {
            "id": course_id,
            "name": str(metadata.get("name", "")).strip(),
            "teacher": str(metadata.get("teacher", "未设置")).strip() or "未设置",
            "semester": str(metadata.get("semester", "未设置")).strip() or "未设置",
            "description": str(metadata.get("description", "课程资料智能问答")).strip()
            or "课程资料智能问答",
        }
        if not normalized["name"]:
            raise ValueError("课程名称不能为空")
        directory.mkdir(parents=True)
        (directory / "course.json").write_text(
            json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return self.get_course(course_id)

    def list_documents(self, course_id: str) -> List[dict]:
        directory = self._course_directory(course_id)
        manifest = self._read_document_manifest(course_id)
        indexed_at = manifest.get("indexed_at")
        entries = manifest.get("documents", {})
        return [
            self._document_status(path, entries.get(path.name), indexed_at)
            for path in sorted(directory.iterdir())
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        ]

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

    def get_document_path(self, course_id: str, filename: str) -> Path:
        directory = self._course_directory(course_id)
        safe_name = Path(filename).name
        if safe_name != filename or Path(safe_name).suffix.lower() not in SUPPORTED_SUFFIXES:
            raise UnsupportedDocumentError("资料文件名或类型无效")
        path = directory / safe_name
        if not path.is_file():
            raise FileNotFoundError(safe_name)
        return path

    def list_document_visuals(self, course_id: str, filename: str) -> list[dict]:
        """Return page-level structured formulas and chart semantics."""
        path = self.get_document_path(course_id, filename)
        pages = load_document(path, ocr=self.ocr)
        return [
            {
                "file_name": page.source,
                "page": page.page,
                "formula_count": int(page.metadata.get("formula_count", "0")),
                "chart_count": int(page.metadata.get("chart_count", "0")),
                "visual_elements": [
                    item
                    for item in page.metadata.get("visual_elements", "").split(",")
                    if item
                ],
                "formulas": json.loads(page.metadata.get("formula_structures", "[]")),
                "charts": json.loads(page.metadata.get("chart_semantics", "[]")),
                "excerpt": page.text[:1000],
            }
            for page in pages
            if page.metadata.get("visual_elements")
        ]

    def ask(self, course_id: str, question: str, top_k: int = 3) -> Answer:
        if self.generator is None:
            raise GenerationNotConfiguredError(
                "尚未配置大模型 API，请设置 LLM_API_URL、LLM_API_KEY 和 LLM_MODEL"
            )
        rag = self._get_or_create_rag(course_id)
        return rag.answer(question, top_k=top_k)

    def retrieve(self, course_id: str, question: str, top_k: int = 3):
        if self.generator is None:
            raise GenerationNotConfiguredError(
                "尚未配置大模型 API，请设置 LLM_API_URL、LLM_API_KEY 和 LLM_MODEL"
            )
        rag = self._get_or_create_rag(course_id)
        return [
            result
            for result in rag.search(question, top_k=top_k)
            if result.score >= rag.min_score
        ]

    def search(self, course_id: str, question: str, top_k: int = 3):
        """Retrieve course evidence without requiring a generation API."""
        rag = self._get_or_create_rag(course_id)
        return rag.search(question, top_k=top_k)

    def rebuild(
        self,
        course_id: str,
        progress: Optional[Callable[[int, str], None]] = None,
    ) -> dict:
        with self._lock:
            directory = self._course_directory(course_id)
            if progress:
                progress(10, "正在解析课程资料与 OCR")
            pages = load_directory(directory, ocr=self.ocr)
            if not pages:
                raise ValueError("课程目录中没有可索引的资料")
            if progress:
                progress(55, "正在切分文档并生成向量")
            rag = CourseRAG(
                generator=self.generator,
                embedding_runtime=resolve_embedding(),
            )
            chunk_counts = rag.index_pages(pages)
            if progress:
                progress(85, "正在持久化 FAISS 索引")
            rag.persist(self.index_root / course_id)
            self._write_document_manifest(
                course_id, directory, pages, chunk_counts
            )
            self._cache[course_id] = rag
        return self.get_course(course_id)

    def save_document(self, course_id: str, filename: str, content: bytes) -> dict:
        self.stage_document(course_id, filename, content)
        return self.rebuild(course_id)

    def stage_document(self, course_id: str, filename: str, content: bytes) -> dict:
        directory = self._course_directory(course_id)
        safe_name = Path(filename).name
        suffix = Path(safe_name).suffix.lower()
        if suffix == ".ppt":
            raise LegacyPowerPointError(
                "旧版 .ppt 暂不支持直接解析，请在 PowerPoint 中另存为 .pptx 后上传"
            )
        if not safe_name or suffix not in SUPPORTED_SUFFIXES:
            supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
            raise UnsupportedDocumentError(f"仅支持以下文件类型：{supported}")
        if len(content) > 20 * 1024 * 1024:
            raise ValueError("单个文件不能超过 20 MB")
        if not content:
            raise ValueError("文件内容为空")

        path = directory / safe_name
        path.write_bytes(content)
        manifest = self._read_document_manifest(course_id)
        manifest.setdefault("documents", {})[safe_name] = {
            "size": path.stat().st_size,
            "modified_ns": path.stat().st_mtime_ns,
            "review_status": "pending",
        }
        manifest_path = self.index_root / course_id / "document_manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return self.get_course(course_id)

    def set_document_review_status(
        self, course_id: str, filename: str, review_status: str
    ) -> dict:
        self.get_document_path(course_id, filename)
        if review_status not in {"pending", "approved", "rejected"}:
            raise ValueError("审核状态必须是 pending、approved 或 rejected")
        with self._lock:
            manifest = self._read_document_manifest(course_id)
            entry = manifest.setdefault("documents", {}).setdefault(filename, {})
            entry["review_status"] = review_status
            manifest_path = self.index_root / course_id / "document_manifest.json"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return next(
            document
            for document in self.list_documents(course_id)
            if document["file_name"] == filename
        )

    def reindex_document(self, course_id: str, filename: str) -> dict:
        self.get_document_path(course_id, filename)
        self.rebuild(course_id)
        return next(
            document
            for document in self.list_documents(course_id)
            if document["file_name"] == filename
        )

    def delete_document(self, course_id: str, filename: str) -> dict:
        path = self.get_document_path(course_id, filename)
        path.unlink()
        directory = self._course_directory(course_id)
        if self._document_count(directory):
            return self.rebuild(course_id)

        persist_dir = self.index_root / course_id
        if persist_dir.is_dir():
            shutil.rmtree(persist_dir)
        with self._lock:
            self._cache.pop(course_id, None)
        return self.get_course(course_id)

    def _get_or_create_rag(self, course_id: str) -> CourseRAG:
        self._course_directory(course_id)
        with self._lock:
            if course_id in self._cache:
                return self._cache[course_id]

            persist_dir = self.index_root / course_id
            if (persist_dir / "course_rag_config.json").exists():
                rag = CourseRAG.load(
                    persist_dir,
                    generator=self.generator,
                )
                self._cache[course_id] = rag
                return rag

        self.rebuild(course_id)
        return self._cache[course_id]

    def _course_directory(self, course_id: str) -> Path:
        if not course_id or any(
            character not in "abcdefghijklmnopqrstuvwxyz0123456789_-"
            for character in course_id
        ):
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

    def _read_document_manifest(self, course_id: str) -> dict:
        path = self.index_root / course_id / "document_manifest.json"
        if not path.is_file():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    @staticmethod
    def _document_status(path: Path, entry: Optional[dict], indexed_at: Optional[str]) -> dict:
        stat = path.stat()
        fresh = bool(
            entry
            and int(entry.get("size", -1)) == stat.st_size
            and int(entry.get("modified_ns", -1)) == stat.st_mtime_ns
        )
        return {
            "file_name": path.name,
            "type": path.suffix.lower(),
            "size": stat.st_size,
            "modified_at": datetime.fromtimestamp(
                stat.st_mtime, timezone.utc
            ).isoformat(timespec="seconds"),
            "pages": int(entry.get("pages", 0)) if fresh else 0,
            "chunks": int(entry.get("chunks", 0)) if fresh else 0,
            "ocr_pages": int(entry.get("ocr_pages", 0)) if fresh else 0,
            "pending_ocr_pages": int(entry.get("pending_ocr_pages", 0)) if fresh else 0,
            "status": "indexed" if fresh else ("outdated" if entry else "pending"),
            "indexed": fresh,
            "indexed_at": indexed_at if fresh else None,
            "review_status": str(entry.get("review_status", "approved"))
            if entry
            else "pending",
            "formula_count": int(entry.get("formula_count", 0)) if fresh else 0,
            "chart_count": int(entry.get("chart_count", 0)) if fresh else 0,
            "visual_elements": list(entry.get("visual_elements", [])) if fresh else [],
        }

    def _write_document_manifest(
        self,
        course_id: str,
        directory: Path,
        pages: list,
        chunk_counts: dict[str, int],
    ) -> None:
        page_counts = Counter(page.source for page in pages)
        ocr_counts = Counter(
            page.source
            for page in pages
            if page.metadata.get("ocr_applied") == "true"
        )
        pending_counts = Counter(
            page.source
            for page in pages
            if page.metadata.get("needs_ocr") == "true"
        )
        formula_counts = Counter(
            page.source
            for page in pages
            for _ in range(int(page.metadata.get("formula_count", "0")))
        )
        chart_counts = Counter(
            page.source
            for page in pages
            for _ in range(int(page.metadata.get("chart_count", "0")))
        )
        visual_elements = {}
        for page in pages:
            visual_elements.setdefault(page.source, set()).update(
                item
                for item in page.metadata.get("visual_elements", "").split(",")
                if item
            )
        previous = self._read_document_manifest(course_id).get("documents", {})
        documents = {}
        for path in directory.iterdir():
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            stat = path.stat()
            documents[path.name] = {
                "size": stat.st_size,
                "modified_ns": stat.st_mtime_ns,
                "pages": page_counts[path.name],
                "chunks": int(chunk_counts.get(path.name, 0)),
                "ocr_pages": ocr_counts[path.name],
                "pending_ocr_pages": pending_counts[path.name],
                "review_status": previous.get(path.name, {}).get(
                    "review_status", "approved"
                ),
                "formula_count": formula_counts[path.name],
                "chart_count": chart_counts[path.name],
                "visual_elements": sorted(visual_elements.get(path.name, set())),
            }
        manifest = {
            "indexed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "documents": documents,
        }
        path = self.index_root / course_id / "document_manifest.json"
        path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
