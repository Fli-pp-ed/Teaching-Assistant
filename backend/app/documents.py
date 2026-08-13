from pathlib import Path
from typing import List

from .models import Page


SUPPORTED_SUFFIXES = {".pdf", ".pptx", ".txt", ".md"}


class LegacyPowerPointError(ValueError):
    """Raised when an old binary PowerPoint file needs conversion first."""


def load_document(path: Path) -> List[Page]:
    """Extract pages while preserving a stable filename/page citation."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".ppt":
        raise LegacyPowerPointError(
            "旧版 .ppt 暂不支持直接解析，请在 PowerPoint 中另存为 .pptx 后上传"
        )
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported document type: {suffix}")
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".pptx":
        return _load_pptx(path)

    text = path.read_text(encoding="utf-8-sig").strip()
    return [Page(source=path.name, page=1, text=text)] if text else []


def load_directory(path: Path) -> List[Page]:
    pages: List[Page] = []
    for file_path in sorted(Path(path).rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_SUFFIXES:
            pages.extend(load_document(file_path))
    return pages


def _load_pdf(path: Path) -> List[Page]:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("Reading PDF files requires PyMuPDF: pip install pymupdf") from exc

    pages: List[Page] = []
    with fitz.open(path) as document:
        for index, pdf_page in enumerate(document):
            text = pdf_page.get_text("text").strip()
            if text:
                pages.append(Page(source=path.name, page=index + 1, text=text))
    return pages


def _load_pptx(path: Path) -> List[Page]:
    try:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE
    except ImportError as exc:
        raise RuntimeError(
            "Reading PowerPoint files requires python-pptx: pip install python-pptx"
        ) from exc

    presentation = Presentation(path)
    pages: List[Page] = []
    visual_shape_types = {
        MSO_SHAPE_TYPE.CHART,
        MSO_SHAPE_TYPE.DIAGRAM,
        MSO_SHAPE_TYPE.GROUP,
        MSO_SHAPE_TYPE.LINKED_PICTURE,
        MSO_SHAPE_TYPE.PICTURE,
    }

    for index, slide in enumerate(presentation.slides, start=1):
        sections: List[str] = []
        has_visual_content = False

        for shape in sorted(slide.shapes, key=lambda item: (item.top, item.left)):
            if shape.shape_type in visual_shape_types:
                has_visual_content = True

            if getattr(shape, "has_table", False):
                rows = []
                for row in shape.table.rows:
                    cells = [_normalize_text(cell.text) for cell in row.cells]
                    if any(cells):
                        rows.append(" | ".join(cells))
                if rows:
                    sections.append("\n".join(rows))
                continue

            if getattr(shape, "has_text_frame", False):
                text = _normalize_text(shape.text_frame.text)
                if text:
                    sections.append(text)

        notes = ""
        if slide.has_notes_slide:
            notes = _normalize_text(slide.notes_slide.notes_text_frame.text)
        if notes:
            sections.append(f"演讲者备注：{notes}")

        metadata = {"content_type": "presentation", "needs_ocr": "false"}
        title_shape = slide.shapes.title
        if title_shape is not None:
            title = _normalize_text(title_shape.text)
            if title:
                metadata["slide_title"] = title

        if not sections and has_visual_content:
            sections.append("该幻灯片主要由图片或图表组成，需要 OCR 或视觉模型识别。")
            metadata["needs_ocr"] = "true"

        if sections:
            pages.append(
                Page(
                    source=path.name,
                    page=index,
                    text="\n\n".join(sections),
                    metadata=metadata,
                )
            )

    return pages


def _normalize_text(text: str) -> str:
    return "\n".join(
        line.strip() for line in text.replace("\r", "\n").splitlines() if line.strip()
    )
