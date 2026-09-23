import json
from pathlib import Path
import re
from typing import List, Optional

from .models import Page
from .ocr import OCRExtractor
from .visual_understanding import (
    chart_semantics,
    extract_formula_structures,
    extract_omml_formulas,
)


SUPPORTED_SUFFIXES = {".pdf", ".pptx", ".txt", ".md"}


class LegacyPowerPointError(ValueError):
    """当旧的二进制PowerPoint文件需要首先转换时引发"""


def load_document(path: Path, ocr: Optional[OCRExtractor] = None) -> List[Page]:
    """提取页面，同时保持稳定的文件名/页面引用"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".ppt":
        raise LegacyPowerPointError(
            "旧版 .ppt 暂不支持直接解析，请在 PowerPoint 中另存为 .pptx 后上传"
        )
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported document type: {suffix}")
    if suffix == ".pdf":
        return _load_pdf(path, ocr=ocr)
    if suffix == ".pptx":
        return _load_pptx(path, ocr=ocr)

    text = path.read_text(encoding="utf-8-sig").strip()
    return [
        Page(source=path.name, page=1, text=text, metadata=_visual_metadata(text))
    ] if text else []


def load_directory(path: Path, ocr: Optional[OCRExtractor] = None) -> List[Page]:
    pages: List[Page] = []
    for file_path in sorted(Path(path).rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_SUFFIXES:
            pages.extend(load_document(file_path, ocr=ocr))
    return pages


def _load_pdf(path: Path, ocr: Optional[OCRExtractor] = None) -> List[Page]:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("Reading PDF files requires PyMuPDF: pip install pymupdf") from exc

    pages: List[Page] = []
    with fitz.open(path) as document:
        for index, pdf_page in enumerate(document):
            text = pdf_page.get_text("text").strip()
            image_count = len(pdf_page.get_images(full=True))
            drawing_count = len(pdf_page.get_drawings())
            metadata = {
                "content_type": "pdf",
                "needs_ocr": "false",
                "ocr_applied": "false",
            }
            if not text and image_count:
                if ocr is not None:
                    pixmap = pdf_page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    text = ocr(
                        pixmap.tobytes("png"),
                        "image/png",
                        f"{path.name} 第 {index + 1} 页",
                    ).strip()
                    metadata["ocr_applied"] = "true"
                else:
                    text = "该 PDF 页面主要由图片组成，需要 OCR 或视觉模型识别。"
                    metadata["needs_ocr"] = "true"
            if text:
                metadata.update(
                    _visual_metadata(
                        text,
                        chart_count=1 if image_count or drawing_count else 0,
                    )
                )
                pages.append(
                    Page(
                        source=path.name,
                        page=index + 1,
                        text=text,
                        metadata=metadata,
                    )
                )
    return pages


def _load_pptx(path: Path, ocr: Optional[OCRExtractor] = None) -> List[Page]:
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
        picture_blobs = []
        chart_count = 0
        formula_structures: list[dict] = []
        chart_semantics_list: list[dict] = []

        for shape in sorted(slide.shapes, key=lambda item: (item.top, item.left)):
            if shape.shape_type in visual_shape_types:
                has_visual_content = True
            if shape.shape_type == MSO_SHAPE_TYPE.CHART:
                chart_count += 1
                try:
                    semantic = chart_semantics(shape)
                    chart_semantics_list.append(semantic)
                    sections.append(f"图表语义：{semantic['summary']}")
                except (AttributeError, ValueError, TypeError):
                    pass
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                picture_blobs.append((shape.image.blob, shape.image.content_type))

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
                    formula_structures.extend(extract_formula_structures(text))

        formula_structures.extend(extract_omml_formulas(slide.element))
        if formula_structures:
            sections.append(
                "结构化公式："
                + "；".join(item["latex"] for item in formula_structures)
            )

        notes = ""
        if slide.has_notes_slide:
            notes = _normalize_text(slide.notes_slide.notes_text_frame.text)
        if notes:
            sections.append(f"演讲者备注：{notes}")

        metadata = {
            "content_type": "presentation",
            "needs_ocr": "false",
            "ocr_applied": "false",
        }
        title_shape = slide.shapes.title
        if title_shape is not None:
            title = _normalize_text(title_shape.text)
            if title:
                metadata["slide_title"] = title

        if not sections and has_visual_content:
            if ocr is not None and picture_blobs:
                recognized = [
                    ocr(blob, mime_type, f"{path.name} 第 {index} 张").strip()
                    for blob, mime_type in picture_blobs
                ]
                sections.extend(text for text in recognized if text)
                metadata["ocr_applied"] = "true"
            if not sections:
                sections.append("该幻灯片主要由图片或图表组成，需要 OCR 或视觉模型识别。")
                metadata["needs_ocr"] = "true"

        if sections:
            if picture_blobs:
                chart_count = max(chart_count, len(picture_blobs))
            metadata.update(
                _visual_metadata(
                    "\n".join(sections),
                    chart_count=chart_count,
                    formula_structures=formula_structures,
                    chart_semantics_list=chart_semantics_list,
                )
            )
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


_FORMULA_PATTERN = re.compile(
    r"(?:[A-Za-z][A-Za-z0-9_]*(?:\([^\n]{0,30}\))?\s*[=≈≤≥<>]\s*[^\n]{1,120}|"
    r"[∑∏∫√∞Δ∂]|\b(?:sin|cos|log|exp)\s*\([^\n]{1,40}\))",
    re.IGNORECASE,
)


def _formula_matches(text: str) -> list[str]:
    return [match.strip() for match in _FORMULA_PATTERN.findall(text) if match.strip()]


def _visual_metadata(
    text: str,
    chart_count: int = 0,
    formula_structures: Optional[list[dict]] = None,
    chart_semantics_list: Optional[list[dict]] = None,
) -> dict[str, str]:
    structures = formula_structures or extract_formula_structures(text)
    semantics = chart_semantics_list or []
    formula_count = len(structures)
    elements = []
    if formula_count:
        elements.append("formula")
    if chart_count:
        elements.append("chart")
    return {
        "formula_count": str(formula_count),
        "chart_count": str(chart_count),
        "visual_elements": ",".join(elements),
        "formula_structures": json.dumps(structures, ensure_ascii=False),
        "chart_semantics": json.dumps(semantics, ensure_ascii=False),
    }
