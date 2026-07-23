from pathlib import Path
from typing import List

from .models import Page


SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


def load_document(path: Path) -> List[Page]:
    """Extract pages while preserving a stable filename/page citation."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported document type: {suffix}")
    if suffix == ".pdf":
        return _load_pdf(path)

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
