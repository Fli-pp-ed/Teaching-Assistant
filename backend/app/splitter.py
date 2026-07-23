import hashlib
import re
from typing import Iterable, List

from .models import Chunk, Page


def _clean(text: str) -> str:
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


def split_pages(
    pages: Iterable[Page], chunk_size: int = 500, overlap: int = 80
) -> List[Chunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")

    chunks: List[Chunk] = []
    step = chunk_size - overlap
    for page in pages:
        text = _clean(page.text)
        for start in range(0, len(text), step):
            content = text[start : start + chunk_size].strip()
            if not content:
                continue
            raw_id = f"{page.source}:{page.page}:{start}".encode("utf-8")
            chunks.append(
                Chunk(
                    id=hashlib.sha1(raw_id).hexdigest()[:16],
                    source=page.source,
                    page=page.page,
                    text=content,
                    metadata=page.metadata,
                )
            )
            if start + chunk_size >= len(text):
                break
    return chunks
