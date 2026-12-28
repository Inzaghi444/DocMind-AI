from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any


@dataclass
class TextChunk:
    chunk_id: str
    document_id: str
    source_file: str
    page_number: int
    chunk_index: int
    text: str
    char_count: int


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_pages(
    pages: list[dict[str, Any]],
    *,
    chunk_chars: int = 1800,
    overlap_chars: int = 300,
    min_chars: int = 80,
) -> list[TextChunk]:
    if overlap_chars >= chunk_chars:
        raise ValueError("overlap_chars harus lebih kecil dari chunk_chars.")

    chunks: list[TextChunk] = []
    step = chunk_chars - overlap_chars

    for idx, page in enumerate(pages):
        raw_text = (
            page.get("clean_text")
            or page.get("raw_text")
            or page.get("text")
            or ""
        )
        cleaned = _normalize_whitespace(raw_text)
        if not cleaned:
            continue

        doc_id = str(page.get("document_id", "unknown_doc"))
        source_file = str(page.get("filename") or page.get("source_file") or "unknown.pdf")
        page_num = int(page.get("page", page.get("page_number", idx + 1)))

        start = 0
        local_idx = 0
        while start < len(cleaned):
            end = min(start + chunk_chars, len(cleaned))
            piece = cleaned[start:end].strip()

            if end < len(cleaned):
                split_at = max(piece.rfind(". "), piece.rfind(" "))
                if split_at >= int(chunk_chars * 0.6):
                    piece = piece[: split_at + 1].strip()
                    end = start + len(piece)

            if len(piece) >= min_chars or local_idx == 0:
                chunks.append(
                    TextChunk(
                        chunk_id=f"{doc_id}_p{page_num}_c{local_idx}",
                        document_id=doc_id,
                        source_file=source_file,
                        page_number=page_num,
                        chunk_index=len(chunks),
                        text=piece,
                        char_count=len(piece),
                    )
                )
                local_idx += 1

            if end >= len(cleaned):
                break
            start = max(start + step, end - overlap_chars)

    return chunks
