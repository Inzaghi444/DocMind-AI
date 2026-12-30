from dataclasses import dataclass
import re
from typing import Any

from src.processing.sections import detect_section


@dataclass
class TextChunk:
    chunk_id: str
    document_id: str
    source_file: str
    page_number: int
    chunk_index: int
    text: str
    char_count: int
    section: str = ""


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_pages(
    pages: list[dict[str, Any]],
    *,
    chunk_chars: int = 1800,
    overlap_chars: int = 300,
    min_chars: int = 80,
) -> list[TextChunk]:
    """Pecah tiap halaman menjadi chunk ber-overlap tanpa kehilangan teks.

    `chunk_index` berurutan global lintas halaman, sedangkan `chunk_id`
    memakai indeks lokal per halaman (`{doc_id}_p{page}_c{local_idx}`).
    Potongan ekor yang lebih pendek dari `min_chars` digabung ke chunk
    sebelumnya agar seluruh teks tetap tercakup.
    """
    if chunk_chars <= 0:
        raise ValueError("chunk_chars harus lebih besar dari 0.")
    if overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("overlap_chars harus lebih besar dari 0 dan lebih kecil dari chunk_chars.")

    chunks: list[TextChunk] = []
    min_split_chars = int(chunk_chars * 0.6)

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

        total = len(cleaned)
        start = 0
        local_idx = 0
        last_chunk_start = 0
        page_section = ""

        while start < total:
            max_end = min(start + chunk_chars, total)
            if max_end < total:
                # Cari titik potong pada teks mentah (bukan hasil strip) supaya
                # `end` tetap sinkron dengan koordinat `cleaned`.
                window = cleaned[start:max_end]
                split_at = max(window.rfind(". "), window.rfind(" "))
                if split_at >= min_split_chars:
                    end = start + split_at + 1
                else:
                    end = max_end
            else:
                end = total

            piece = cleaned[start:end].strip()
            is_last = end >= total

            # Deteksi bagian dokumen hanya pada chunk pertama per halaman.
            if local_idx == 0 and piece:
                detected = detect_section(piece)
                if detected:
                    page_section = detected

            if piece and len(piece) < min_chars and local_idx > 0:
                # Potongan terlalu pendek: jangan dibuang, perluas chunk
                # sebelumnya di halaman yang sama agar teks tidak hilang.
                merged = cleaned[last_chunk_start:end].strip()
                prev = chunks[-1]
                prev.text = merged
                prev.char_count = len(merged)
            elif piece:
                chunks.append(
                    TextChunk(
                        chunk_id=f"{doc_id}_p{page_num}_c{local_idx}",
                        document_id=doc_id,
                        source_file=source_file,
                        page_number=page_num,
                        chunk_index=len(chunks),
                        text=piece,
                        char_count=len(piece),
                        section=page_section,
                    )
                )
                last_chunk_start = start
                local_idx += 1

            if is_last:
                break

            # Lanjut dari akhir chunk dikurangi overlap. Selalu maju minimal
            # 1 karakter agar loop dijamin berhenti.
            start = max(start + 1, end - overlap_chars)

    return chunks
