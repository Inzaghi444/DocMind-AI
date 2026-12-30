from __future__ import annotations

import re

SECTION_ABSTRACT = "abstract"
SECTION_INTRODUCTION = "introduction"

# Halaman PDF sering diawali nomor halaman (romawi/arab) sebelum judul bagian.
_PAGE_PREFIX = r"^\s*(?:(?:[ivxlcdm]+|\d+)\s*[.)-]?\s+)?"

_ABSTRACT_HEADING_RE = re.compile(
    rf"{_PAGE_PREFIX}(?:abstrak|abstract)\b",
    re.IGNORECASE,
)

_INTRODUCTION_HEADING_RE = re.compile(
    rf"{_PAGE_PREFIX}(?:\d+\s*[.)]\s*)?"
    r"(?:bab\s+[ivxlcdm\d]+\s*[.:-]?\s*)?"
    r"(?:pendahuluan|introduction)\b",
    re.IGNORECASE,
)

# Chunk "sistematika penulisan" di akhir BAB I bisa menyebut "BAB I Pendahuluan"
# lalu mendaftar BAB 2/BAB II; itu bukan halaman pembuka pendahuluan.
_OVERVIEW_LIST_RE = re.compile(r"\bbab\s+(?:2|ii|3|iii)\b", re.IGNORECASE)


def detect_section(text: str) -> str | None:
    """Deteksi bagian struktural dokumen dari awal teks chunk.

    Hanya heading di awal chunk (setelah nomor halaman opsional) yang dikenali
    agar daftar isi/daftar gambar yang menyebut "ABSTRAK" atau "BAB I" tidak
    ikut terdeteksi.
    """
    if not text:
        return None
    head = re.sub(r"\s+", " ", text[:240]).strip()
    if not head:
        return None
    if _ABSTRACT_HEADING_RE.match(head):
        return SECTION_ABSTRACT
    if _INTRODUCTION_HEADING_RE.match(head) and not _OVERVIEW_LIST_RE.search(head):
        return SECTION_INTRODUCTION
    return None
