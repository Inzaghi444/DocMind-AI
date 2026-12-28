from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import pymupdf

from src.ingestion.text_cleaner import clean_page_text


class PDFIngestionError(Exception):
    """Base error untuk proses ingestion PDF."""


class InvalidPDFError(PDFIngestionError):
    """File bukan PDF valid atau rusak."""


class EncryptedPDFError(PDFIngestionError):
    """PDF terproteksi password/enkripsi."""


class EmptyOrScannedPDFError(PDFIngestionError):
    """PDF tidak memiliki halaman atau seluruhnya hasil scan tanpa teks."""


@dataclass
class PageRecord:
    document_id: str
    filename: str
    page: int
    uploaded_at: str
    raw_text: str
    clean_text: str
    char_count: int


def compute_document_id(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()[:12]


def load_pdf_pages(file_path: Path, filename: str | None = None) -> list[PageRecord]:
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise InvalidPDFError(f"File PDF tidak ditemukan: {path}")

    doc_name = filename or path.name
    if path.suffix.lower() != ".pdf":
        raise InvalidPDFError(f"Ekstensi file bukan PDF: {doc_name}")

    doc_id = compute_document_id(path)
    uploaded_at = datetime.now(timezone.utc).isoformat()

    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise InvalidPDFError(f"Gagal membuka PDF '{doc_name}': {exc}") from exc

    try:
        if doc.needs_pass:
            raise EncryptedPDFError(f"PDF '{doc_name}' terproteksi password.")

        if len(doc) == 0:
            raise EmptyOrScannedPDFError(f"PDF '{doc_name}' tidak memiliki halaman.")

        records: list[PageRecord] = []
        non_empty_pages = 0

        for page_num, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            cleaned = clean_page_text(raw_text)
            if cleaned:
                non_empty_pages += 1

            records.append(
                PageRecord(
                    document_id=doc_id,
                    filename=doc_name,
                    page=page_num,
                    uploaded_at=uploaded_at,
                    raw_text=raw_text,
                    clean_text=cleaned,
                    char_count=len(cleaned),
                )
            )

        if non_empty_pages == 0:
            raise EmptyOrScannedPDFError(
                f"PDF '{doc_name}' kosong atau berbasis scan (tidak ada teks yang bisa diekstrak)."
            )

        return records
    finally:
        doc.close()
