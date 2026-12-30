from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Path as ApiPath, UploadFile
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.schemas import (
    AskRequest,
    AskResponse,
    DeleteResponse,
    DocumentItem,
    DocumentListResponse,
    IngestResponse,
    ModelCard,
    ModelListResponse,
    SourceItem,
)
from src.generation.rag_chain import (
    DEFAULT_MODEL,
    DEFAULT_NUM_CTX,
    DocMindRAGChain,
    OllamaResponseError,
    OllamaUnavailableError,
)
from src.ingestion.pdf_loader import (
    EmptyOrScannedPDFError,
    EncryptedPDFError,
    InvalidPDFError,
    compute_document_id,
    load_pdf_pages,
)
from src.processing.chunker import chunk_pages
from src.retrieval.retriever import DocMindRetriever

logger = logging.getLogger("docmind.api")

CHROMA_DIR = ROOT / "storage" / "chroma"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CHUNKS_DIR = ROOT / "data" / "chunks"

READ_CHUNK_SIZE = 1024 * 1024  # baca upload per 1 MB
MAX_UPLOAD_BYTES = int(os.getenv("DOCMIND_MAX_UPLOAD_MB", "20")) * 1024 * 1024
OLLAMA_NUM_CTX = int(os.getenv("DOCMIND_NUM_CTX", str(DEFAULT_NUM_CTX)))
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "DOCMIND_ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

app = FastAPI(title="DocMind-AI API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
    allow_credentials=False,
)

retriever = DocMindRetriever(chroma_dir=CHROMA_DIR)
rag_chain = DocMindRAGChain(
    retriever=retriever,
    model=DEFAULT_MODEL,
    num_ctx=OLLAMA_NUM_CTX,
    temperature=0.2,
)

# Serialisasi proses ingest (ekstraksi PDF, embedding, upsert) supaya beberapa
# upload bersamaan tidak membebani CPU/GPU dan tidak saling menimpa file.
_ingest_lock = threading.Lock()


def _ensure_data_dirs() -> None:
    for directory in (RAW_DIR, PROCESSED_DIR, CHUNKS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def _safe_stem(stem: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return (sanitized or "dokumen")[:60]


def _remove_stale_files(directory: Path, doc_id: str, keep: Path | None = None) -> int:
    """Hapus file milik `doc_id` di `directory` (kecuali `keep`)."""
    if not directory.exists():
        return 0
    removed = 0
    for path in directory.glob(f"{doc_id}_*"):
        if keep is not None and path == keep:
            continue
        if path.is_file():
            path.unlink(missing_ok=True)
            removed += 1
    return removed


def _save_upload_to_file(
    upload: UploadFile,
    dest: Path,
    max_bytes: int | None = None,
) -> int:
    """Stream isi upload ke `dest` sambil menegakkan batas ukuran file."""
    if max_bytes is None:
        max_bytes = MAX_UPLOAD_BYTES

    src = upload.file
    total = 0
    with dest.open("wb") as out:
        while True:
            block = src.read(READ_CHUNK_SIZE)
            if not block:
                break
            total += len(block)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Ukuran file melebihi batas {max_bytes / (1024 * 1024):g} MB.",
                )
            out.write(block)

    if total == 0:
        raise HTTPException(status_code=400, detail="File PDF kosong.")
    return total


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": rag_chain.model,
        "num_ctx": rag_chain.num_ctx,
        "chunks_in_chroma": retriever.count(),
        "ollama": rag_chain.check_ollama_health(),
    }


@app.get("/v1/models", response_model=ModelListResponse)
def list_models() -> ModelListResponse:
    """Alias kompatibel OpenAI untuk tool yang memindai `GET /v1/models`.

    Hanya daftar model; endpoint chat OpenAI (`/v1/chat/completions`) tidak
    disediakan. Jika Ollama tidak dapat dihubungi, daftar berisi model default.
    """
    names = rag_chain.list_ollama_models()
    if rag_chain.model and rag_chain.model not in names:
        names = [rag_chain.model, *names]
    return ModelListResponse(data=[ModelCard(id=name) for name in names])


@app.get("/documents", response_model=DocumentListResponse)
def list_documents() -> DocumentListResponse:
    """Daftar semua dokumen yang tersimpan di vector store.

    Mengembalikan `{document_id, source_file, pages, chunks, uploaded_at}` per doc.
    `uploaded_at` = mtime file PDF di `data/raw/` (ISO 8601 UTC), atau epoch 0
    bila file sudah dihapus.
    """
    docs = retriever.list_documents()
    for doc in docs:
        pdf_path = RAW_DIR / f"{doc['document_id']}_{doc['source_file']}"
        if not pdf_path.exists():
            # Fallback: cari file dengan prefix document_id (nama bisa beda)
            matches = list(RAW_DIR.glob(f"{doc['document_id']}_*.pdf"))
            pdf_path = matches[0] if matches else None

        if pdf_path and pdf_path.exists():
            mtime = pdf_path.stat().st_mtime
            doc["uploaded_at"] = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
        else:
            doc["uploaded_at"] = datetime.fromtimestamp(0, tz=timezone.utc).isoformat()

    return DocumentListResponse(
        documents=[DocumentItem(**doc) for doc in docs]
    )


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest) -> AskResponse:
    try:
        res = rag_chain.ask(
            payload.question,
            top_k=payload.top_k,
            document_id=payload.document_id,
        )
    except OllamaUnavailableError as exc:
        logger.warning("LLM lokal tidak dapat dihubungi: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="LLM lokal (Ollama) tidak dapat dihubungi. Pastikan Ollama berjalan.",
        ) from exc
    except OllamaResponseError as exc:
        logger.error("LLM lokal gagal merespons: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="LLM lokal gagal merespons permintaan.",
        ) from exc
    except Exception as exc:
        logger.exception("Gagal memproses pertanyaan")
        raise HTTPException(
            status_code=500,
            detail="Gagal memproses pertanyaan.",
        ) from exc

    sources = [
        SourceItem(
            chunk_id=s.chunk_id,
            document_id=s.document_id,
            source_file=s.source_file,
            page_number=s.page_number,
            chunk_index=s.chunk_index,
            similarity=round(s.similarity, 4),
            distance=round(s.distance, 4),
            snippet=s.text[:240],
        )
        for s in res.sources
    ]
    return AskResponse(
        question=payload.question,
        answer=res.answer,
        model=res.model,
        sources=sources,
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest_pdf(file: UploadFile = File(...)) -> IngestResponse:
    # Endpoint sinkron: FastAPI menjalankannya di threadpool sehingga proses
    # berat (ekstraksi PDF, embedding) tidak memblokir event loop.
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Hanya file .pdf yang didukung.")

    display_name = Path(file.filename).name
    original_stem = Path(display_name).stem
    if not display_name or not original_stem:
        raise HTTPException(status_code=400, detail="Nama file tidak valid.")
    safe_stem = _safe_stem(original_stem)

    _ensure_data_dirs()

    with _ingest_lock:
        tmp_path = RAW_DIR / f".upload-{uuid4().hex}.part"
        try:
            _save_upload_to_file(file, tmp_path)
            doc_id = compute_document_id(tmp_path)
            pdf_path = RAW_DIR / f"{doc_id}_{safe_stem}.pdf"
            _remove_stale_files(RAW_DIR, doc_id, keep=pdf_path)
            os.replace(tmp_path, pdf_path)
        finally:
            tmp_path.unlink(missing_ok=True)

        load_error: HTTPException | None = None
        try:
            records = load_pdf_pages(pdf_path, filename=display_name)
        except EncryptedPDFError as exc:
            load_error = HTTPException(status_code=422, detail=str(exc))
        except EmptyOrScannedPDFError as exc:
            load_error = HTTPException(status_code=422, detail=str(exc))
        except InvalidPDFError as exc:
            logger.warning("PDF tidak valid %s: %s", display_name, exc)
            load_error = HTTPException(status_code=400, detail="PDF tidak valid atau rusak.")
        except Exception:
            logger.exception("Gagal mengekstrak PDF %s", display_name)
            load_error = HTTPException(status_code=400, detail="PDF tidak dapat diproses.")

        if load_error is not None:
            # Dibersihkan di luar blok except: traceback PyMuPDF menahan file
            # handle sampai exception context dilepas (penting di Windows).
            try:
                pdf_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Gagal menghapus file PDF yang ditolak: %s", pdf_path)
            raise load_error

        pages = [asdict(record) for record in records]
        _remove_stale_files(PROCESSED_DIR, doc_id)
        processed_path = PROCESSED_DIR / f"{doc_id}_{safe_stem}.json"
        processed_path.write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")

        chunks = [asdict(c) for c in chunk_pages(pages)]
        _remove_stale_files(CHUNKS_DIR, doc_id)
        chunks_path = CHUNKS_DIR / f"{doc_id}_{safe_stem}_chunks.json"
        chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

        try:
            retriever.upsert_chunks(chunks)
        except Exception as exc:
            logger.exception("Gagal menyimpan chunk ke vector store untuk dokumen %s", doc_id)
            raise HTTPException(
                status_code=503,
                detail="Gagal menyimpan dokumen ke vector store.",
            ) from exc

        total_in_chroma = retriever.count()

    return IngestResponse(
        document_id=doc_id,
        source_file=display_name,
        pages_extracted=len(pages),
        chunks_created=len(chunks),
        total_in_chroma=total_in_chroma,
    )


@app.delete("/documents/{document_id}", response_model=DeleteResponse)
def delete_document(
    document_id: str = ApiPath(..., pattern=r"^[0-9a-f]{12}$"),
) -> DeleteResponse:
    with _ingest_lock:
        deleted_chunks = retriever.delete_document(document_id)
        deleted_files = sum(
            _remove_stale_files(directory, document_id)
            for directory in (RAW_DIR, PROCESSED_DIR, CHUNKS_DIR)
        )
        if deleted_chunks == 0 and deleted_files == 0:
            raise HTTPException(status_code=404, detail="Dokumen tidak ditemukan.")

    return DeleteResponse(
        document_id=document_id,
        deleted_chunks=deleted_chunks,
        deleted_files=deleted_files,
    )
