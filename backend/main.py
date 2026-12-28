from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.schemas import AskRequest, AskResponse, IngestResponse, SourceItem
from src.generation.rag_chain import DEFAULT_MODEL, DocMindRAGChain
from src.processing.chunker import chunk_pages
from src.retrieval.retriever import DocMindRetriever

CHROMA_DIR = ROOT / "storage" / "chroma"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CHUNKS_DIR = ROOT / "data" / "chunks"

app = FastAPI(title="DocMind-AI API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

retriever = DocMindRetriever(chroma_dir=CHROMA_DIR)
rag_chain = DocMindRAGChain(retriever=retriever, model=DEFAULT_MODEL, num_ctx=2048, temperature=0.2)


def _extract_pdf_pages(pdf_path: Path, doc_id: str) -> list[dict[str, Any]]:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="PyMuPDF (fitz) belum terpasang di .venv untuk endpoint /ingest.",
        ) from exc

    pages: list[dict[str, Any]] = []
    with fitz.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            clean_text = " ".join(raw_text.split()).strip()
            pages.append(
                {
                    "document_id": doc_id,
                    "filename": pdf_path.name,
                    "page": idx,
                    "raw_text": raw_text,
                    "clean_text": clean_text,
                    "char_count": len(clean_text),
                }
            )
    return pages


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": rag_chain.model,
        "num_ctx": rag_chain.num_ctx,
        "chunks_in_chroma": retriever.collection.count(),
    }


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest) -> AskResponse:
    try:
        res = rag_chain.ask(
            payload.question,
            top_k=payload.top_k,
            document_id=payload.document_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gagal memanggil RAG chain: {exc}") from exc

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
async def ingest_pdf(file: UploadFile = File(...)) -> IngestResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Hanya file .pdf yang didukung.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="File PDF kosong.")

    doc_id = hashlib.sha256(content).hexdigest()[:12]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    safe_name = Path(file.filename).name
    pdf_path = RAW_DIR / safe_name
    pdf_path.write_bytes(content)

    pages = _extract_pdf_pages(pdf_path, doc_id)
    processed_path = PROCESSED_DIR / f"{doc_id}_{Path(safe_name).stem}.json"
    processed_path.write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")

    chunks = [c.__dict__ for c in chunk_pages(pages)]
    chunks_path = CHUNKS_DIR / f"{doc_id}_{Path(safe_name).stem}_chunks.json"
    chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    retriever.upsert_chunks(chunks)

    return IngestResponse(
        document_id=doc_id,
        source_file=safe_name,
        pages_extracted=len(pages),
        chunks_created=len(chunks),
        total_in_chroma=retriever.collection.count(),
    )
