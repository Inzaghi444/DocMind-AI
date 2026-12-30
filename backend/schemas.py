from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=12)
    document_id: str | None = Field(default=None, max_length=64)

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Pertanyaan tidak boleh kosong.")
        return value


class SourceItem(BaseModel):
    chunk_id: str
    document_id: str
    source_file: str
    page_number: int
    chunk_index: int
    similarity: float
    distance: float
    snippet: str


class AskResponse(BaseModel):
    question: str
    answer: str
    model: str
    sources: list[SourceItem]


class IngestResponse(BaseModel):
    document_id: str
    source_file: str
    pages_extracted: int
    chunks_created: int
    total_in_chroma: int


class DeleteResponse(BaseModel):
    document_id: str
    deleted_chunks: int
    deleted_files: int


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "ollama"


class ModelListResponse(BaseModel):
    object: str = "list"
    data: list[ModelCard]


class DocumentItem(BaseModel):
    document_id: str
    source_file: str
    pages: int
    chunks: int
    uploaded_at: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentItem]
