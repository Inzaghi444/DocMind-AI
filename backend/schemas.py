from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=8)
    document_id: str | None = None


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
