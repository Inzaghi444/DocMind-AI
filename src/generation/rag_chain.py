from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any
from urllib.request import Request, urlopen

from src.retrieval.retriever import DocMindRetriever, RetrievedChunk

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5:3b-instruct-q4_K_M"

SYSTEM_PROMPT = """Kamu adalah asisten tanya-jawab dokumen lokal DocMind-AI.
Aturan ketat:
1. Jawab HANYA berdasarkan konteks chunk yang diberikan.
2. Cantumkan sitasi halaman di akhir klaim, contoh: [p.1].
3. Jika informasi tidak ada di konteks, jawab tegas: "Informasi tersebut tidak ditemukan di dokumen."
4. Jangan mengarang jawaban atau memakai pengetahuan di luar konteks."""


@dataclass
class RAGResponse:
    answer: str
    sources: list[RetrievedChunk]
    model: str


def _build_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(
            f"[Sumber {i} | {c.source_file} | p.{c.page_number} | {c.chunk_id}]\n{c.text}"
        )
    return "\n\n".join(blocks)


class DocMindRAGChain:
    def __init__(
        self,
        retriever: DocMindRetriever,
        *,
        model: str = DEFAULT_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        num_ctx: int = 2048,
        temperature: float = 0.2,
        timeout_sec: int = 120,
    ) -> None:
        self.retriever = retriever
        self.model = model
        self.ollama_url = ollama_url.rstrip("/")
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.timeout_sec = timeout_sec

    def _generate_ollama(self, prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "system": SYSTEM_PROMPT,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": self.temperature,
            },
        }
        req = Request(
            url=f"{self.ollama_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("response", "")).strip()

    def ask(
        self,
        question: str,
        *,
        top_k: int = 3,
        document_id: str | None = None,
    ) -> RAGResponse:
        chunks = self.retriever.retrieve(
            question,
            top_k=top_k,
            document_id=document_id,
        )
        if not chunks:
            return RAGResponse(
                answer="Informasi tersebut tidak ditemukan di dokumen.",
                sources=[],
                model=self.model,
            )

        context = _build_context(chunks)
        prompt = f"Konteks:\n{context}\n\nPertanyaan: {question}\n\nJawaban:"
        answer = self._generate_ollama(prompt)
        return RAGResponse(answer=answer, sources=chunks, model=self.model)
