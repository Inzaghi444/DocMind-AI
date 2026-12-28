from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.generation import rag_chain as rag_module
from src.generation.rag_chain import (
    DocMindRAGChain,
    _select_chunks,
)
from src.retrieval.retriever import RetrievedChunk


def make_chunk(text: str, page: int = 1, chunk_id: str = "doc_p1_c0") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc",
        source_file="contoh.pdf",
        page_number=page,
        chunk_index=0,
        text=text,
        distance=0.2,
        similarity=0.8,
    )


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def read(self) -> bytes:
        return self.body

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls: list[dict] = []

    def retrieve(self, query: str, *, top_k: int = 3, document_id=None, min_similarity=None):
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "document_id": document_id,
                "min_similarity": min_similarity,
            }
        )
        return self.chunks


class RecordingChain(DocMindRAGChain):
    def __init__(self, retriever: FakeRetriever, **kwargs) -> None:
        super().__init__(retriever=retriever, **kwargs)  # type: ignore[arg-type]
        self.prompts: list[str] = []

    def _generate_ollama(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "Jawaban [p.1]"


class ContextBudgetTest(unittest.TestCase):
    def test_select_chunks_keeps_all_when_within_budget(self) -> None:
        chunks = [make_chunk("a" * 100, chunk_id="c1"), make_chunk("b" * 100, chunk_id="c2")]
        selected = _select_chunks(chunks, max_context_chars=1000)
        self.assertEqual(selected, chunks)

    def test_select_chunks_drops_tail_to_fit_budget(self) -> None:
        chunks = [
            make_chunk("a" * 300, chunk_id="c1"),
            make_chunk("b" * 300, chunk_id="c2"),
            make_chunk("c" * 300, chunk_id="c3"),
        ]
        selected = _select_chunks(chunks, max_context_chars=900)
        self.assertEqual([c.chunk_id for c in selected], ["c1", "c2"])

    def test_select_chunks_truncates_when_first_block_too_big(self) -> None:
        chunks = [make_chunk("x" * 5000, chunk_id="c1"), make_chunk("y" * 100, chunk_id="c2")]
        selected = _select_chunks(chunks, max_context_chars=300)
        self.assertEqual(len(selected), 1)
        self.assertLessEqual(len(selected[0].text), 300)
        self.assertGreater(len(selected[0].text), 0)

    def test_ask_uses_budget_and_smaller_sources(self) -> None:
        chunks = [make_chunk("a" * 4000, chunk_id="c1"), make_chunk("b" * 4000, chunk_id="c2")]
        retriever = FakeRetriever(chunks)
        chain = RecordingChain(retriever, num_ctx=1024)

        res = chain.ask("pertanyaan singkat")

        self.assertEqual(len(chain.prompts), 1)
        self.assertEqual(len(res.sources), 1)
        self.assertLessEqual(len(res.sources[0].text), chain._context_char_budget("pertanyaan singkat"))
        self.assertEqual(res.sources[0].chunk_id, "c1")

    def test_ask_passes_min_similarity_to_retriever(self) -> None:
        retriever = FakeRetriever([make_chunk("abc")])
        chain = RecordingChain(retriever)

        chain.ask("halo", top_k=2, min_similarity=0.4)

        self.assertEqual(retriever.calls[0]["min_similarity"], 0.4)
        self.assertEqual(retriever.calls[0]["top_k"], 2)


class OllamaHealthTest(unittest.TestCase):
    def setUp(self) -> None:
        self.chain = DocMindRAGChain(
            retriever=FakeRetriever([]),  # type: ignore[arg-type]
            model="qwen2.5:3b-instruct-q4_K_M",
        )

    def test_health_reports_reachable_and_model_available(self) -> None:
        body = json.dumps(
            {
                "models": [
                    {"name": "qwen2.5:3b-instruct-q4_K_M"},
                    {"name": "llama3:8b"},
                ]
            }
        ).encode("utf-8")
        with patch.object(rag_module, "urlopen", return_value=FakeResponse(body)):
            result = self.chain.check_ollama_health()
        self.assertEqual(result, {"reachable": True, "model_available": True})

    def test_health_reports_model_missing(self) -> None:
        body = json.dumps({"models": [{"name": "llama3:8b"}]}).encode("utf-8")
        with patch.object(rag_module, "urlopen", return_value=FakeResponse(body)):
            result = self.chain.check_ollama_health()
        self.assertEqual(result, {"reachable": True, "model_available": False})

    def test_health_reports_unreachable(self) -> None:
        with patch.object(rag_module, "urlopen", side_effect=URLError("refused")):
            result = self.chain.check_ollama_health()
        self.assertEqual(result, {"reachable": False, "model_available": False})

    def test_health_reports_invalid_json(self) -> None:
        with patch.object(rag_module, "urlopen", return_value=FakeResponse(b"bukan json")):
            result = self.chain.check_ollama_health()
        self.assertEqual(result, {"reachable": False, "model_available": False})


if __name__ == "__main__":
    unittest.main()
