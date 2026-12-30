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
        self.reply = "Jawaban [p.1]"

    def _generate_ollama(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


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


class SummaryRouteTest(unittest.TestCase):
    def _make_retriever(self) -> "SummaryRetriever":
        return SummaryRetriever(
            [
                make_chunk("JUDUL PENELITIAN", page=1, chunk_id="doc_p1_c0"),
                make_chunk("vii DAFTAR ISI ABSTRAK ........", page=7, chunk_id="doc_p7_c0"),
                make_chunk(
                    "iv ABSTRAK Penelitian ini mengklasifikasikan website phishing.",
                    page=4,
                    chunk_id="doc_p4_c0",
                ),
                make_chunk(
                    "Hasil penelitian menunjukkan Random Forest terbaik.",
                    page=4,
                    chunk_id="doc_p4_c1",
                ),
                make_chunk(
                    "v ABSTRACT This study classifies phishing websites.",
                    page=5,
                    chunk_id="doc_p5_c0",
                ),
                make_chunk(
                    "1 1. PENDAHULUAN 1.1. Latar Belakang Perkembangan internet.",
                    page=14,
                    chunk_id="doc_p14_c0",
                ),
                make_chunk("Tabel hasil evaluasi model.", page=80, chunk_id="doc_p80_c0"),
            ],
            semantic=[make_chunk("Tabel hasil evaluasi model.", page=80, chunk_id="doc_p80_c0")],
        )

    def test_summary_question_uses_abstract_intro_and_title(self) -> None:
        retriever = self._make_retriever()
        chain = RecordingChain(retriever)  # type: ignore[arg-type]

        res = chain.ask("Apa inti dokumen?", document_id="doc")

        self.assertEqual(
            [c.chunk_id for c in res.sources],
            ["doc_p4_c0", "doc_p4_c1", "doc_p14_c0", "doc_p1_c0"],
        )
        self.assertEqual(len(chain.prompts), 1)
        prompt = chain.prompts[0]
        self.assertIn("iv ABSTRAK", prompt)
        self.assertIn("PENDAHULUAN", prompt)
        self.assertNotIn("DAFTAR ISI ABSTRAK", prompt)
        self.assertNotIn("v ABSTRACT", prompt)
        self.assertEqual(retriever.get_calls, [{"document_id": "doc", "query": "Apa inti dokumen?"}])

    def test_summary_route_works_when_semantic_retrieval_finds_nothing(self) -> None:
        retriever = self._make_retriever()
        retriever.chunks = []
        chain = RecordingChain(retriever)  # type: ignore[arg-type]

        res = chain.ask("ringkasan dokumen", document_id="doc")

        self.assertEqual(
            [c.chunk_id for c in res.sources],
            ["doc_p4_c0", "doc_p4_c1", "doc_p14_c0", "doc_p1_c0"],
        )
        self.assertTrue(all(s.similarity >= 0.25 for s in res.sources))

    def test_page_scoped_summary_question_uses_page_route(self) -> None:
        retriever = self._make_retriever()
        chain = RecordingChain(retriever)  # type: ignore[arg-type]

        res = chain.ask("Ringkas halaman 1", document_id="doc")

        # Jalur page memakai get_document_chunks, bukan retrieve biasa
        self.assertEqual(len(retriever.get_calls), 1)
        self.assertEqual(retriever.get_calls[0]["document_id"], "doc")
        self.assertEqual([c.chunk_id for c in res.sources], ["doc_p1_c0"])

    def test_summary_question_without_document_id_uses_plain_retrieval(self) -> None:
        retriever = self._make_retriever()
        chain = RecordingChain(retriever)  # type: ignore[arg-type]

        chain.ask("Apa inti dokumen?")

        self.assertEqual(retriever.get_calls, [])
        self.assertEqual(len(retriever.calls), 1)

    def test_document_without_abstract_or_intro_falls_back_to_retrieval(self) -> None:
        retriever = SummaryRetriever(
            [make_chunk("Tabel hasil evaluasi model.", page=80, chunk_id="doc_p80_c0")],
            semantic=[make_chunk("Tabel hasil evaluasi model.", page=80, chunk_id="doc_p80_c0")],
        )
        chain = RecordingChain(retriever)  # type: ignore[arg-type]

        res = chain.ask("Apa inti dokumen?", document_id="doc")

        self.assertEqual([c.chunk_id for c in res.sources], ["doc_p80_c0"])
        self.assertEqual(len(retriever.calls), 1)

    def test_refusal_answer_clears_sources(self) -> None:
        retriever = self._make_retriever()
        chain = RecordingChain(retriever)  # type: ignore[arg-type]
        chain.reply = "Informasi tersebut tidak ditemukan di dokumen."

        res = chain.ask("Siapa penulis dokumen ini?", document_id="doc")

        self.assertEqual(res.answer, "Informasi tersebut tidak ditemukan di dokumen.")
        self.assertEqual(res.sources, [])
        self.assertEqual(len(chain.prompts), 1)

    def test_summary_route_refusal_clears_sources(self) -> None:
        retriever = self._make_retriever()
        chain = RecordingChain(retriever)  # type: ignore[arg-type]
        chain.reply = "Informasi tersebut tidak ditemukan di dokumen."

        res = chain.ask("Apa inti dokumen?", document_id="doc")

        self.assertEqual(res.answer, "Informasi tersebut tidak ditemukan di dokumen.")
        self.assertEqual(res.sources, [])
        # Konteks struktural tetap dikirim ke model (prompt tidak kosong).
        self.assertEqual(len(chain.prompts), 1)
        self.assertIn("iv ABSTRAK", chain.prompts[0])

    def test_default_top_k_is_five(self) -> None:
        retriever = self._make_retriever()
        chain = RecordingChain(retriever)  # type: ignore[arg-type]

        chain.ask("Siapa penulis?", document_id="doc")

        self.assertEqual(retriever.calls[0]["top_k"], 5)


class PageRouteTest(unittest.TestCase):
    def _make_retriever(self) -> "SummaryRetriever":
        return SummaryRetriever(
            [
                make_chunk("Sampul dokumen.", page=1, chunk_id="doc_p1_c0"),
                make_chunk("iv ABSTRAK penelitian.", page=4, chunk_id="doc_p4_c0"),
                make_chunk("Hasil halaman 20 paragraf pertama.", page=20, chunk_id="doc_p20_c0"),
                make_chunk("Hasil halaman 20 paragraf kedua.", page=20, chunk_id="doc_p20_c1"),
                make_chunk("Daftar pustaka.", page=102, chunk_id="doc_p102_c0"),
            ]
        )

    def test_page_question_uses_only_that_page(self) -> None:
        retriever = self._make_retriever()
        chain = RecordingChain(retriever)  # type: ignore[arg-type]

        res = chain.ask("jelaskan lebih detail halaman 20 menjelaskan apa saja", document_id="doc")

        self.assertEqual([c.chunk_id for c in res.sources], ["doc_p20_c0", "doc_p20_c1"])
        self.assertIn("Hasil halaman 20", chain.prompts[0])
        self.assertNotIn("Daftar pustaka", chain.prompts[0])

    def test_page_question_without_document_id_uses_plain_retrieval(self) -> None:
        retriever = self._make_retriever()
        chain = RecordingChain(retriever)  # type: ignore[arg-type]

        chain.ask("Ringkas halaman 20")

        self.assertEqual(retriever.get_calls, [])
        self.assertEqual(len(retriever.calls), 1)

    def test_unknown_page_falls_back_to_plain_retrieval(self) -> None:
        retriever = self._make_retriever()
        chain = RecordingChain(retriever)  # type: ignore[arg-type]

        res = chain.ask("Ringkas halaman 99", document_id="doc")

        self.assertEqual(len(retriever.calls), 1)
        self.assertTrue(len(res.sources) > 0)

    def test_page_question_refusal_clears_sources(self) -> None:
        retriever = self._make_retriever()
        chain = RecordingChain(retriever)  # type: ignore[arg-type]
        chain.reply = "Informasi tersebut tidak ditemukan di dokumen."

        res = chain.ask("Ringkas halaman 20", document_id="doc")

        self.assertEqual(res.sources, [])


class SummaryRetriever(FakeRetriever):
    def __init__(
        self,
        document_chunks: list[RetrievedChunk],
        *,
        semantic: list[RetrievedChunk] | None = None,
    ) -> None:
        super().__init__(semantic if semantic is not None else document_chunks)
        self.document_chunks = document_chunks
        self.get_calls: list[dict] = []

    def get_document_chunks(self, document_id: str, *, query: str | None = None):
        self.get_calls.append({"document_id": document_id, "query": query})
        return self.document_chunks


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
