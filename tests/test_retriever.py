from __future__ import annotations

import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.retriever import DocMindRetriever


class FakeEmbedder:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self._guard = threading.Lock()
        self.active = 0
        self.max_active = 0

    def _vector(self, text: str) -> list[float]:
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        if self.delay:
            time.sleep(self.delay)
        try:
            raw = np.array(
                [len(text) % 7 + 1.0, 1.0, (sum(map(ord, text)) % 5) + 1.0, 0.5],
                dtype=np.float32,
            )
            return (raw / np.linalg.norm(raw)).tolist()
        finally:
            with self._guard:
                self.active -= 1

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.asarray([self._vector(t) for t in texts], dtype=np.float32)

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        return np.asarray([self._vector(q) for q in queries], dtype=np.float32)


class FixedEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.asarray([self.vectors[t] for t in texts], dtype=np.float32)

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        return np.asarray([self.vectors[q] for q in queries], dtype=np.float32)


def make_chunk(chunk_id: str, document_id: str, text: str, index: int = 0) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "source_file": f"{document_id}.pdf",
        "page_number": 1,
        "chunk_index": index,
        "text": text,
    }


class DocMindRetrieverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.chroma_dir = Path(tempfile.mkdtemp(prefix="docmind-chroma-"))
        self.addCleanup(shutil.rmtree, self.chroma_dir, True)
        self.embedder = FakeEmbedder()
        self.retriever = DocMindRetriever(chroma_dir=self.chroma_dir, embedder=self.embedder)

    def test_empty_collection_returns_no_results(self) -> None:
        self.assertEqual(self.retriever.count(), 0)
        self.assertEqual(self.retriever.retrieve("apa saja"), [])

    def test_upsert_retrieve_and_filter_by_document(self) -> None:
        chunks = [
            make_chunk("a_p1_c0", "doc-a", "alpha satu dua", 0),
            make_chunk("a_p1_c1", "doc-a", "alpha tiga empat", 1),
            make_chunk("b_p1_c0", "doc-b", "beta lima enam", 0),
        ]
        self.assertEqual(self.retriever.upsert_chunks(chunks), 3)
        self.assertEqual(self.retriever.count(), 3)

        results = self.retriever.retrieve("alpha", top_k=5)
        self.assertEqual(len(results), 3)

        filtered = self.retriever.retrieve("alpha", top_k=5, document_id="doc-b")
        self.assertEqual([r.chunk_id for r in filtered], ["b_p1_c0"])
        self.assertEqual(filtered[0].document_id, "doc-b")
        self.assertEqual(filtered[0].source_file, "doc-b.pdf")

    def test_upsert_empty_is_noop(self) -> None:
        self.assertEqual(self.retriever.upsert_chunks([]), 0)
        self.assertEqual(self.retriever.count(), 0)

    def test_min_similarity_filters_weak_matches(self) -> None:
        self.retriever.embedder = FixedEmbedder(
            {
                "isi relevan": [1.0, 0.0],
                "isi lemah": [0.0, 1.0],
                "query": [1.0, 0.0],
            }
        )
        self.retriever.upsert_chunks(
            [
                make_chunk("rel", "doc-a", "isi relevan"),
                make_chunk("weak", "doc-b", "isi lemah"),
            ]
        )

        self.assertEqual(
            [r.chunk_id for r in self.retriever.retrieve("query", top_k=5)],
            ["rel"],
        )
        all_results = self.retriever.retrieve("query", top_k=5, min_similarity=0.0)
        self.assertEqual({r.chunk_id for r in all_results}, {"rel", "weak"})

    def test_delete_document_removes_only_its_chunks(self) -> None:
        self.retriever.upsert_chunks(
            [
                make_chunk("a1", "doc-a", "alpha"),
                make_chunk("a2", "doc-a", "beta"),
                make_chunk("b1", "doc-b", "gamma"),
            ]
        )

        self.assertEqual(self.retriever.delete_document("doc-a"), 2)
        self.assertEqual(self.retriever.count(), 1)
        self.assertEqual(self.retriever.delete_document("doc-a"), 0)
        remaining = self.retriever.retrieve("gamma", top_k=5, min_similarity=0.0)
        self.assertEqual([r.chunk_id for r in remaining], ["b1"])

    def test_list_documents_aggregates_by_document_id(self) -> None:
        self.retriever.upsert_chunks(
            [
                {**make_chunk("a1", "doc-a", "text1", 0), "page_number": 1},
                {**make_chunk("a2", "doc-a", "text2", 1), "page_number": 1},
                {**make_chunk("a3", "doc-a", "text3", 2), "page_number": 2},
                {**make_chunk("b1", "doc-b", "text4", 0), "page_number": 1},
            ]
        )
        docs = self.retriever.list_documents()
        self.assertEqual(len(docs), 2)
        
        doc_a = next((d for d in docs if d["document_id"] == "doc-a"), None)
        self.assertIsNotNone(doc_a)
        self.assertEqual(doc_a["source_file"], "doc-a.pdf")
        self.assertEqual(doc_a["pages"], 2)
        self.assertEqual(doc_a["chunks"], 3)

        doc_b = next((d for d in docs if d["document_id"] == "doc-b"), None)
        self.assertIsNotNone(doc_b)
        self.assertEqual(doc_b["chunks"], 1)
        self.assertEqual(doc_b["pages"], 1)

    def test_list_documents_sorts_by_name_then_id(self) -> None:
        self.retriever.upsert_chunks(
            [
                {**make_chunk("z1", "zzz", "text"), "source_file": "zebra.pdf"},
                {**make_chunk("a1", "aaa", "text"), "source_file": "alpha.pdf"},
                {**make_chunk("b1", "bbb", "text"), "source_file": "beta.pdf"},
            ]
        )
        docs = self.retriever.list_documents()
        self.assertEqual(
            [d["source_file"] for d in docs],
            ["alpha.pdf", "beta.pdf", "zebra.pdf"],
        )

    def test_get_document_chunks_filters_orders_and_preserves_section(self) -> None:
        chunks = [
            {
                **make_chunk("a2", "doc-a", "isi kedua", 2),
                "section": "abstract",
            },
            make_chunk("a0", "doc-a", "isi pertama", 0),
            make_chunk("b0", "doc-b", "isi dokumen lain", 0),
        ]
        self.retriever.upsert_chunks(chunks)

        all_chunks = self.retriever.get_document_chunks("doc-a")
        self.assertEqual([c.chunk_id for c in all_chunks], ["a0", "a2"])
        self.assertEqual(all_chunks[1].section, "abstract")

        scored = self.retriever.get_document_chunks("doc-a", query="isi kedua")
        self.assertEqual([c.chunk_id for c in scored], ["a0", "a2"])
        self.assertTrue(all(0.0 <= c.similarity <= 1.0 for c in scored))
        self.assertTrue(all(c.distance == 1.0 - c.similarity for c in scored))
        self.assertEqual(self.retriever.get_document_chunks("tidak-ada"), [])

    def test_concurrent_retrieve_and_upsert_are_serialized(self) -> None:
        self.retriever.embedder = FakeEmbedder(delay=0.005)
        errors: list[BaseException] = []

        def worker(worker_id: int) -> None:
            try:
                for i in range(4):
                    self.retriever.upsert_chunks(
                        [
                            make_chunk(
                                f"w{worker_id}_c{i}",
                                f"doc-{worker_id}",
                                f"isi {worker_id} {i}",
                                i,
                            )
                        ]
                    )
                    self.retriever.retrieve(f"isi {worker_id} {i}", top_k=2)
            except BaseException as exc:  # pragma: no cover - hanya jika lock gagal
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(w,)) for w in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        self.assertEqual(self.retriever.embedder.max_active, 1)
        self.assertEqual(self.retriever.count(), 12)


if __name__ == "__main__":
    unittest.main()
