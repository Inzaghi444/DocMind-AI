from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.processing.chunker import TextChunk, chunk_pages


def make_page(text: str, page: int = 1, doc_id: str = "doc1") -> dict:
    return {
        "document_id": doc_id,
        "filename": "contoh.pdf",
        "page": page,
        "clean_text": text,
    }


def make_unique_text(word_count: int) -> str:
    words: list[str] = []
    for i in range(word_count):
        word = f"kata{i:05d}"
        if i % 19 == 18:
            word += "."
        words.append(word)
    return " ".join(words)


def assert_full_coverage(test: unittest.TestCase, text: str, chunks: list[TextChunk]) -> None:
    """Setiap karakter teks harus tercakup chunk, tanpa celah antar chunk."""
    normalized = " ".join(text.split()).strip()
    prev_end = 0
    for i, chunk in enumerate(chunks):
        idx = normalized.find(chunk.text)
        test.assertNotEqual(idx, -1, f"chunk {i} bukan substring teks asli")
        test.assertLessEqual(idx, prev_end, f"chunk {i} menyisakan celah teks")
        test.assertEqual(chunk.char_count, len(chunk.text))
        prev_end = idx + len(chunk.text)
    test.assertEqual(prev_end, len(normalized), "ekor teks tidak tercakup chunk")


class ChunkPagesTest(unittest.TestCase):
    def test_long_page_covered_without_gaps(self) -> None:
        text = make_unique_text(1200)
        chunks = chunk_pages([make_page(text)])

        self.assertGreater(len(chunks), 5)
        assert_full_coverage(self, text, chunks)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 1800)

    def test_regression_short_block_between_sentences(self) -> None:
        # Pola yang dulu menghilangkan blok teks: blok A ~1100 karakter,
        # lalu blok B dan C yang panjang.
        text = (
            " ".join(f"awal{i:04d}" for i in range(120))
            + ". "
            + " ".join(f"tengah{i:04d}" for i in range(200))
            + ". "
            + " ".join(f"akhir{i:04d}" for i in range(200))
            + "."
        )
        chunks = chunk_pages([make_page(text)])

        self.assertGreater(len(chunks), 1)
        assert_full_coverage(self, text, chunks)

    def test_consecutive_chunks_overlap(self) -> None:
        text = make_unique_text(800)
        chunks = chunk_pages([make_page(text)])
        normalized = " ".join(text.split()).strip()

        prev_end = 0
        for chunk in chunks:
            idx = normalized.find(chunk.text)
            if prev_end:
                self.assertGreaterEqual(prev_end - idx, 300 - 2)
            prev_end = idx + len(chunk.text)

    def test_tail_shorter_than_min_chars_is_merged(self) -> None:
        text = " ".join(f"kata{i:03d}" for i in range(14))  # 111 karakter
        chunks = chunk_pages(
            [make_page(text)],
            chunk_chars=100,
            overlap_chars=0,
            min_chars=20,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, text)

    def test_short_page_emits_single_chunk(self) -> None:
        text = "Dokumen singkat."
        chunks = chunk_pages([make_page(text)])

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, text)
        self.assertEqual(chunks[0].chunk_id, "doc1_p1_c0")

    def test_multi_page_ids_and_indexes(self) -> None:
        pages = [
            make_page(make_unique_text(400), page=1),
            make_page("   \n  ", page=2),
            make_page(make_unique_text(400), page=3),
        ]
        chunks = chunk_pages(pages)

        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))
        for page in (1, 3):
            ids = [c.chunk_id for c in chunks if c.page_number == page]
            self.assertTrue(ids)
            self.assertEqual(ids, [f"doc1_p{page}_c{i}" for i in range(len(ids))])

    def test_invalid_params_raise(self) -> None:
        with self.assertRaises(ValueError):
            chunk_pages([], chunk_chars=1800, overlap_chars=1800)
        with self.assertRaises(ValueError):
            chunk_pages([], chunk_chars=1800, overlap_chars=-1)
        with self.assertRaises(ValueError):
            chunk_pages([], chunk_chars=0, overlap_chars=0)

    def test_long_document_terminates(self) -> None:
        text = make_unique_text(5000)
        chunks = chunk_pages([make_page(text)])

        self.assertGreater(len(chunks), 20)
        assert_full_coverage(self, text, chunks)


if __name__ == "__main__":
    unittest.main()
