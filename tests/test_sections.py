from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.generation.rag_chain import extract_page_reference, is_summary_question
from src.processing.sections import (
    SECTION_ABSTRACT,
    SECTION_INTRODUCTION,
    detect_section,
)


class DetectSectionTest(unittest.TestCase):
    def test_detects_indonesian_abstract_with_page_number(self) -> None:
        self.assertEqual(
            detect_section("iv ABSTRAK Indra Ramadhan, 50423620. KLASIFIKASI WEBSITE"),
            SECTION_ABSTRACT,
        )

    def test_detects_english_abstract(self) -> None:
        self.assertEqual(detect_section("v ABSTRACT This study"), SECTION_ABSTRACT)

    def test_detects_introduction_heading(self) -> None:
        self.assertEqual(
            detect_section("1 1. PENDAHULUAN 1.1. Latar Belakang"),
            SECTION_INTRODUCTION,
        )
        self.assertEqual(
            detect_section("1. INTRODUCTION The background"),
            SECTION_INTRODUCTION,
        )
        self.assertEqual(
            detect_section("BAB I PENDAHULUAN"),
            SECTION_INTRODUCTION,
        )

    def test_ignores_toc_and_front_matter(self) -> None:
        self.assertIsNone(
            detect_section("vii DAFTAR ISI ABSTRAK .....................................")
        )
        self.assertIsNone(detect_section("iii LEMBAR PENGESAHAN Judul Penulisan Ilmiah"))
        self.assertIsNone(detect_section("xi DAFTAR GAMBAR Gambar 1.1"))

    def test_ignores_chapter_overview_listing(self) -> None:
        text = (
            "7 1. BAB I Pendahuluan Bab ini menjelaskan latar belakang. "
            "2. BAB 2 Tinjauan Pustaka Bab ini memuat teori."
        )
        self.assertIsNone(detect_section(text))

    def test_empty_text(self) -> None:
        self.assertIsNone(detect_section(""))


class SummaryQuestionTest(unittest.TestCase):
    def test_detects_whole_document_summary_questions(self) -> None:
        for question in (
            "Apa inti dokumen?",
            "inti dokumen ini",
            "Apa isi dokumen ini?",
            "Ringkas dokumen ini",
            "Tolong buat ringkasan dokumen",
            "Summarize this document",
            "Dokumen ini tentang apa?",
            "Apa pokok bahasan laporan?",
        ):
            with self.subTest(question=question):
                self.assertTrue(is_summary_question(question))

    def test_ignores_page_or_chapter_scoped_questions(self) -> None:
        for question in (
            "Ringkas halaman 1",
            "Topik halaman 2?",
            "Apa inti bab 2?",
            "Ringkas bagian 1.2",
            "Apa isi halaman 4?",
        ):
            with self.subTest(question=question):
                self.assertFalse(is_summary_question(question))

    def test_ignores_unrelated_questions(self) -> None:
        self.assertFalse(is_summary_question("Apa yang tak dibahas?"))
        self.assertFalse(is_summary_question("Siapa penulis dokumen ini?"))


class ExtractPageReferenceTest(unittest.TestCase):
    def test_extracts_halaman_number(self) -> None:
        self.assertEqual(extract_page_reference("Ringkas halaman 20"), 20)
        self.assertEqual(extract_page_reference("jelaskan lebih detail halaman 20 menjelaskan apa saja"), 20)

    def test_extracts_page_variants(self) -> None:
        self.assertEqual(extract_page_reference("Apa isi page 15?"), 15)
        self.assertEqual(extract_page_reference("Ringkas hlm 7"), 7)
        self.assertEqual(extract_page_reference("Topik hlm. 3"), 3)
        self.assertEqual(extract_page_reference("Isi hal. 42"), 42)

    def test_handles_colon_separator(self) -> None:
        self.assertEqual(extract_page_reference("halaman: 10"), 10)
        self.assertEqual(extract_page_reference("page:5"), 5)

    def test_returns_none_when_no_reference(self) -> None:
        self.assertIsNone(extract_page_reference("Apa inti dokumen?"))
        self.assertIsNone(extract_page_reference("Ringkasan penelitian"))

    def test_ignores_zero_or_negative(self) -> None:
        self.assertIsNone(extract_page_reference("halaman 0"))

    def test_accepts_large_page_numbers(self) -> None:
        self.assertEqual(extract_page_reference("halaman 1234"), 1234)


if __name__ == "__main__":
    unittest.main()
