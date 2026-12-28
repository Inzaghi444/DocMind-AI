from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("run_eval", ROOT / "evaluation" / "run_eval.py")
assert _spec and _spec.loader
run_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_eval)


class CitationParsingTest(unittest.TestCase):
    def test_single_citation(self) -> None:
        self.assertEqual(run_eval.extract_cited_pages("Jawab [p.1]."), [1])

    def test_multiple_citations_and_order(self) -> None:
        answer = "Klaim [p.2] lalu [p.1] dan [p.2, p.3] serta [P.4]."
        self.assertEqual(run_eval.extract_cited_pages(answer), [2, 1, 3, 4])

    def test_no_citation(self) -> None:
        self.assertEqual(run_eval.extract_cited_pages("Tanpa sitasi."), [])

    def test_other_brackets_ignored(self) -> None:
        self.assertEqual(run_eval.extract_cited_pages("Lihat [catatan] dan [hal 2]."), [])


class RefusalDetectionTest(unittest.TestCase):
    def test_exact_refusal_phrase(self) -> None:
        self.assertTrue(
            run_eval.is_refusal("Informasi tersebut tidak ditemukan di dokumen.")
        )

    def test_other_refusal_wording(self) -> None:
        self.assertTrue(run_eval.is_refusal("Hal itu tidak disebutkan dalam dokumen."))
        self.assertTrue(run_eval.is_refusal("Tidak ada informasi mengenai itu."))

    def test_regular_answer_is_not_refusal(self) -> None:
        self.assertFalse(run_eval.is_refusal("Java compiler mengubah kode menjadi bytecode [p.1]."))


if __name__ == "__main__":
    unittest.main()
