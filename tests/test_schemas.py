from __future__ import annotations

import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.schemas import AskRequest


class AskRequestTest(unittest.TestCase):
    def test_strips_question(self) -> None:
        req = AskRequest(question="  halo dunia  ")
        self.assertEqual(req.question, "halo dunia")

    def test_rejects_blank_question(self) -> None:
        with self.assertRaises(ValidationError):
            AskRequest(question="   ")

    def test_rejects_too_long_question(self) -> None:
        with self.assertRaises(ValidationError):
            AskRequest(question="a" * 2001)

    def test_accepts_max_length_question(self) -> None:
        req = AskRequest(question="a" * 2000)
        self.assertEqual(len(req.question), 2000)

    def test_top_k_bounds(self) -> None:
        with self.assertRaises(ValidationError):
            AskRequest(question="halo", top_k=0)
        with self.assertRaises(ValidationError):
            AskRequest(question="halo", top_k=9)

    def test_rejects_too_long_document_id(self) -> None:
        with self.assertRaises(ValidationError):
            AskRequest(question="halo", document_id="x" * 65)


if __name__ == "__main__":
    unittest.main()
