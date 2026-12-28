from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.generation.rag_chain import DEFAULT_NUM_CTX, DocMindRAGChain
from src.retrieval.retriever import DocMindRetriever

REFUSAL_MARKERS = (
    "tidak ditemukan",
    "tidak ada informasi",
    "tidak terdapat",
    "tidak disebutkan",
    "tidak memiliki informasi",
)

_CITATION_GROUP_RE = re.compile(r"\[([^\]]+)\]")
_PAGE_REF_RE = re.compile(r"p\.\s*(\d+)", re.IGNORECASE)


def extract_cited_pages(answer: str) -> list[int]:
    """Ambil semua nomor halaman dari sitasi, termasuk [p.1, p.2] dan [p.1][p.2]."""
    pages: list[int] = []
    for group in _CITATION_GROUP_RE.findall(answer):
        for raw in _PAGE_REF_RE.findall(group):
            page = int(raw)
            if page not in pages:
                pages.append(page)
    return pages


def is_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def main() -> None:
    eval_path = ROOT / "evaluation" / "eval_questions.json"
    questions = json.loads(eval_path.read_text(encoding="utf-8"))

    retriever = DocMindRetriever(chroma_dir=ROOT / "storage" / "chroma")
    rag = DocMindRAGChain(
        retriever=retriever,
        num_ctx=DEFAULT_NUM_CTX,
        temperature=0.2,
    )

    records = []
    for item in questions:
        t0 = time.perf_counter()
        res = rag.ask(item["question"], top_k=2)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        expected_pages = item["expected_pages"]
        cited_pages = extract_cited_pages(res.answer)
        refused = is_refusal(res.answer)
        citation_hit = (
            bool(set(cited_pages) & set(expected_pages)) if expected_pages else None
        )
        refusal_correct = refused == item["should_refuse"]
        if item["should_refuse"]:
            passed = refused
        else:
            passed = (not refused) and (citation_hit if citation_hit is not None else True)
        top_sim = round(res.sources[0].similarity, 4) if res.sources else 0.0

        records.append(
            {
                "id": item["id"],
                "question": item["question"],
                "should_refuse": item["should_refuse"],
                "refused": refused,
                "refusal_correct": refusal_correct,
                "expected_pages": expected_pages,
                "cited_pages": cited_pages,
                "citation_hit": citation_hit,
                "passed": passed,
                "top_similarity": top_sim,
                "latency_ms": elapsed_ms,
                "answer": res.answer,
            }
        )
        print(
            f"[{item['id']}] sim={top_sim:.4f} | {elapsed_ms}ms | "
            f"refused={refused} | cited={cited_pages} | passed={passed}"
        )

    answerable = [r for r in records if not r["should_refuse"]]
    refusal_items = [r for r in records if r["should_refuse"]]
    total = len(records)
    passed_count = sum(1 for r in records if r["passed"])
    summary = {
        "total": total,
        "passed": passed_count,
        "pass_rate": round(passed_count / total, 4) if total else 0.0,
        "refusal_accuracy": (
            round(
                sum(1 for r in refusal_items if r["refused"]) / len(refusal_items),
                4,
            )
            if refusal_items
            else None
        ),
        "false_refusal_rate": (
            round(sum(1 for r in answerable if r["refused"]) / len(answerable), 4)
            if answerable
            else None
        ),
        "citation_hit_rate": (
            round(
                sum(1 for r in answerable if r["citation_hit"]) / len(answerable),
                4,
            )
            if answerable
            else None
        ),
        "avg_latency_ms": (
            round(sum(r["latency_ms"] for r in records) / total, 1) if total else 0.0
        ),
    }

    out_dir = ROOT / "evaluation" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "rag_eval_baseline.json"
    out_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_file = out_dir / "rag_eval_summary.json"
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Summary: passed={passed_count}/{total} ({summary['pass_rate']:.1%}) | "
        f"refusal_accuracy={summary['refusal_accuracy']} | "
        f"false_refusal_rate={summary['false_refusal_rate']} | "
        f"citation_hit_rate={summary['citation_hit_rate']} | "
        f"avg_latency_ms={summary['avg_latency_ms']}"
    )
    print("Saved:", out_file)
    print("Saved:", summary_file)


if __name__ == "__main__":
    main()
