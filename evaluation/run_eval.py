from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.generation.rag_chain import DocMindRAGChain
from src.retrieval.retriever import DocMindRetriever


def main() -> None:
    eval_path = ROOT / "evaluation" / "eval_questions.json"
    questions = json.loads(eval_path.read_text(encoding="utf-8"))

    retriever = DocMindRetriever(chroma_dir=ROOT / "storage" / "chroma")
    rag = DocMindRAGChain(retriever=retriever, num_ctx=2048, temperature=0.2)

    records = []
    for item in questions:
        t0 = time.perf_counter()
        res = rag.ask(item["question"], top_k=2)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        cited_pages = [int(p) for p in re.findall(r"\[p\.(\d+)\]", res.answer)]
        refused = "tidak ditemukan" in res.answer.lower()
        top_sim = round(res.sources[0].similarity, 4) if res.sources else 0.0

        records.append(
            {
                "id": item["id"],
                "question": item["question"],
                "should_refuse": item["should_refuse"],
                "refused": refused,
                "expected_pages": item["expected_pages"],
                "cited_pages": cited_pages,
                "top_similarity": top_sim,
                "latency_ms": elapsed_ms,
                "answer": res.answer,
            }
        )
        print(
            f"[{item['id']}] sim={top_sim:.4f} | {elapsed_ms}ms | "
            f"refused={refused} | cited={cited_pages}"
        )

    out_dir = ROOT / "evaluation" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "rag_eval_baseline.json"
    out_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", out_file)


if __name__ == "__main__":
    main()
