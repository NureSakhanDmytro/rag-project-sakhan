"""End-to-end RAG CLI (Lab 4, task 6).

Usage:
  python -m src.rag "What methods detect hallucinations in LLM outputs?"
  python -m src.rag "..." --method dense --json out.json
"""
import argparse
import json
import sys
import time

from src.config import SETTINGS
from src.generation.generate import answer
from src.retrieval.hybrid import search


def ask(question: str, method: str = "hybrid", k: int = SETTINGS["generation"]["context_chunks"]) -> dict:
    t0 = time.time()
    hits = search(question, k, method)
    t1 = time.time()
    result = answer(question, hits)
    result.update({"question": question, "retrieval_method": method,
                   "retrieved": [{"n": i, "chunk_id": h["chunk_id"], "title": h["title"], "score": h["score"],
                                  **({"dense_rank": h.get("dense_rank"), "bm25_rank": h.get("bm25_rank")}
                                     if method == "hybrid" else {})} for i, h in enumerate(hits, 1)],
                   "seconds": {"retrieval": round(t1 - t0, 2), "generation": round(time.time() - t1, 2)}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--method", choices=["hybrid", "dense", "bm25"], default="hybrid")
    ap.add_argument("--json", help="write the full structured result to this file")
    a = ap.parse_args()
    r = ask(a.question, a.method)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=1)
    print(f"Q: {r['question']}\nstatus: {r['status']}\n\n{r['answer']}\n")
    for c in r["citations"]:
        print(f"  [{c['n']}] {c['title']}  {c['url']}")
    if r["status"] == "uncertain":
        print("\n" + r["warning"], file=sys.stderr)


if __name__ == "__main__":
    main()
