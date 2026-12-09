"""Lab 4: retriever comparison (dense vs BM25 vs RRF) and end-to-end examples.

Usage:  python -m src.eval.lab4_demo  ->  reports/lab-4/retrievers.json, reports/lab-4/examples.json
"""
import json

from src.config import path
from src.rag import ask
from src.retrieval.bm25 import bm25_search
from src.retrieval.dense import dense_search
from src.retrieval.hybrid import hybrid_search

RETRIEVER_QUERIES = [
    "speeding up LLM inference with draft models",
    "FavaBench fine-grained hallucination benchmark",
    "Arabizi homograph attack sentiment",
    "how can models translate between spoken and sign languages",
    "making small language models better at math word problems",
]

E2E_QUERIES = [
    "What methods detect hallucinations in LLM outputs?",
    "Which model supports natural language generation for African languages, and how many languages does it cover?",
    "How can speculative decoding be accelerated?",
    "How can LLMs be defended against jailbreak attacks?",
    "How can the context window of an LLM be extended without fine-tuning?",
    "What is SelfExtend and what two kinds of attention does it use?",
    "Who won the 2022 FIFA World Cup?",
]


def short(hits):
    return [{"rank": h["rank"], "chunk_id": h["chunk_id"], "score": h["score"], "title": h["title"][:90]}
            for h in hits]


def main():
    comp = []
    for q in RETRIEVER_QUERIES:
        d, b, h = dense_search(q, 5), bm25_search(q, 5), hybrid_search(q, 5)
        comp.append({"query": q, "dense": short(d), "bm25": short(b), "hybrid": short(h),
                     "overlap_dense_bm25": len({x["chunk_id"] for x in d} & {x["chunk_id"] for x in b})})
        print(f"\n### {q}")
        for name, hits in (("dense", d), ("bm25", b), ("hybrid", h)):
            print(f"  {name}:")
            for x in hits:
                print(f"    {x['rank']}. {x['chunk_id']:14} {x['score']:<8} {x['title'][:70]}")
    path("reports/lab-4/retrievers.json").write_text(json.dumps(comp, indent=1, ensure_ascii=False), encoding="utf-8")

    ex = []
    for q in E2E_QUERIES:
        r = ask(q)
        ex.append(r)
        print(f"\n=== {q}\nstatus={r['status']} attempts={len(r['attempts'])} t={r['seconds']}\n{r['answer']}")
        for c in r["citations"]:
            print(f"   [{c['n']}] {c['chunk_id']} {c['title'][:70]}")
    path("reports/lab-4/examples.json").write_text(json.dumps(ex, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
