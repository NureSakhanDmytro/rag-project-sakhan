"""Lab 5, task 2: run the RAG system on tests/gold-set.jsonl and report aggregate metrics.

Metrics
  recall@5 (hit)       share of positive queries with at least one relevant chunk in the top 5 (hybrid / dense)
  coverage@5           for complex queries: share of their relevant chunks found in the top 5
  valid citations      share of non-refused answers that satisfy the citation contract (status "answered")
  grounded citations   share of answered positive queries that cite at least one gold-relevant chunk
  correct refusals     share of negative queries the system refused
  false refusals       share of positive queries the system refused
  answer correctness   simple: every keyword group appears in the answer; complex: >= 2 distinct
                       expected method names appear (an automatic, approximate check)

Usage:  python -m src.eval.evaluate  ->  reports/lab-5/gold_results.json
"""
import json
import time

from src.config import path, read_jsonl
from src.rag import ask
from src.retrieval.dense import dense_search
from src.retrieval.hybrid import hybrid_search


def correct(item: dict, answer: str) -> bool:
    a = answer.lower()
    if item["type"] == "simple":
        return all(any(k in a for k in group) for group in item["keywords"])
    if item["type"] == "complex":
        return sum(1 for n in item["names"] if n in a) >= item["min_names"]
    return False


def main():
    gold = read_jsonl("tests/gold-set.jsonl")
    rows = []
    t0 = time.time()
    for it in gold:
        rel = set(it["relevant_chunk_ids"])
        h5 = [h["chunk_id"] for h in hybrid_search(it["query"], 5)]
        d5 = [h["chunk_id"] for h in dense_search(it["query"], 5)]
        r = ask(it["query"])
        cited = [c["chunk_id"] for c in r["citations"]]
        row = {"id": it["id"], "type": it["type"], "query": it["query"], "status": r["status"],
               "answer": r["answer"], "cited": cited, "attempts": len(r["attempts"]),
               "hybrid_top5": h5, "dense_top5": d5,
               "hit5_hybrid": bool(rel & set(h5)) if rel else None,
               "hit5_dense": bool(rel & set(d5)) if rel else None,
               "coverage5_hybrid": round(len(rel & set(h5)) / len(rel), 3) if rel else None,
               "grounded": bool(rel & set(cited)) if rel and r["status"] != "refused" else None,
               "correct": (r["status"] == "refused") if it["type"] == "negative" else
                          (r["status"] != "refused" and correct(it, r["answer"]))}
        rows.append(row)
        print(f"{it['id']:4} {it['type']:8} {r['status']:9} hit={row['hit5_hybrid']} grounded={row['grounded']} "
              f"correct={row['correct']}  {r['answer'][:90]!r}", flush=True)

    pos = [r for r in rows if r["type"] != "negative"]
    neg = [r for r in rows if r["type"] == "negative"]
    cpx = [r for r in rows if r["type"] == "complex"]
    nonref = [r for r in rows if r["status"] != "refused"]
    answered_pos = [r for r in pos if r["status"] != "refused"]
    share = lambda xs, f: round(sum(1 for x in xs if f(x)) / len(xs), 3) if xs else None
    metrics = {
        "n": len(rows), "n_simple": len(pos) - len(cpx), "n_complex": len(cpx), "n_negative": len(neg),
        "recall@5_hybrid": share(pos, lambda r: r["hit5_hybrid"]),
        "recall@5_dense": share(pos, lambda r: r["hit5_dense"]),
        "recall@5_hybrid_complex": share(cpx, lambda r: r["hit5_hybrid"]),
        "coverage@5_hybrid_complex": round(sum(r["coverage5_hybrid"] for r in cpx) / len(cpx), 3),
        "valid_citation_share": share(nonref, lambda r: r["status"] == "answered"),
        "grounded_citation_share": share(answered_pos, lambda r: r["grounded"]),
        "correct_refusals": share(neg, lambda r: r["status"] == "refused"),
        "false_refusals": share(pos, lambda r: r["status"] == "refused"),
        "answer_correct_simple": share([r for r in pos if r["type"] == "simple"], lambda r: r["correct"]),
        "answer_correct_complex": share(cpx, lambda r: r["correct"]),
        "retries": sum(1 for r in rows if r["attempts"] > 1),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    path("reports/lab-5/gold_results.json").write_text(
        json.dumps({"metrics": metrics, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
