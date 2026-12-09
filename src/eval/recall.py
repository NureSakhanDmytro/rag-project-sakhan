"""Lab 3, task 5: Recall@5 and Recall@10 on tests/eval-set.jsonl, plus a sweep over HNSW parameters.

A query counts as a hit at k when its relevant chunk is among the first k results (Recall@k = share of
queries with a hit). Exact (brute-force) cosine search over the same vectors is the upper bound for HNSW:
the sweep shows how close each (M, ef_search) setting gets to it.

Usage:  python -m src.eval.recall            -> reports/lab-3/recall.json
        python -m src.eval.recall --sweep    -> also rebuilds the index for each M and varies ef_search
"""
import argparse
import json
import time

import numpy as np

from src.config import ROOT, SETTINGS, path, read_jsonl
from src.index.embedder import embed


def recall_at(ranked: list, relevant: set, k: int) -> int:
    return int(any(r in relevant for r in ranked[:k]))


def evaluate(ranked_lists: list, relevants: list) -> dict:
    n = len(relevants)
    return {f"recall@{k}": round(sum(recall_at(r, rel, k) for r, rel in zip(ranked_lists, relevants)) / n, 3)
            for k in (1, 5, 10)}


def load_eval():
    rows = read_jsonl("tests/eval-set.jsonl")
    return rows, [set(r["relevant_chunk_ids"]) for r in rows]


def exact_search(qv: np.ndarray, vectors: np.ndarray, ids: list, k: int = 10) -> list:
    sims = vectors @ qv
    return [ids[i] for i in np.argsort(-sims)[:k]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    rows, rel = load_eval()
    qvecs = embed([r["query"] for r in rows])
    vectors = np.load(ROOT / "index/vectors.npy")
    ids = json.loads((ROOT / "index/vector_ids.json").read_text(encoding="utf-8"))
    out = {"n_queries": len(rows), "embedding_model": SETTINGS["embedding"]["model"]}

    exact = [exact_search(q, vectors, ids) for q in qvecs]
    out["exact"] = evaluate(exact, rel)

    from src.retrieval.dense import collection
    col = collection()

    def hnsw_ranked():
        res = col.query(query_embeddings=qvecs.tolist(), n_results=10, include=[])
        return res["ids"]

    out["hnsw_default"] = {"config": {k: v for k, v in col.configuration["hnsw"].items()
                                      if k in ("max_neighbors", "ef_construction", "ef_search")},
                           **evaluate(hnsw_ranked(), rel)}
    per_query = []
    hr = hnsw_ranked()
    for r, ranked, ex in zip(rows, hr, exact):
        per_query.append({"query": r["query"], "relevant": r["relevant_chunk_ids"],
                          "hnsw_top10": ranked, "rank": next((i + 1 for i, c in enumerate(ranked)
                                                              if c in set(r["relevant_chunk_ids"])), None),
                          "exact_rank": next((i + 1 for i, c in enumerate(ex)
                                              if c in set(r["relevant_chunk_ids"])), None)})
    out["per_query"] = per_query

    print("exact:", out["exact"], "hnsw:", out["hnsw_default"], flush=True)
    if a.sweep:
        from src.index.build_index import build
        chunks = read_jsonl(SETTINGS["corpus"]["chunks_path"])
        sweep = []
        for m in (4, 8, 16, 32):
            for ef in (10, 20, 50, 100, 200):
                # a fresh collection per setting (ef_search is part of the HNSW configuration at creation;
                # separate folders because Windows keeps the files of an open Chroma database locked)
                col2, _ = build(m, 100, ef, vectors=vectors, chunks=chunks,
                                db_path=f"index/sweep/m{m}_ef{ef}", verbose=False)
                t0 = time.time()
                res = col2.query(query_embeddings=qvecs.tolist(), n_results=10, include=[])
                dt = (time.time() - t0) / len(rows) * 1000
                ev = evaluate(res["ids"], rel)
                # agreement with exact search: share of the exact top-10 neighbours that HNSW also returns
                overlap = np.mean([len(set(h) & set(e)) / 10 for h, e in zip(res["ids"], exact)])
                sweep.append({"M": m, "ef_search": ef, **ev, "top10_overlap_with_exact": round(float(overlap), 3),
                              "ms_per_query": round(dt, 2)})
                print(sweep[-1], flush=True)
        out["sweep"] = sweep
    path("reports/lab-3/recall.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_query", "sweep")}, indent=1))
    for q in out["per_query"]:
        print(f"{q['rank']!s:>4} {q['exact_rank']!s:>4}  {q['query'][:80]}")


if __name__ == "__main__":
    main()
