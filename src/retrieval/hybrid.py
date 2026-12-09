"""Hybrid retrieval: Reciprocal Rank Fusion of dense and BM25 results (Lab 4, task 3).

RRF(d) = sum_i 1 / (k + rank_i(d)),  k = 60 (Cormack et al., 2009). Each retriever contributes its top
`candidates` results; a document missing from one list simply gets no contribution from it.
"""
from src.config import SETTINGS
from src.retrieval.bm25 import bm25_search
from src.retrieval.dense import dense_search

RCFG = SETTINGS["retrieval"]


def rrf(result_lists: list, k: int = RCFG["rrf_k"]) -> list:
    fused, info = {}, {}
    for results in result_lists:
        for h in results:
            fused[h["chunk_id"]] = fused.get(h["chunk_id"], 0.0) + 1.0 / (k + h["rank"])
            info.setdefault(h["chunk_id"], h)
    order = sorted(fused, key=lambda c: -fused[c])
    return [dict(info[c], score=round(fused[c], 5), rank=r) for r, c in enumerate(order, 1)]


def hybrid_search(query: str, k: int = RCFG["top_k"], candidates: int = RCFG["candidates"]) -> list:
    dense = dense_search(query, candidates)
    sparse = bm25_search(query, candidates)
    out = rrf([dense, sparse])[:k]
    dr = {h["chunk_id"]: h["rank"] for h in dense}
    sr = {h["chunk_id"]: h["rank"] for h in sparse}
    for h in out:
        h["dense_rank"], h["bm25_rank"] = dr.get(h["chunk_id"]), sr.get(h["chunk_id"])
    return out


def search(query: str, k: int = RCFG["top_k"], method: str = "hybrid") -> list:
    if method == "dense":
        return dense_search(query, k)
    if method == "bm25":
        return bm25_search(query, k)
    return hybrid_search(query, k)
