"""Sparse retrieval with BM25 (Lab 4, task 2). The index lives in memory: ~3-4 thousand chunks build in < 1 s."""
import re

from rank_bm25 import BM25Okapi

from src.config import SETTINGS, read_jsonl
from src.ingest.stats import STOP

_bm25 = None
_chunks = None


def tokenize(text: str) -> list:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9\-]*", text.lower()) if w not in STOP]


def _load():
    global _bm25, _chunks
    if _bm25 is None:
        _chunks = read_jsonl(SETTINGS["corpus"]["chunks_path"])
        _bm25 = BM25Okapi([tokenize(c["title"] + " " + c["text"]) for c in _chunks])   # k1=1.5, b=0.75
    return _bm25, _chunks


def bm25_search(query: str, k: int = 5) -> list:
    bm25, chunks = _load()
    scores = bm25.get_scores(tokenize(query))
    order = scores.argsort()[::-1][:k]
    return [{"chunk_id": chunks[i]["chunk_id"], "score": round(float(scores[i]), 3), "rank": r,
             "title": chunks[i]["title"], "text": chunks[i]["text"], "doc_id": chunks[i]["doc_id"],
             "url": chunks[i]["url"]} for r, i in enumerate(order, 1)]
