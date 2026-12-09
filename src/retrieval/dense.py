"""Dense retrieval over the Chroma index (Lab 3 task 4, Lab 4 task 1)."""
import chromadb

from src.config import ROOT, SETTINGS
from src.index.embedder import embed_query

_col = None


def collection():
    global _col
    if _col is None:
        icfg = SETTINGS["index"]
        _col = chromadb.PersistentClient(path=str(ROOT / icfg["path"])).get_collection(icfg["collection"])
    return _col


def dense_search(query: str, k: int = 5) -> list:
    """-> [{chunk_id, score (cosine similarity), rank, title, text, doc_id, url}]"""
    res = collection().query(query_embeddings=[embed_query(query).tolist()], n_results=k,
                             include=["documents", "metadatas", "distances"])
    out = []
    for r, (cid, doc, meta, dist) in enumerate(zip(res["ids"][0], res["documents"][0], res["metadatas"][0],
                                                   res["distances"][0]), 1):
        out.append({"chunk_id": cid, "score": round(1 - dist, 4), "rank": r, "title": meta["title"], "text": doc,
                    "doc_id": meta["doc_id"], "url": meta["url"]})
    return out
