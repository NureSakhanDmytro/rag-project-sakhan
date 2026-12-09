"""Lab 3, tasks 2-3: encode every chunk and build a persistent Chroma (HNSW) index with chunk metadata.

The vectors are also saved to index/vectors.npy (+ ids) so that exact (brute-force) search can be used as a
reference when the HNSW parameters are tuned (see src.eval.recall).

Usage:  python -m src.index.build_index [--m 16 --construction-ef 200]
"""
import argparse
import json
import shutil
import time

import chromadb
import numpy as np

from src.config import ROOT, SETTINGS, path, read_jsonl
from src.index.embedder import chunk_text_for_embedding, embed


def dir_size(p) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def build(m: int, construction_ef: int, search_ef: int, vectors=None, chunks=None, db_path=None, verbose=True):
    icfg = SETTINGS["index"]
    chunks = chunks if chunks is not None else read_jsonl(SETTINGS["corpus"]["chunks_path"])
    if vectors is None:
        t0 = time.time()
        vectors = embed([chunk_text_for_embedding(c) for c in chunks])
        if verbose:
            print(f"embedded {len(chunks)} chunks in {time.time() - t0:.1f} s, dim={vectors.shape[1]}")
        np.save(path("index/vectors.npy"), vectors)
        path("index/vector_ids.json").write_text(json.dumps([c["chunk_id"] for c in chunks]), encoding="utf-8")
    db = ROOT / (db_path or icfg["path"])
    if db.exists():
        shutil.rmtree(db)
    client = chromadb.PersistentClient(path=str(db))
    col = client.create_collection(icfg["collection"], configuration={"hnsw": {
        "space": icfg["space"], "max_neighbors": m, "ef_construction": construction_ef, "ef_search": search_ef}})
    t0 = time.time()
    for i in range(0, len(chunks), 1000):
        part = chunks[i:i + 1000]
        col.add(ids=[c["chunk_id"] for c in part], embeddings=vectors[i:i + 1000].tolist(),
                documents=[c["text"] for c in part],
                metadatas=[{k: c[k] for k in ("doc_id", "chunk_index", "n_chunks", "title", "url", "published",
                                               "n_words")} for c in part])
    if verbose:
        print(f"indexed {col.count()} vectors in {time.time() - t0:.1f} s "
              f"(M={m}, construction_ef={construction_ef}, search_ef={search_ef})")
    return col, vectors


def main():
    icfg = SETTINGS["index"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=icfg["hnsw_m"])
    ap.add_argument("--construction-ef", type=int, default=icfg["hnsw_construction_ef"])
    ap.add_argument("--search-ef", type=int, default=icfg["hnsw_search_ef"])
    a = ap.parse_args()
    col, vectors = build(a.m, a.construction_ef, a.search_ef)
    stats = {"vectors": col.count(), "dimension": int(vectors.shape[1]), "embedding_model": SETTINGS["embedding"]["model"],
             "store": "Chroma (HNSW)", "hnsw": {"M": a.m, "construction_ef": a.construction_ef, "search_ef": a.search_ef},
             "disk_bytes_chroma": dir_size(ROOT / icfg["path"]),
             "disk_bytes_vectors_npy": (ROOT / "index/vectors.npy").stat().st_size}
    path("reports/lab-3/index_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
