"""Lab 2, task 3-4: fixed-size chunking with overlap, saved as JSONL.

Chunks are `chunk_size` words long and consecutive chunks share `overlap` words (15 % for 200/30).
The title is not part of the chunk text but is stored in the metadata and prepended at embedding
time, so that a second chunk of a long abstract still "knows" which paper it belongs to.

Every chunk keeps: chunk_id (stable global id "<arxiv id>#<n>"), doc_id, chunk_index, n_chunks,
title, text, n_words, start_word, url, published.

Usage:  python -m src.ingest.chunk
"""
from src.config import SETTINGS, read_jsonl, write_jsonl


def split_words(words: list, size: int, overlap: int) -> list:
    """Return (start, end) word spans; the last span is merged into the previous one if it is short."""
    step = size - overlap
    spans, start = [], 0
    while True:
        end = min(start + size, len(words))
        spans.append((start, end))
        if end == len(words):
            break
        start += step
    # a tail shorter than the overlap adds nothing new beyond a few words: merge it
    if len(spans) > 1 and spans[-1][1] - spans[-1][0] <= overlap + 20:
        spans[-2] = (spans[-2][0], spans[-1][1])
        spans.pop()
    return spans


def main():
    cfg, ch = SETTINGS["corpus"], SETTINGS["chunking"]
    docs = read_jsonl(cfg["clean_path"])
    chunks = []
    for d in docs:
        words = d["text"].split()
        spans = split_words(words, ch["chunk_size"], ch["overlap"])
        for i, (a, b) in enumerate(spans):
            chunks.append({"chunk_id": f"{d['doc_id']}#{i}", "doc_id": d["doc_id"], "chunk_index": i,
                           "n_chunks": len(spans), "title": d["title"], "text": " ".join(words[a:b]),
                           "n_words": b - a, "start_word": a, "url": d["url"], "published": d["published"]})
    n = write_jsonl(cfg["chunks_path"], chunks)
    multi = sum(1 for c in chunks if c["chunk_index"] == 1)
    print(f"{len(docs)} documents -> {n} chunks ({multi} documents split into 2+ chunks)")


if __name__ == "__main__":
    main()
