"""Lab 2, task 5: numbers for the data card (reports/lab-2/data-card.md).

Usage:  python -m src.ingest.stats   ->  reports/lab-2/corpus_stats.json
"""
import json
import re
from collections import Counter
from statistics import mean, median

from src.config import SETTINGS, path, read_jsonl

STOP = set("""a an the and or of to in on for with by from as at is are was were be been being this that these those
it its we our us they their them which who whom what when where how than then there here such into over under
can could may might will would should do does did done not no nor but also both each other more most less very
via using use used based between while about across through per new two one three show shows shown however
has have had without within up out only all any some further well e g i et al""".split())


def main():
    cfg = SETTINGS["corpus"]
    raw = read_jsonl(cfg["raw_path"])
    docs = read_jsonl(cfg["clean_path"])
    chunks = read_jsonl(cfg["chunks_path"])
    words = Counter()
    for d in docs:
        for w in re.findall(r"[a-z][a-z\-]+", d["text"].lower()):
            if w not in STOP and len(w) > 2:
                words[w] += 1
    sizes = [c["n_words"] for c in chunks]
    doc_words = [len(d["text"].split()) for d in docs]
    out = {
        "documents_raw": len(raw), "documents_clean": len(docs),
        "date_range": [min(d["published"] for d in docs), max(d["published"] for d in docs)],
        "words_per_document": {"mean": round(mean(doc_words), 1), "median": median(doc_words),
                               "min": min(doc_words), "max": max(doc_words)},
        "chunks": len(chunks), "documents_with_2plus_chunks": sum(1 for c in chunks if c["chunk_index"] == 1),
        "chunk_words": {"mean": round(mean(sizes), 1), "median": median(sizes), "min": min(sizes), "max": max(sizes)},
        "top20_words": words.most_common(20),
        "clean_stats": json.loads(path("data/clean/clean_stats.json").read_text(encoding="utf-8")),
    }
    path("reports/lab-2/corpus_stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
