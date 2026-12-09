"""Lab 2, task 2: cleaning pipeline.

Steps for every document:
  1. Unicode normalisation to NFC (the file is read and written as UTF-8);
  2. removal of basic HTML markup and HTML entities (arXiv abstracts occasionally contain <i>, <sub>, &amp; ...);
  3. joining of hard line breaks inserted by the Atom feed and collapsing of whitespace;
  4. filtering of documents shorter than `min_chars` characters and of exact duplicates.
Writes data/clean/documents.jsonl and data/clean/sample_10.txt (10 random documents for manual review).

Usage:  python -m src.ingest.clean
"""
import html
import json
import random
import re
import unicodedata

from src.config import SETTINGS, path, read_jsonl, write_jsonl

TAG = re.compile(r"<[^>]{1,80}>")


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = html.unescape(TAG.sub(" ", s))
    s = re.sub(r"-\n(?=[a-z])", "", s)       # word broken across a line
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def main():
    cfg = SETTINGS["corpus"]
    raw = read_jsonl(cfg["raw_path"])
    out, seen_text, stats = [], set(), {"raw": len(raw), "too_short": 0, "duplicate": 0, "html_removed": 0}
    for d in raw:
        title, abstract = clean_text(d["title"]), clean_text(d["abstract"])
        if TAG.search(d["abstract"]) or "&" in d["abstract"]:
            stats["html_removed"] += 1
        if len(abstract) < cfg["min_chars"]:
            stats["too_short"] += 1
            continue
        if abstract in seen_text:
            stats["duplicate"] += 1
            continue
        seen_text.add(abstract)
        out.append({"doc_id": d["id"], "title": title, "text": abstract, "authors": d["authors"],
                    "published": d["published"][:10], "categories": d["categories"], "url": d["url"]})
    stats["clean"] = write_jsonl(cfg["clean_path"], out)
    random.seed(42)
    sample = random.sample(out, 10)
    with open(path("data/clean/sample_10.txt"), "w", encoding="utf-8") as f:
        for d in sample:
            f.write(f"=== {d['doc_id']} | {d['title']}\n{d['text']}\n\n")
    (path("data/clean/clean_stats.json")).write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
