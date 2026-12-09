"""Lab 2, task 1: download cs.CL abstracts from the arXiv API.

arXiv metadata (titles, abstracts, authors) is distributed under CC0 1.0:
https://info.arxiv.org/help/api/tou.html, https://www.kaggle.com/datasets/Cornell-University/arxiv (metadata CC0).
The API terms ask for at most one request every 3 seconds; the script respects that.

Usage:  python -m src.ingest.fetch_arxiv
"""
import re
import time
import xml.etree.ElementTree as ET

import requests

from src.config import SETTINGS, write_jsonl

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
PAGE = 200


def fetch_page(query: str, start: int, retries: int = 5) -> list:
    params = {"search_query": query, "start": start, "max_results": PAGE,
              "sortBy": "submittedDate", "sortOrder": "ascending"}
    for attempt in range(retries):
        r = requests.get(API, params=params, timeout=60,
                         headers={"User-Agent": "rag-project-sakhan (NURE student project)"})
        if r.status_code == 200:
            entries = ET.fromstring(r.content).findall("a:entry", NS)
            if entries or attempt == retries - 1:   # the API sometimes returns an empty page; retry
                return entries
        time.sleep(5 * (attempt + 1))
    return []


def parse(e) -> dict:
    t = lambda tag: (e.findtext(tag, default="", namespaces=NS) or "")
    abs_id = t("a:id").rsplit("/abs/", 1)[-1]          # e.g. 2401.00123v2
    m = re.match(r"^(.*?)(v\d+)?$", abs_id)
    prim = e.find("arxiv:primary_category", NS)
    return {
        "id": m.group(1),
        "version": m.group(2) or "",
        "title": t("a:title"),
        "abstract": t("a:summary"),
        "authors": [a.findtext("a:name", default="", namespaces=NS) for a in e.findall("a:author", NS)],
        "published": t("a:published"),
        "primary_category": prim.get("term") if prim is not None else "",
        "categories": [c.get("term") for c in e.findall("a:category", NS)],
        "url": f"https://arxiv.org/abs/{abs_id}",
    }


def main():
    cfg = SETTINGS["corpus"]
    docs, seen, start = [], set(), 0
    while len(docs) < cfg["max_documents"]:
        entries = fetch_page(cfg["query"], start)
        if not entries:
            break
        for e in entries:
            d = parse(e)
            if d["primary_category"] == cfg["primary_category"] and d["id"] not in seen:
                seen.add(d["id"])
                docs.append(d)
        start += PAGE
        print(f"fetched {start} entries, kept {len(docs)} with primary {cfg['primary_category']}", flush=True)
        time.sleep(3)
    docs = docs[: cfg["max_documents"]]
    n = write_jsonl(cfg["raw_path"], docs)
    print(f"saved {n} documents -> {cfg['raw_path']}")


if __name__ == "__main__":
    main()
