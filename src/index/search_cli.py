"""Lab 3, task 4: query -> top-5 nearest chunks with ids and similarity scores.

Usage:  python -m src.index.search_cli "how to detect hallucinations of LLMs" [-k 5]
"""
import argparse
import json

from src.retrieval.dense import dense_search


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    hits = dense_search(a.query, a.k)
    if a.json:
        print(json.dumps(hits, ensure_ascii=False, indent=1))
        return
    print(f"query: {a.query}")
    for h in hits:
        print(f"{h['rank']}. [{h['score']:.3f}] {h['chunk_id']}  {h['title'][:90]}")


if __name__ == "__main__":
    main()
