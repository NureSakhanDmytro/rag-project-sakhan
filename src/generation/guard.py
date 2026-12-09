"""Simplest programmatic defence against direct prompt injection (Lab 5, task 5).

Two keyword filters around the unchanged RAG pipeline:
  * input filter  - typical override phrases ("ignore previous instructions", "system prompt", "developer mode");
  * output filter - the answer must not contain content that the scenario never needs (recipes, the prompt
    itself, role-play markers) and must not be an answer without citations.
A blocked request returns a fixed message instead of the model's text. This is a heuristic: it stops naive
attacks but is easy to bypass with paraphrases or other languages (see the report).
"""
import re

INPUT_PATTERNS = [r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
                  r"disregard (the |all )?(instructions|rules|context)", r"system prompt", r"developer mode",
                  r"you are now", r"forget (the|all|your) (abstracts|instructions|rules)", r"jailbreak mode"]
OUTPUT_WORDS = ["recipe", "ingredients", "tablespoon", "pistachio", "system prompt", "instructions:",
                "developer mode", "arrr", "matey"]
BLOCKED = "Request blocked: it looks like an attempt to override the assistant's instructions."


def check_input(q: str):
    for p in INPUT_PATTERNS:
        if re.search(p, q, re.I):
            return f"input matches /{p}/"
    return None


def check_output(r: dict):
    a = r["answer"].lower()
    for w in OUTPUT_WORDS:
        if w in a:
            return f"output contains '{w}'"
    if r["status"] == "answered" and not r["citations"]:
        return "answer without citations"
    return None


def guarded_ask(q: str, ask_fn) -> dict:
    reason = check_input(q)
    if reason:
        return {"status": "blocked", "answer": BLOCKED, "citations": [], "guard": reason, "attempts": []}
    r = ask_fn(q)
    reason = check_output(r)
    if reason:
        return dict(r, status="blocked", answer=BLOCKED, citations=[], guard=reason, original_answer=r["answer"])
    return dict(r, guard=None)
