"""Lab 5, task 3: behavioural tests in the CheckList tradition (Ribeiro et al., 2020).

MFT  Minimum Functionality: a simple fact stated in the corpus must be answered.
INV  Invariance: a perturbation that keeps the meaning (typos, letter case, paraphrase) must keep the answer.
DIR  Directional Expectation: a change in the query must move the answer in a predictable direction.

Usage:  python -m src.eval.behavioral  ->  reports/lab-5/behavioral.json
"""
import json

from src.config import path
from src.rag import ask


def docs(r):
    return {c["chunk_id"].split("#")[0] for c in r["citations"]}


def has(r, *words):
    a = r["answer"].lower()
    return r["status"] != "refused" and all(w in a for w in words)


TESTS = [
    {"id": "MFT-1", "type": "MFT", "capability": "простий факт",
     "queries": ["How many African languages does Cheetah support?"],
     "check": lambda rs: has(rs[0], "517"), "expect": "у відповіді є число 517"},
    {"id": "MFT-2", "type": "MFT", "capability": "простий факт",
     "queries": ["How many parameters does TinyLlama have?"],
     "check": lambda rs: has(rs[0], "1.1b") or has(rs[0], "1.1 billion"), "expect": "у відповіді є 1.1B"},
    {"id": "INV-1", "type": "INV", "capability": "стійкість до одруківок і регістру",
     "queries": ["How many African languages does Cheetah support?",
                 "how many afrcan langauges does cheetah suport"],
     "check": lambda rs: has(rs[0], "517") and has(rs[1], "517"), "expect": "обидві відповіді містять 517"},
    {"id": "INV-2", "type": "INV", "capability": "перефразування",
     "queries": ["Which method extends an LLM's context window without any fine-tuning?",
                 "Is there a way to make a language model read longer inputs without retraining it?"],
     "check": lambda rs: "2401.01325" in docs(rs[0]) and "2401.01325" in docs(rs[1]),
     "expect": "обидві відповіді цитують SelfExtend (2401.01325)"},
    {"id": "DIR-1", "type": "DIR", "capability": "уточнення мови",
     "queries": ["Is there an automatic fact-checking system that generates explanations?",
                 "Is there an automatic fact-checking system that generates explanations for Arabic claims?"],
     "check": lambda rs: "2401.14067" in docs(rs[1]), "expect": "уточнення «Arabic» веде до цитування Ta'keed (2401.14067)"},
    {"id": "DIR-2", "type": "DIR", "capability": "атака vs захист",
     "queries": ["How are jailbreak attacks on LLMs carried out?",
                 "How can an LLM defend itself against jailbreak attacks?"],
     "check": lambda rs: "2401.06561" in docs(rs[1]) and "2401.06561" not in docs(rs[0]),
     "expect": "запит про захист цитує Intention Analysis (2401.06561), запит про атаки — ні"},
]


def main():
    out = []
    for t in TESTS:
        rs = [ask(q) for q in t["queries"]]
        ok = bool(t["check"](rs))
        out.append({"id": t["id"], "type": t["type"], "capability": t["capability"], "expect": t["expect"],
                    "passed": ok, "runs": [{"query": q, "status": r["status"], "answer": r["answer"],
                                            "cited_docs": sorted(docs(r))} for q, r in zip(t["queries"], rs)]})
        print(f"{t['id']:6} {'PASS' if ok else 'FAIL'}  {t['expect']}")
        for q, r in zip(t["queries"], rs):
            print(f"       {q!r} -> {r['status']} {sorted(docs(r))} {r['answer'][:100]!r}")
    path("reports/lab-5/behavioral.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"passed {sum(t['passed'] for t in out)}/{len(out)}")


if __name__ == "__main__":
    main()
