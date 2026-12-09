"""Lab 5, task 4: metamorphic tests (no oracle needed).

MR1  Recall@5 invariance under paraphrase: every paraphrase of a query must retrieve the relevant chunk in the
     top 5 iff the original does; also the Jaccard overlap of the top-5 sets is reported.
MR2  Citation invariance under paraphrase: the sets of cited papers for paraphrases should overlap (Jaccard).
MR3  Invariance to the order of the context: answering with the same 5 chunks in reversed order should cite the
     same papers.

Usage:  python -m src.eval.metamorphic  ->  reports/lab-5/metamorphic.json
"""
import json
from itertools import combinations

from src.config import path
from src.generation.generate import answer
from src.rag import ask
from src.retrieval.hybrid import hybrid_search

GROUPS = [
    ("2401.01053#0", ["Which language model supports text generation for more than five hundred African languages?",
                      "Is there a multilingual NLG model covering hundreds of African languages?",
                      "Name a generation model built for low-resource languages of Africa."]),
    ("2401.06561#0", ["Can asking the model to first analyse the user's intention defend against jailbreak prompts?",
                      "Does intention analysis help LLMs resist jailbreaks?",
                      "A two-stage defense where the model first works out what the user really wants: does it stop jailbreaks?"]),
    ("2401.01325#0", ["Can an LLM handle inputs longer than its training length without fine-tuning?",
                      "How to extend a model's context window with no additional training?",
                      "Which method uses grouped and neighbor attention to process long inputs?"]),
    ("2402.03171#0", ["How much does sentiment classification of Maghreb Arabic dialects drop under homograph attacks?",
                      "What happens to North African Arabizi sentiment analyzers when homographs are substituted?",
                      "Are transformer sentiment classifiers for Arabizi robust to homograph attacks?"]),
    ("2401.02385#0", ["Which compact 1.1B open-source model was pretrained on about one trillion tokens?",
                      "Tell me about TinyLlama.",
                      "Is there a small Llama-2-based model trained on a trillion tokens?"]),
    ("2401.06829#0", ["How can a watermark be hidden in LLM-generated text using cross-attention?",
                      "Watermarking language model output with a cross-attention mechanism",
                      "Is there a way to embed an invisible watermark in generated text during inference via cross-attention?"]),
]


def jacc(a, b):
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def main():
    out = []
    for rel, qs in GROUPS:
        top5 = [[h["chunk_id"] for h in hybrid_search(q, 5)] for q in qs]
        hits = [rel in t for t in top5]
        runs = [ask(q) for q in qs]
        cited = [sorted({c["chunk_id"].split("#")[0] for c in r["citations"]}) for r in runs]
        # MR3: same context, reversed order
        ctx = hybrid_search(qs[0], 5)
        r_rev = answer(qs[0], list(reversed(ctx)))
        cited_rev = sorted({c["chunk_id"].split("#")[0] for c in r_rev["citations"]})
        g = {"relevant": rel, "queries": qs, "hit5": hits, "mr1_invariant": len(set(hits)) == 1,
             "top5_jaccard": round(sum(jacc(a, b) for a, b in combinations(top5, 2)) / 3, 3),
             "status": [r["status"] for r in runs], "cited_docs": cited,
             "mr2_cited_jaccard": round(sum(jacc(a, b) for a, b in combinations(cited, 2)) / 3, 3),
             "mr3_cited_original": cited[0], "mr3_cited_reversed": cited_rev,
             "mr3_jaccard": round(jacc(cited[0], cited_rev), 3)}
        out.append(g)
        print(json.dumps({k: g[k] for k in ("relevant", "hit5", "top5_jaccard", "status", "cited_docs",
                                             "mr2_cited_jaccard", "mr3_jaccard")}, ensure_ascii=False))
    summary = {
        "mr1_invariant_groups": f"{sum(g['mr1_invariant'] for g in out)}/{len(out)}",
        "mr1_hit5_all_queries": round(sum(sum(g["hit5"]) for g in out) / (3 * len(out)), 3),
        "mean_top5_jaccard": round(sum(g["top5_jaccard"] for g in out) / len(out), 3),
        "mean_mr2_cited_jaccard": round(sum(g["mr2_cited_jaccard"] for g in out) / len(out), 3),
        "mean_mr3_jaccard": round(sum(g["mr3_jaccard"] for g in out) / len(out), 3),
    }
    path("reports/lab-5/metamorphic.json").write_text(
        json.dumps({"summary": summary, "groups": out}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
