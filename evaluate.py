"""
Scores the RAG pipeline against a test set (e.g. validation/testset_CANif.jsonl).

Retrieval (fast, no LLM):
  hit@1  - the expected requirement ID is in the top chunk
  hit@5  - ...in any of the top 5 chunks
  MRR    - mean reciprocal rank (1 = always first, 0.5 = usually second, ...)
Answers (with --answers, slower, calls Ollama; uses answer.py):
  cited          - a surviving claim cites an expected requirement ID
  false refusal  - answerable question, but the system said "I don't know"
  refused        - for "negative" questions, the system correctly said "I don't know"
  bad citations  - citations to excerpt numbers that don't exist
  quote failures - claims dropped because their quote wasn't in the cited excerpt (unfaithful claims)
With --rerank it also prints the top reranker score for answerable vs. negative
questions, which is what you use to set MIN_RERANK_SCORE in answer.py.

Usage:
    python evaluate.py --testset validation/testset_CANif.jsonl
    python evaluate.py --testset validation/testset_CANif.jsonl --answers
    python evaluate.py --testset validation/testset_CANif.jsonl --label "stage1-naive"   # saves results to results/<label>.json
    python evaluate.py --mode bm25              # dense | bm25 | hybrid (default hybrid)
    python evaluate.py --rerank                 # add cross-encoder reranking on top
"""
import argparse
import json                           # testset is JSON Lines; results are saved as JSON
import os
import time                           # to measure how long the run takes
from collections import defaultdict   # dict that creates an empty list for new keys

from answer import answer
from retrieve import search

K = 5   # how many chunks to retrieve per question


def load_testset(path):
    # testset.jsonl has one JSON object per line: {"q": question, "ids": [expected IDs], "type": ...}.
    # A question with an empty "ids" list is a "negative": the spec doesn't answer it.
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rank_of_first_hit(hits, expected_ids):
    """1-based rank of the first chunk that IS one of the expected requirements, else None.
    Matches the chunk's req_id, not the text: a chunk that only mentions an ID
    ("see [SWS_CANIF_00559]") or a page chunk spanning several requirements doesn't count."""
    wanted = {i.upper() for i in expected_ids}
    for rank, h in enumerate(hits, start=1):
        if (h.payload.get("req_id") or "").upper() in wanted:
            return rank
    return None


def main():
    # Step 1: read the command-line options.
    parser = argparse.ArgumentParser()
    parser.add_argument("--testset", required=True, help="path to the test set, e.g. validation/testset_CANif.jsonl")
    parser.add_argument("--answers", action="store_true", help="also score LLM answers")
    parser.add_argument("--label", help="save results under results/<label>.json")
    parser.add_argument("--mode", default="hybrid", choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--rerank", action="store_true", help="rerank 30 candidates with a cross-encoder")
    args = parser.parse_args()

    # Step 2: load the questions.
    tests = load_testset(args.testset)

    # Step 3: run every question through retrieval (and the LLM with --answers), one row per question.
    results = []
    t0 = time.time()
    for t in tests:
        hits = search(t["q"], k=K, mode=args.mode, rerank_results=args.rerank)
        row = {"q": t["q"], "type": t.get("type", ""), "ids": t["ids"],
               "top_score": hits[0].score if hits else None}

        # Retrieval score: at which rank did the expected requirement show up?
        if t["ids"]:
            rank = rank_of_first_hit(hits, t["ids"])
            row["rank"] = rank
            mark = f"rank {rank}" if rank else "MISS"
        else:
            mark = "negative"   # no expected IDs: nothing to rank

        # Answer score (only with --answers): ask the LLM and record what happened.
        if args.answers:
            res = answer(t["q"], hits)
            row["answer"] = {k: res[k] for k in ("refused", "reason", "claims", "dropped",
                                                 "invalid_citations", "quote_failures", "snapped")}
            row["quote_failures"] = res["quote_failures"]
            row["refused"] = res["refused"]
            row["bad_citations"] = len(res["invalid_citations"])
            if t["ids"]:
                # "cited" = at least one verified claim cites one of the expected IDs.
                cited = {c for cl in res["claims"] for c in cl["citations"]}
                row["cited"] = any(i.upper() in cited for i in t["ids"])
            mark += "  -> " + ("REFUSED" if res["refused"] else f"{len(res['claims'])} claims")

        results.append(row)
        print(f"[{mark:>8}] {t['q'][:90]}")   # one progress line per question

    elapsed = time.time() - t0
    mode = args.mode + (" + rerank" if args.rerank else "")

    # ---- summary ----
    # Step 4: retrieval metrics over the answerable questions only.
    scored = [r for r in results if r["ids"]]
    n = len(scored) or 1   # "or 1" avoids dividing by zero
    hit1 = sum(1 for r in scored if r["rank"] == 1) / n               # share found at rank 1
    hit5 = sum(1 for r in scored if r["rank"]) / n                    # share found anywhere in top K
    mrr = sum(1 / r["rank"] for r in scored if r["rank"]) / n         # average of 1/rank (misses count 0)

    print(f"\n=== Retrieval: {mode} ({len(scored)} questions, {elapsed:.0f}s total) ===")
    print(f"hit@1 {hit1:.0%}   hit@{K} {hit5:.0%}   MRR {mrr:.2f}")

    # hit@K broken down by question type.
    by_type = defaultdict(list)
    for r in scored:
        by_type[r["type"]].append(r)
    for typ, rows in sorted(by_type.items()):
        h = sum(1 for r in rows if r["rank"]) / len(rows)
        print(f"  {typ or '(no type)':<12} hit@{K} {h:.0%}  ({len(rows)} q)")

    summary = {"mode": mode, "hit@1": hit1, f"hit@{K}": hit5, "mrr": mrr}
    negs = [r for r in results if not r["ids"]]   # the negative questions
    # Step 5 (with --rerank): list the best reranker score per question, to help pick MIN_RERANK_SCORE.
    if args.rerank:
        pos_scores = sorted(r["top_score"] for r in scored if r["rank"] and r["top_score"] is not None)
        neg_scores = sorted(r["top_score"] for r in negs if r["top_score"] is not None)
        print("\n=== Top rerank score (for MIN_RERANK_SCORE in answer.py) ===")
        print("  answerable, hit found: " + ", ".join(f"{s:.2f}" for s in pos_scores))
        print("  negative questions   : " + ", ".join(f"{s:.2f}" for s in neg_scores))

    # Step 6 (with --answers): answer metrics.
    if args.answers:
        cited = sum(1 for r in scored if r.get("cited")) / n                  # answered with the right ID
        false_ref = sum(1 for r in scored if r.get("refused")) / n            # said "I don't know" wrongly
        refused = sum(1 for r in negs if r.get("refused")) / (len(negs) or 1)  # said "I don't know" rightly
        bad = sum(r.get("bad_citations", 0) for r in results)
        qfail = sum(r.get("quote_failures", 0) for r in results)
        print(f"\n=== Answers ===\ncited correct ID {cited:.0%}   false refusals {false_ref:.0%}   "
              f"refused on negatives {refused:.0%} ({len(negs)} q)\n"
              f"bad citations {bad}   claims dropped by quote check {qfail}")
        summary.update({"cited": cited, "false_refusals": false_ref, "refused": refused,
                        "bad_citations": bad, "quote_failures": qfail})

    # Step 7 (with --label): save summary + per-question rows to a JSON file.
    # Note: the folder is hardcoded to resultsllama3.1_8b, not results/ as the usage text says.
    if args.label:
        os.makedirs("resultsllama3.1_8b", exist_ok=True)
        out = os.path.join("resultsllama3.1_8b", f"{args.label}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)
        print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
