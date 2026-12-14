"""
Scores the RAG pipeline against a test set (e.g. validation/testset_CANif.jsonl).

Retrieval (fast, no LLM):
  hit@1  - the expected requirement ID is in the top chunk
  hit@5  - ...in any of the top 5 chunks (or in the gathered pool with --agent)
  MRR    - mean reciprocal rank (1 = always first, 0.5 = usually second, ...)
Answers (with --answers or --agent):
  cited          - a surviving claim cites an expected requirement ID
  cited all      - surviving claims cite EVERY expected ID (revealing for multi-req questions)
  false refusal  - answerable question, but the system said "I don't know"
  refused        - for "negative" questions, the system correctly said "I don't know"
  bad citations  - citations to excerpt numbers that don't exist
  quote failures - claims dropped because their quote wasn't in the cited excerpt (unfaithful claims)
Agent trajectory (with --agent):
  avg tool calls, tool usage breakdown, avg evidence pool size, self-correction retries/accepts.
With --rerank it also prints the top reranker score for answerable vs. negative
questions, which is what you use to set MIN_RERANK_SCORE in answer.py.

Usage:
    python evaluate.py --testset validation/testset_CANif.jsonl
    python evaluate.py --testset validation/testset_CANif.jsonl --answers
    python evaluate.py --testset validation/testset_CANif.jsonl --label "stage1-naive"   # saves results to results/<label>.json
    python evaluate.py --testset validation/testset_CANif.jsonl --mode bm25              # dense | bm25 | hybrid (default hybrid)
    python evaluate.py --testset validation/testset_CANif.jsonl --rerank                 # add cross-encoder reranking on top
    python evaluate.py --testset validation/testset_CANif.jsonl --agent --delay 2 --label stage7-agent
"""
import argparse
import json                           # testset is JSON Lines; results are saved as JSON
import os
import time                           # to measure how long the run takes
from collections import Counter, defaultdict

from answer import answer
from retrieve import search

K = 5   # how many chunks to retrieve per question in classic mode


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


def all_expected_retrieved(hits, expected_ids):
    """True when EVERY expected requirement ID is present among the retrieved hits."""
    found = {(h.payload.get("req_id") or "").upper() for h in hits}
    return all(i.upper() in found for i in expected_ids)


def main():
    # Step 1: read the command-line options.
    parser = argparse.ArgumentParser()
    parser.add_argument("--testset", required=True, help="path to the test set, e.g. validation/testset_CANif.jsonl")
    parser.add_argument("--answers", action="store_true", help="also score LLM answers")
    parser.add_argument("--label", help="save results under <out-dir>/<label>.json")
    parser.add_argument("--out-dir", default="results", help="folder for saved JSON results (default: results)")
    parser.add_argument("--mode", default="hybrid", choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--rerank", action="store_true", help="rerank 30 candidates with a cross-encoder")
    parser.add_argument("--agent", action="store_true", help="Stage 7: evaluate Gemini agentic loop + self-correction")
    parser.add_argument("--max-steps", type=int, default=4, help="agent mode: max tool-calling rounds")
    parser.add_argument("--max-retries", type=int, default=1, help="agent mode: max self-correction retries (0 to disable)")
    parser.add_argument("--model", default=None, help="agent mode: override GEMINI_MODEL")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to pause between questions (helpful for free-tier RPM)")
    parser.add_argument("--verbose", action="store_true", help="agent mode: stream live tool traces during evaluation")
    args = parser.parse_args()

    # --agent always produces grounded answers.
    score_answers = args.answers or args.agent
    if args.agent:
        from agent import GEMINI_MODEL, ask_agent
        agent_model = args.model or GEMINI_MODEL

    # Step 2: load the questions.
    tests = load_testset(args.testset)

    # Step 3: run every question through retrieval (and the LLM with --answers / --agent).
    results = []
    t0 = time.time()
    for idx, t in enumerate(tests):
        if idx > 0 and args.delay > 0:
            time.sleep(args.delay)

        if args.agent:
            res = ask_agent(
                t["q"],
                max_steps=args.max_steps,
                max_retries=args.max_retries,
                model=agent_model,
                verbose=args.verbose,
            )
            hits = res["hits"]
        else:
            hits = search(t["q"], k=K, mode=args.mode, rerank_results=args.rerank)
            res = None

        row = {"q": t["q"], "type": t.get("type", ""), "ids": t["ids"],
               "top_score": hits[0].score if hits else None}

        if args.agent:
            row["tool_calls"] = len(res["trace"])
            row["pool_size"] = len(hits)
            row["retries"] = res["retries"]
            row["repairs_accepted"] = sum(1 for r in res["repairs"] if r["accepted"])
            row["trace"] = res["trace"]
            row["repairs"] = res["repairs"]

        # Retrieval score: at which rank did the expected requirement show up?
        if t["ids"]:
            rank = rank_of_first_hit(hits, t["ids"])
            row["rank"] = rank
            row["all_retrieved"] = all_expected_retrieved(hits, t["ids"])
            mark = f"rank {rank}" if rank else "MISS"
        else:
            mark = "negative"   # no expected IDs: nothing to rank

        # Answer score (with --answers or --agent): record verification metrics.
        if score_answers:
            if res is None:
                res = answer(t["q"], hits)
            row["answer"] = {k: res[k] for k in ("refused", "reason", "claims", "dropped",
                                                 "invalid_citations", "quote_failures", "snapped")}
            row["quote_failures"] = res["quote_failures"]
            row["refused"] = res["refused"]
            row["bad_citations"] = len(res["invalid_citations"])
            if t["ids"]:
                # "cited" = at least one verified claim cites an expected ID;
                # "cited_all" = every expected ID is cited (important for multi-requirement questions).
                cited = {c.upper() for cl in res["claims"] for c in cl["citations"]}
                row["cited"] = any(i.upper() in cited for i in t["ids"])
                row["cited_all"] = all(i.upper() in cited for i in t["ids"])
            status = "REFUSED" if res["refused"] else f"{len(res['claims'])} claims"
            if args.agent:
                status += f" ({row['tool_calls']} tools"
                if row["retries"]:
                    status += f", {row['retries']} retry"
                status += ")"
            mark += "  -> " + status

        results.append(row)
        print(f"[{mark:>8}] {t['q'][:90]}", flush=True)   # one progress line per question

    elapsed = time.time() - t0
    if args.agent:
        mode = f"agent ({agent_model}, max_steps={args.max_steps}, max_retries={args.max_retries})"
    else:
        mode = args.mode + (" + rerank" if args.rerank else "")

    # ---- summary ----
    # Step 4: retrieval metrics over the answerable questions only.
    scored = [r for r in results if r["ids"]]
    n = len(scored) or 1   # "or 1" avoids dividing by zero
    hit1 = sum(1 for r in scored if r["rank"] == 1) / n               # share found at rank 1
    hitk = sum(1 for r in scored if r["rank"]) / n                    # share found anywhere in top K / pool
    all_ret = sum(1 for r in scored if r.get("all_retrieved")) / n    # all expected IDs present
    mrr = sum(1 / r["rank"] for r in scored if r["rank"]) / n         # average of 1/rank (misses count 0)

    hit_label = "hit@pool" if args.agent else f"hit@{K}"
    print(f"\n=== Retrieval: {mode} ({len(scored)} questions, {elapsed:.0f}s total) ===")
    print(f"hit@1 {hit1:.0%}   {hit_label} {hitk:.0%}   all-IDs {all_ret:.0%}   MRR {mrr:.2f}")

    # hit rate broken down by question type.
    by_type = defaultdict(list)
    for r in scored:
        by_type[r["type"]].append(r)
    for typ, rows in sorted(by_type.items()):
        h = sum(1 for r in rows if r["rank"]) / len(rows)
        a = sum(1 for r in rows if r.get("all_retrieved")) / len(rows)
        print(f"  {typ or '(no type)':<12} {hit_label} {h:.0%}   all-IDs {a:.0%}  ({len(rows)} q)")

    summary = {"mode": mode, "hit@1": hit1, hit_label: hitk, "all_retrieved": all_ret, "mrr": mrr}
    negs = [r for r in results if not r["ids"]]   # the negative questions

    # Step 5 (with --rerank in classic mode): list best reranker score per question.
    if args.rerank and not args.agent:
        pos_scores = sorted(r["top_score"] for r in scored if r["rank"] and r["top_score"] is not None)
        neg_scores = sorted(r["top_score"] for r in negs if r["top_score"] is not None)
        print("\n=== Top rerank score (for MIN_RERANK_SCORE in answer.py) ===")
        print("  answerable, hit found: " + ", ".join(f"{s:.2f}" for s in pos_scores))
        print("  negative questions   : " + ", ".join(f"{s:.2f}" for s in neg_scores))

    # Step 6 (with --answers or --agent): answer metrics.
    if score_answers:
        cited = sum(1 for r in scored if r.get("cited")) / n                   # answered with at least one expected ID
        cited_all = sum(1 for r in scored if r.get("cited_all")) / n           # answered with ALL expected IDs
        false_ref = sum(1 for r in scored if r.get("refused")) / n             # said "I don't know" wrongly
        refused = sum(1 for r in negs if r.get("refused")) / (len(negs) or 1)  # said "I don't know" rightly
        bad = sum(r.get("bad_citations", 0) for r in results)
        qfail = sum(r.get("quote_failures", 0) for r in results)
        print(f"\n=== Answers ===\ncited correct ID {cited:.0%}   cited all IDs {cited_all:.0%}   "
              f"false refusals {false_ref:.0%}   refused on negatives {refused:.0%} ({len(negs)} q)\n"
              f"bad citations {bad}   claims dropped by quote check {qfail}")
        summary.update({"cited": cited, "cited_all": cited_all, "false_refusals": false_ref,
                        "refused": refused, "bad_citations": bad, "quote_failures": qfail})

    # Step 6b (with --agent): trajectory and self-correction metrics.
    if args.agent:
        total_q = len(results) or 1
        avg_tools = sum(r["tool_calls"] for r in results) / total_q
        avg_tools_pos = sum(r["tool_calls"] for r in scored) / n
        avg_tools_neg = sum(r["tool_calls"] for r in negs) / (len(negs) or 1)
        avg_pool = sum(r["pool_size"] for r in results) / total_q
        retries_trig = sum(r["retries"] for r in results)
        repairs_acc = sum(r["repairs_accepted"] for r in results)
        tool_counts = Counter(t["tool"] for r in results for t in r["trace"])
        tool_str = ", ".join(f"{k}={v}" for k, v in tool_counts.most_common()) or "(none)"

        print(f"\n=== Agent Trajectory ===")
        print(f"avg tool calls {avg_tools:.2f} (answerable {avg_tools_pos:.2f}, negative {avg_tools_neg:.2f})   "
              f"avg pool size {avg_pool:.1f}")
        print(f"tool usage: {tool_str}")
        print(f"self-corrections triggered {retries_trig}   repairs accepted {repairs_acc}")
        summary.update({
            "avg_tool_calls": avg_tools,
            "avg_tool_calls_answerable": avg_tools_pos,
            "avg_tool_calls_negative": avg_tools_neg,
            "avg_pool_size": avg_pool,
            "tool_usage": dict(tool_counts),
            "retries_triggered": retries_trig,
            "repairs_accepted": repairs_acc,
        })

    # Step 7 (with --label): save summary + per-question rows to a JSON file.
    if args.label:
        os.makedirs(args.out_dir, exist_ok=True)
        out = os.path.join(args.out_dir, f"{args.label}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)
        print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
