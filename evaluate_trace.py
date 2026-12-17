"""
Traceability project, step 2: retrieval as matching.

For each upstream requirement in the traceability test set (built by
extract_traceability.py), search the SWS requirements with the SRS text as the
query and score the ranked list of SWS IDs against the known links. No LLM:
the retrieved list is the result.

The search corpus is rebuilt here from the spec PDF with ingest_structured.py's
chunker, keeping only SWS requirement chunks, and with each chunk's
"Upstream requirements: SRS_..." line removed. That line is the answer key, so
leaving it in would let keyword search cheat whenever an SRS ID shows up in a
query (and a real traceability tool runs on SWS text that has no tags yet).
Because the chunks are embedded here (about 375 short texts, seconds on CPU),
the Qdrant store is not used and does not need to be rebuilt.

Metrics, per query, then averaged over queries (macro) and per bucket of
link count (1 link, 2-5 links, >5 links):
  recall@k  share of the true links found in the top k
  hit@k     1 if at least one true link is in the top k
  nDCG@10   ranking quality with binary relevance: rewards true links near the top
  MRR       1 / rank of the first true link

Usage:
    python evaluate_trace.py AUTOSAR_CP_SWS_CANInterface.pdf --mode hybrid
    python evaluate_trace.py AUTOSAR_CP_SWS_CANInterface.pdf --mode bm25 --query title
    python evaluate_trace.py AUTOSAR_CP_SWS_CANInterface.pdf --mode hybrid --rerank
  --testset defaults to traceability/testset_CANInterface.jsonl
  writes traceability/results/stage2-<mode>[-rerank]-<query>.json
"""
import argparse
import json
import math
import os
import re
from collections import defaultdict

import pymupdf

import ingest_structured
from retrieve import CANDIDATES, EMBED_MODEL, QUERY_PREFIX, RERANK_MODEL, RRF_K, tokenize

KS = [1, 5, 10, 20, 50]
# The tag line, including IDs wrapped over lines and IDs split by a hyphen ("SRS_BSW_- 00414").
UPSTREAM_LINE = re.compile(r"Upstream requirements:\s*(?:(?:SRS|RS)_[A-Za-z0-9]+_-?\s*\d{5}[\s,]*)+")


# ---------- corpus ----------
def build_corpus(pdf, module, keep_tags=False):
    """SWS requirement chunks from the spec: [{"req_id", "text"}]. A long requirement
    can be split into several chunks; they all carry the same req_id."""
    doc = pymupdf.open(pdf)
    chunks = ingest_structured.build_chunks(
        ingest_structured.tag_sections(doc, ingest_structured.read_lines(doc)), module)
    corpus = []
    for c in chunks:
        if c["kind"] != "requirement" or not c["req_id"].startswith("SWS_"):
            continue
        text = c["text"] if keep_tags else UPSTREAM_LINE.sub("", c["text"])
        corpus.append({"req_id": c["req_id"], "text": " ".join(text.split())})
    return corpus


# ---------- retrievers: each returns chunk indexes, best first ----------
class Retriever:
    def __init__(self, corpus, mode, rerank):
        self.corpus, self.mode, self.rerank = corpus, mode, rerank
        if mode in ("bm25", "hybrid"):
            from rank_bm25 import BM25Okapi
            self.bm25 = BM25Okapi([tokenize(c["text"]) for c in corpus])
        if mode in ("dense", "hybrid"):
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(EMBED_MODEL)
            self.vectors = self.model.encode([c["text"] for c in corpus], normalize_embeddings=True,
                                             batch_size=32, show_progress_bar=True)
        if rerank:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(RERANK_MODEL, max_length=512)

    def _bm25(self, q):
        scores = self.bm25.get_scores(tokenize(q))
        return [i for i in sorted(range(len(scores)), key=lambda i: -scores[i]) if scores[i] > 0]

    def _dense(self, q):
        qv = self.model.encode(QUERY_PREFIX + q, normalize_embeddings=True)
        scores = self.vectors @ qv
        return sorted(range(len(scores)), key=lambda i: -scores[i])

    def search(self, q):
        if self.mode == "bm25":
            order = self._bm25(q)
        elif self.mode == "dense":
            order = self._dense(q)
        else:
            # Reciprocal Rank Fusion, same as retrieve.py: each retriever contributes its top CANDIDATES.
            fused = defaultdict(float)
            for lst in (self._dense(q)[:CANDIDATES], self._bm25(q)[:CANDIDATES]):
                for rank, i in enumerate(lst, start=1):
                    fused[i] += 1.0 / (RRF_K + rank)
            head = sorted(fused, key=lambda i: -fused[i])
            # Fill the tail with the dense ranking so recall@50 has 50 results to look at.
            seen = set(head)
            order = head + [i for i in self._dense(q) if i not in seen]
        if self.rerank:
            pool = order[:CANDIDATES]
            scores = self.reranker.predict([(q, self.corpus[i]["text"]) for i in pool])
            pool = [i for _, i in sorted(zip(scores, pool), key=lambda x: -x[0])]
            order = pool + order[CANDIDATES:]
        return order

    def ranked_ids(self, q, n=max(KS)):
        """Unique SWS IDs, best first (a requirement split into several chunks counts once)."""
        out = []
        for i in self.search(q):
            rid = self.corpus[i]["req_id"]
            if rid not in out:
                out.append(rid)
            if len(out) == n:
                break
        return out


# ---------- metrics ----------
def score(ranked, relevant):
    rel = set(relevant)
    m = {}
    for k in KS:
        found = len(rel & set(ranked[:k]))
        m[f"recall@{k}"] = found / len(rel)
        m[f"hit@{k}"] = float(found > 0)
    dcg = sum(1 / math.log2(r + 2) for r, rid in enumerate(ranked[:10]) if rid in rel)
    idcg = sum(1 / math.log2(r + 2) for r in range(min(len(rel), 10)))
    m["nDCG@10"] = dcg / idcg
    first = next((r for r, rid in enumerate(ranked, start=1) if rid in rel), None)
    m["MRR"] = 1 / first if first else 0.0
    return m


def bucket(n):
    return "1 link" if n == 1 else ("2-5 links" if n <= 5 else ">5 links")


def make_query(rec, how):
    if how == "title" or not rec.get("text"):
        return rec["title"]
    return " ".join(x for x in (rec["title"], rec.get("text", ""), rec.get("rationale", "")) if x)


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows) if rows else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", help="the SWS spec PDF (the corpus is rebuilt from it)")
    ap.add_argument("--testset", default="traceability/testset_CANInterface.jsonl")
    ap.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    ap.add_argument("--rerank", action="store_true", help="cross-encoder rerank of the top 30")
    ap.add_argument("--query", choices=["full", "title"], default="full",
                    help="full = title + SRS description + rationale when the test set has them")
    ap.add_argument("--module", default="CanIf", help="module name in the chunk header (as at ingest)")
    ap.add_argument("--keep-tags", action="store_true",
                    help="leave the 'Upstream requirements' lines in (to see how much they leak)")
    ap.add_argument("--out", default="traceability/results")
    args = ap.parse_args()

    tests = [json.loads(line) for line in open(args.testset, encoding="utf-8") if line.strip()]
    corpus = build_corpus(args.pdf, args.module, args.keep_tags)
    ids = {c["req_id"] for c in corpus}
    missing = sorted({s for t in tests for s in t["relevant"] if s not in ids})
    print(f"Corpus: {len(corpus)} chunks, {len(ids)} SWS requirements. "
          f"Linked IDs missing from corpus: {len(missing)} {missing[:5]}")

    retr = Retriever(corpus, args.mode, args.rerank)
    rows = []
    for t in tests:
        q = make_query(t, args.query)
        ranked = retr.ranked_ids(q)
        m = score(ranked, t["relevant"])
        rows.append({"srs_id": t["srs_id"], "query": q, "n_relevant": len(t["relevant"]),
                     "bucket": bucket(len(t["relevant"])), **m,
                     "relevant": t["relevant"], "top10": ranked[:10],
                     "ranks": {s: (ranked.index(s) + 1 if s in ranked else None) for s in t["relevant"]}})

    keys = [f"recall@{k}" for k in KS] + ["hit@10", "nDCG@10", "MRR"]
    groups = [("all (macro)", rows)] + [(b, [r for r in rows if r["bucket"] == b])
                                        for b in ("1 link", "2-5 links", ">5 links")]
    print(f"\nmode={args.mode}{' +rerank' if args.rerank else ''} query={args.query}"
          f"{' tags-kept' if args.keep_tags else ''}  ({len(rows)} queries)")
    print(f"{'':14}{'n':>4}" + "".join(f"{k:>11}" for k in keys))
    summary = {}
    for name, g in groups:
        summary[name] = {"n": len(g), **{k: round(mean(g, k), 4) for k in keys}}
        print(f"{name:14}{len(g):>4}" + "".join(f"{mean(g, k):>11.2f}" for k in keys))
    # Micro recall@10: share of all 158 links found (dominated by the big requirements).
    total = sum(r["n_relevant"] for r in rows)
    micro = sum(r["recall@10"] * r["n_relevant"] for r in rows) / total
    summary["micro recall@10"] = round(micro, 4)
    print(f"micro recall@10 (share of all {total} links): {micro:.2f}")

    os.makedirs(args.out, exist_ok=True)
    name = f"stage2-{args.mode}{'-rerank' if args.rerank else ''}-{args.query}{'-tags' if args.keep_tags else ''}.json"
    path = os.path.join(args.out, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"settings": vars(args), "summary": summary, "per_query": rows}, f, indent=1)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
