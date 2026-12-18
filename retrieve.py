"""
Stage 4 - hybrid retrieval.
Runs two searches over the same chunks and fuses them:
  dense : embeddings in Qdrant  -> good at meaning ("what happens when the bus goes off")
  bm25  : keyword index          -> good at exact tokens (SWS_CANIF_00837, CanIf_RxIndication, CANIF_E_UNINIT)
  hybrid: Reciprocal Rank Fusion of both lists
Stage 5 adds an optional cross-encoder reranker on top of any mode:
  search(q, k=5, mode="hybrid", rerank=True)  -> take 30 candidates, re-score each
  (question, chunk) pair with a cross-encoder, keep the best k.

The BM25 index is built in memory from the chunks already stored in Qdrant,
so no extra ingest step is needed (takes about a second for one spec).

Used by ask.py and evaluate.py:
    from retrieve import search
    hits = search("What does CanIf_SetBaudrate call?", k=5, mode="hybrid")
"""
# --- Imports ---------------------------------------------------------------
import atexit                       # run a function automatically when the program exits
import re                           # regular expressions, used by the tokenizer
from dataclasses import dataclass   # quick way to define a small data class (Hit)

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny   # to filter search results by payload field
from rank_bm25 import BM25Okapi     # classic keyword-ranking algorithm (like a search engine)

# --- Settings --------------------------------------------------------------
DB_PATH = "./qdrant_data"
COLLECTION = "autosar"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # must be the same model that was used at ingest time
# bge models expect this instruction in front of a search QUERY (not in front of the stored chunks).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

CANDIDATES = 30   # how many results each retriever contributes before fusion / reranking
RRF_K = 60        # standard RRF constant; larger = flatter weighting of ranks

# Cross-encoder used for reranking. Start small and fast, then try a stronger one:
#   cross-encoder/ms-marco-MiniLM-L-6-v2   ~90 MB, fast on CPU
#   BAAI/bge-reranker-base                 ~1.1 GB, better quality
#   BAAI/bge-reranker-v2-m3                ~2.3 GB, best quality, wants a GPU
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Only chunks from ingest_structured.py. Stage-1 page chunks have no "kind" and are ignored,
# so a store that still holds them can't crowd them into the results.
CHUNK_KINDS = ["requirement", "prose"]
STRUCTURED_ONLY = Filter(must=[FieldCondition(key="kind", match=MatchAny(any=CHUNK_KINDS))])

# Common words that carry no meaning for keyword search; BM25 skips them.
STOPWORDS = set("""a an the of to in on for is are be by with what which when how does do
can if and or it its this that from at as was were will shall should i my any there""".split())


# One search result: the chunk's ID, its payload (text, page, req_id, section...) and its score.
@dataclass
class Hit:
    id: str
    payload: dict
    score: float
    reranked: bool = False   # True when score comes from the cross-encoder


# ---------- shared state, loaded once per process ----------
# These start empty and are filled the first time they are needed ("lazy loading"),
# so models are only loaded once even if search() is called many times.
_client = _model = _bm25 = _reranker = None
_bm25_ids, _bm25_payloads = [], []   # chunk IDs and payloads, in the same order as the BM25 index


def _get_client():
    """Open the Qdrant database once and reuse it."""
    global _client
    if _client is None:
        _client = QdrantClient(path=DB_PATH)
        atexit.register(_client.close)   # close cleanly, avoids a noisy warning at exit
    return _client


def _get_model():
    """Load the embedding model once and reuse it."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def _get_reranker():
    """Load the cross-encoder once and reuse it (only when --rerank is used)."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL, max_length=512)
    return _reranker


def tokenize(text):
    """Keep identifiers whole AND add their parts, so both 'CanIf_RxIndication'
    and 'RxIndication' match. Lower-cased, stopwords removed."""
    tokens = []
    for tok in re.findall(r"[A-Za-z0-9_]+", text):   # every run of letters, digits and underscores
        low = tok.lower()
        if low in STOPWORDS or len(low) < 2:          # drop filler words and single characters
            continue
        tokens.append(low)                            # the whole token, e.g. "canif_rxindication"
        if "_" in tok:
            # plus its pieces, e.g. "canif" and "rxindication"
            tokens.extend(p.lower() for p in tok.split("_") if len(p) > 1)
    return tokens


def _get_bm25():
    """Build the BM25 keyword index once, from all structured chunks in Qdrant.

    Raises RuntimeError with a clear message when the store holds no structured chunks
    (nothing ingested yet, or only old stage-1 chunks), instead of rank_bm25's ZeroDivisionError."""
    global _bm25, _bm25_ids, _bm25_payloads
    if _bm25 is None:
        client, offset = _get_client(), None
        # Collect into local lists first, so a failed build leaves no half-filled state behind.
        ids, payloads = [], []
        # scroll() reads the collection page by page (256 points at a time);
        # it returns the offset of the next page, or None when there is nothing left.
        while True:
            points, offset = client.scroll(COLLECTION, limit=256, offset=offset,
                                           with_payload=True, with_vectors=False)
            for p in points:
                if p.payload.get("kind") not in CHUNK_KINDS:   # skip old stage-1 chunks
                    continue
                ids.append(str(p.id))
                payloads.append(p.payload)
            if offset is None:
                break
        if not payloads:
            raise RuntimeError(
                f"No structured chunks found in collection {COLLECTION!r} at {DB_PATH!r}. "
                "Run `python ingest_structured.py` first."
            )
        # Index the tokenized text of every chunk.
        corpus = [tokenize(p["text"]) for p in payloads]
        if not any(corpus):
            raise RuntimeError(
                "Structured chunks contain no searchable BM25 text. "
                "Re-ingest the specification or check the chunking configuration."
            )
        _bm25 = BM25Okapi(corpus)
        _bm25_ids, _bm25_payloads = ids, payloads
    return _bm25


def all_chunks():
    """Every structured chunk payload in the store (loaded once, shared with BM25)."""
    _get_bm25()
    return _bm25_payloads


# ---------- the three retrievers ----------
def dense_search(question, k=CANDIDATES):
    """Meaning-based search: embed the question and ask Qdrant for the k closest chunk vectors."""
    qvec = _get_model().encode(QUERY_PREFIX + question, normalize_embeddings=True)
    points = _get_client().query_points(COLLECTION, query=qvec.tolist(), limit=k,
                                        query_filter=STRUCTURED_ONLY).points
    # p.score is the cosine similarity (higher = more similar).
    return dedupe([Hit(str(p.id), p.payload, p.score) for p in points])


def bm25_search(question, k=CANDIDATES):
    """Keyword search: score every chunk by shared words with the question, keep the best k."""
    bm25 = _get_bm25()
    scores = bm25.get_scores(tokenize(question))   # one score per chunk, same order as _bm25_payloads
    # Indexes of the k highest scores.
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    # Score 0 means no word in common, so those are left out.
    return dedupe([Hit(_bm25_ids[i], _bm25_payloads[i], float(scores[i])) for i in best if scores[i] > 0])


def dedupe(hits):
    """Keep the first hit for each distinct chunk text. Identical copies (e.g. from ingesting
    twice) would otherwise fill several of the k slots with the same excerpt."""
    seen, out = set(), []
    for h in hits:
        key = " ".join(h.payload["text"].split())   # text with whitespace normalised
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


def rrf_fuse(result_lists, k=RRF_K):
    """Reciprocal Rank Fusion: score = sum over lists of 1 / (k + rank).
    Uses only ranks, so the very different score scales of BM25 and cosine don't matter."""
    fused, payloads = {}, {}
    for results in result_lists:
        for rank, hit in enumerate(results, start=1):
            # A chunk found by both retrievers gets points from both, so it rises to the top.
            fused[hit.id] = fused.get(hit.id, 0.0) + 1.0 / (k + rank)
            payloads[hit.id] = hit.payload
    order = sorted(fused, key=fused.get, reverse=True)   # chunk IDs, best fused score first
    return dedupe([Hit(i, payloads[i], fused[i]) for i in order])


def rerank(question, hits, k):
    """Score every (question, chunk) pair jointly with a cross-encoder and keep the best k.
    Unlike the embedding model, the cross-encoder reads question and chunk together,
    so it can judge whether this chunk actually answers this question."""
    if not hits:
        return hits
    scores = _get_reranker().predict([(question, h.payload["text"]) for h in hits])
    # Pair each hit with its new score, sort best first, keep k.
    ranked = sorted(zip(hits, scores), key=lambda x: x[1], reverse=True)[:k]
    return [Hit(h.id, h.payload, float(s), reranked=True) for h, s in ranked]


def search(question, k=5, mode="hybrid", rerank_results=False):
    """mode: dense | bm25 | hybrid.  rerank_results: fetch CANDIDATES, rerank, keep k."""
    # With reranking, first fetch a bigger pool (30) for the reranker to choose from.
    n = CANDIDATES if rerank_results else k
    if mode == "dense":
        hits = dense_search(question, n)
    elif mode == "bm25":
        hits = bm25_search(question, n)
    elif mode == "hybrid":
        # Run both retrievers (30 results each), fuse their rankings, keep the top n.
        hits = rrf_fuse([dense_search(question), bm25_search(question)])[:n]
    else:
        raise ValueError(f"unknown mode {mode!r}: use dense, bm25 or hybrid")
    # Optionally re-score the pool with the cross-encoder and keep the best k.
    return rerank(question, hits, k) if rerank_results else hits


# ---------- Stage 7: structured lookup tools for the agent ----------
def _section_sort_key(section):
    """Sort section headings naturally ('7.2 ...' before '7.10 ...')."""
    head = (section or "").split(" ")[0]
    nums = [int(p) for p in head.split(".") if p.isdigit()]
    return (nums or [9999], section or "")


def get_requirement(req_id):
    """Exact lookup by requirement ID (e.g. 'SWS_CANIF_00837' or '[SWS_CANIF_00837]').
    Returns all chunks for that ID (a long requirement may be split into multiple chunks)."""
    _get_bm25()
    target = req_id.strip().strip("[]").upper()
    if not target:
        return []
    hits = [
        Hit(cid, payload, 1.0)
        for cid, payload in zip(_bm25_ids, _bm25_payloads)
        if (payload.get("req_id") or "").upper() == target
    ]
    return dedupe(hits)


def get_section(section_query, limit=12):
    """Fetch chunks belonging to a section by number ('7.11.2') or title substring ('Buffer')."""
    _get_bm25()
    q = section_query.strip().lower()
    if not q:
        return []
    is_num = bool(re.fullmatch(r"\d+(?:\.\d+)*", q))
    matches = []
    for cid, payload in zip(_bm25_ids, _bm25_payloads):
        sec = (payload.get("section") or "").strip()
        sec_low = sec.lower()
        if is_num:
            # Exact section number match so '7.1' does not match '7.11'.
            if sec_low == q or sec_low.startswith(q + " "):
                matches.append(Hit(cid, payload, 1.0))
        else:
            if q in sec_low:
                matches.append(Hit(cid, payload, 1.0))
    matches.sort(key=lambda h: (
        _section_sort_key(h.payload.get("section")),
        h.payload.get("page", 0),
        0 if h.payload.get("kind") == "requirement" else 1,
        h.payload.get("req_id") or "",
    ))
    return dedupe(matches)[:limit]


def list_sections(keyword=""):
    """Return a table-of-contents summary of stored sections, optionally filtered by keyword."""
    _get_bm25()
    kw = keyword.strip().lower()
    summary = {}
    for payload in _bm25_payloads:
        sec = (payload.get("section") or "").strip()
        if not sec:
            continue
        if kw and kw not in sec.lower():
            continue
        entry = summary.setdefault(sec, {
            "section": sec,
            "page": payload.get("page", 0),
            "requirements": 0,
            "prose": 0,
        })
        entry["page"] = min(entry["page"], payload.get("page", entry["page"]))
        if payload.get("kind") == "requirement":
            entry["requirements"] += 1
        else:
            entry["prose"] += 1
    return sorted(summary.values(), key=lambda e: _section_sort_key(e["section"]))
