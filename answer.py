"""
Stage 6 - grounded answers with citations, and refusing when the spec doesn't say.

Four layers, from cheapest to most important:
  1. Retrieval gate   : if the reranker's best score is below MIN_RERANK_SCORE, refuse
                        without calling the LLM (only with --rerank; calibrate first, see evaluate.py).
  2. Structured output: the LLM must return JSON - a "supported" flag plus claims. Ollama enforces
                        the schema.
  3. Numbered sources : excerpts are labelled [1]..[k] and citations must be integers, so the model
                        cannot invent a plausible-looking SWS ID. Code maps numbers back to IDs.
  4. Quote check      : every claim must carry a verbatim quote from a cited excerpt. Code checks the
                        quote really is in that excerpt; claims that fail are dropped.
                        If nothing survives, the answer is "I don't know".
"""
import json   # to parse the LLM's JSON reply
import os     # to read the LLM_MODEL environment variable
import re     # to split text into words for the quote check

import requests   # HTTP calls to the local Ollama server

# --- Settings --------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434/api/chat"   # Ollama's chat endpoint on this machine
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.1:8b")   # must match `ollama list`

# Retrieval gate (only applies to reranked hits). None = off. The value sits between the
# negatives' and the positives' top rerank scores from `python evaluate.py --rerank`
# (Dec 2026 run: negatives -9.97..-4.41, answerable 1.15..7.96). Re-check it after re-ingesting.
MIN_RERANK_SCORE = -1

# Quote check: a quote needs at least this many words, and this share of its
# 3-word sequences must appear in the cited excerpt (1.0 = exact, 0.8 tolerates small slips).
MIN_QUOTE_WORDS = 4
QUOTE_MATCH = 0.8

REFUSAL = "I don't know - the retrieved parts of the specification don't answer this."

# Instructions sent to the LLM with every question.
SYSTEM_PROMPT = """You answer questions about an AUTOSAR specification using ONLY the numbered excerpts provided.

Rules:
- Split your answer into short claims.
- For every claim give:
    "citations": the excerpt NUMBERS that state it, e.g. [2] or [1, 3]
    "quote": a passage copied WORD FOR WORD from one of those excerpts that supports the claim
             (at least one full clause; do not shorten, reword or combine passages).
- Do not use outside knowledge, even if you are sure it is correct.
- Several excerpts can be worded almost the same (e.g. one requirement per channel mode).
  Cite the one whose condition matches the question (the same mode, event or API), and copy the
  quote from that excerpt. Prefer excerpts labelled with a requirement ID over section text.
- If the excerpts do not contain the answer, set "supported" to false and return an empty claims list.
  A partial answer is fine if you only claim what the excerpts state.
"""

# JSON schema the LLM's reply must follow. Ollama forces the output into this shape:
# {"supported": true/false, "claims": [{"text": ..., "citations": [1, 3], "quote": ...}, ...]}
SCHEMA = {
    "type": "object",
    "properties": {
        "supported": {"type": "boolean"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "integer"}},
                    "quote": {"type": "string"},
                },
                "required": ["text", "citations", "quote"],
            },
        },
    },
    "required": ["supported", "claims"],
}


def source_key(payload):
    """What a citation means to a human: the requirement ID, or the section for prose chunks."""
    if payload.get("req_id"):
        return payload["req_id"]                            # e.g. "SWS_CANIF_00837"
    section = (payload.get("section") or "").split(" ")[0]   # e.g. "7.13" from "7.13 Receive data flow"
    # Prose chunk -> "SECTION 7.13"; old stage-1 chunk with no section -> "PAGE 48".
    return f"SECTION {section}" if section else f"PAGE {payload.get('page')}"


# ---------- quote verification ----------
def _words(text):
    """Lower-case words only: ignores punctuation, the ⌈ ⌋ brackets and PDF hyphen debris like 'L- -PDUs'."""
    return re.findall(r"[a-z0-9]+", text.lower())


# True if the quote's words appear, in order and unchanged, inside the text.
def quote_exact(quote, text):
    return " ".join(_words(quote)) in " ".join(_words(text))


# True if the quote is in the text exactly, or close enough (fuzzy match).
def quote_in(quote, text):
    q, t = _words(quote), _words(text)
    if len(q) < MIN_QUOTE_WORDS:   # too short to prove anything
        return False
    if " ".join(q) in " ".join(t):  # exact match
        return True
    # Fuzzy match: cut both into overlapping 3-word sequences ("trigrams") and count
    # what share of the quote's trigrams also occur in the text.
    t_grams = {tuple(t[i:i + 3]) for i in range(len(t) - 2)}
    q_grams = [tuple(q[i:i + 3]) for i in range(len(q) - 2)]
    return sum(g in t_grams for g in q_grams) / len(q_grams) >= QUOTE_MATCH


# ---------- citation snapping ----------
def snap_citation(quote, cited_payload):
    """Return the requirement ID(s) whose own text contains the quote.

    The model cites an excerpt NUMBER, but the excerpt may be a prose chunk, or a sibling
    requirement with almost the same wording. What it quoted is more reliable than which
    number it picked, so look the quote up in every requirement chunk:
      - if the cited excerpt is a requirement that contains the quote, keep it;
      - otherwise use the requirement(s) that contain it word for word, then fuzzily.
    Returns [] when no requirement contains the quote (e.g. it comes from an intro paragraph)."""
    from retrieve import all_chunks
    reqs = [p for p in all_chunks() if p.get("kind") == "requirement"]
    # First try exact matching; only if nothing is found, try fuzzy matching.
    for match in (quote_exact, quote_in):
        found = []
        for p in reqs:
            if p["req_id"] not in found and match(quote, p["text"]):
                found.append(p["req_id"])
        if cited_payload.get("req_id") in found:
            return [cited_payload["req_id"]]   # the model's own choice was right: keep it
        if found:
            return found[:2]          # more than two hits means the quote is too generic to pin down
    return []


# ---------- LLM call ----------
def ask_llm(question, hits):
    """Send the numbered excerpts and the question to Ollama and return its parsed JSON reply."""
    # Build the context: each excerpt gets a number [1], [2], ... plus its ID/section and page.
    context = "\n\n".join(
        f"[{i}] ({source_key(h.payload)}, page {h.payload.get('page')})\n{h.payload['text']}"
        for i, h in enumerate(hits, start=1))
    body = {
        "model": LLM_MODEL,
        "stream": False,                        # wait for the full reply instead of streaming tokens
        "format": SCHEMA,                       # Ollama constrains the output to this JSON schema
        "options": {"temperature": 0},          # no randomness: same input -> same answer
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question}"},
        ],
    }
    if LLM_MODEL.startswith("qwen3"):
        body["think"] = False   # qwen3 models would otherwise write long "thinking" text first
    resp = requests.post(OLLAMA_URL, json=body, timeout=300)
    if resp.status_code != 200:
        raise RuntimeError(f"Ollama error {resp.status_code}: {resp.text}")
    # The model's answer is a JSON string inside message.content; turn it into a Python dict.
    return json.loads(resp.json()["message"]["content"])


def verify_output(out, hits):
    """Verify the LLM's structured JSON output against the retrieved hits.
    Checks layers 3 (valid excerpt numbers) and 4 (verbatim quote check + citation snapping)."""
    result = {"refused": False, "reason": "", "claims": [], "dropped": [],
              "invalid_citations": [], "quote_failures": 0, "sources": {}, "snapped": []}

    if not out.get("supported") or not out.get("claims"):
        return {**result, "refused": True, "reason": "model: not supported by excerpts"}

    # 3 + 4. verify each claim: citations must exist, quote must be in a cited excerpt
    for claim in out["claims"]:
        # Check 3: keep only excerpt numbers that really exist (1..number of hits).
        nums = claim.get("citations", [])
        valid = [n for n in nums if isinstance(n, int) and 1 <= n <= len(hits)]
        result["invalid_citations"] += [n for n in nums if n not in valid]
        if not valid:
            result["dropped"].append({"claim": claim, "why": "no valid citation"})
            continue

        # Check 4: the quote must be long enough and must appear in at least one cited excerpt.
        quote = claim.get("quote", "")
        if len(_words(quote)) < MIN_QUOTE_WORDS:
            result["quote_failures"] += 1
            result["dropped"].append({"claim": claim, "why": f"quote shorter than {MIN_QUOTE_WORDS} words"})
            continue
        backing = [n for n in valid if quote_in(quote, hits[n - 1].payload["text"])]   # hits is 0-based, n is 1-based
        if not backing:
            result["quote_failures"] += 1
            result["dropped"].append({"claim": claim, "why": "quote not found in cited excerpt"})
            continue

        # The claim passed: turn excerpt numbers into human citations (requirement IDs / sections).
        keys = []
        for n in backing:          # cite only the excerpts that actually contain the quote
            payload = hits[n - 1].payload
            key = source_key(payload)
            # If the quote belongs to a different requirement than the excerpt cited, cite that one instead.
            snapped = snap_citation(quote, payload)
            if snapped and snapped != [key]:
                result["snapped"].append({"from": key, "to": snapped})
                for rid in snapped:
                    if rid not in keys:
                        keys.append(rid)
                        result["sources"][rid] = _payload_of(rid) or payload
                continue
            # No snapping needed: cite the excerpt as it is.
            if key not in keys:
                keys.append(key)
            result["sources"][key] = payload
        result["claims"].append({"text": claim["text"].strip(), "citations": keys,
                                 "quote": quote.strip()})

    # If every claim was dropped, the answer becomes "I don't know".
    if not result["claims"]:
        return {**result, "refused": True, "reason": "no claim passed the citation and quote checks"}
    return result


def answer(question, hits):
    """Returns a dict:
       refused, reason,
       claims             [{text, citations (source keys), quote}]  - verified claims only
       dropped            [{claim, why}]                             - claims that failed a check
       invalid_citations  [numbers the model cited that don't exist]
       quote_failures     number of claims dropped because the quote wasn't in the cited excerpt
       sources            {source key: payload}"""
    empty = {"refused": False, "reason": "", "claims": [], "dropped": [],
             "invalid_citations": [], "quote_failures": 0, "sources": {}, "snapped": []}

    # 1. retrieval gate
    if not hits:
        return {**empty, "refused": True, "reason": "nothing retrieved"}
    # Refuse early if the best reranked chunk scores too low (set MIN_RERANK_SCORE = None to turn the gate off).
    if MIN_RERANK_SCORE is not None and getattr(hits[0], "reranked", False) \
            and hits[0].score < MIN_RERANK_SCORE:
        return {**empty, "refused": True,
                "reason": f"best rerank score {hits[0].score:.2f} < {MIN_RERANK_SCORE}"}

    # 2. structured generation
    out = ask_llm(question, hits)

    # 3 + 4. deterministic citation and quote verification
    return verify_output(out, hits)


# Find the stored chunk (payload) of a requirement ID, so its section and page can be shown.
def _payload_of(req_id):
    from retrieve import all_chunks
    return next((p for p in all_chunks() if p.get("req_id") == req_id), None)


def render(result):
    """Human-readable answer with inline citations, supporting quotes and a source list."""
    if result["refused"]:
        return f"{REFUSAL}\n(reason: {result['reason']})"
    lines = []
    # Each claim, its citations in [ ], and its supporting quote underneath.
    for c in result["claims"]:
        lines.append(f"- {c['text']} [{', '.join(c['citations'])}]")
        lines.append(f'    "{c["quote"]}"')
    # The list of sources with section and page.
    lines.append("\nSources:")
    for key, p in result["sources"].items():
        lines.append(f"  [{key}] {p.get('section', '')}, page {p.get('page')}")
    # Notes on what the checks changed: dropped claims, moved citations, invalid numbers.
    for d in result["dropped"]:
        lines.append(f"\n(removed: \"{d['claim'].get('text', '')[:80]}\" - {d['why']})")
    for sn in result.get("snapped", []):
        lines.append(f"(citation {sn['from']} -> {', '.join(sn['to'])}: requirement that contains the quote)")
    if result["invalid_citations"]:
        lines.append(f"(model cited excerpts that don't exist: {result['invalid_citations']})")
    return "\n".join(lines)
