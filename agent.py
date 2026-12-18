"""
Stage 7 - Agentic RAG with Gemini Interactions API (Tool Calling + Self-Correction).

Instead of running one fixed search(question, k=5), a Gemini agent decides which
retrieval tools to call, inspects what came back, follows cross-references, checks
sibling requirements in the same section, and stops once it has enough evidence
(or confirms the specification does not answer the question).

Three clear phases:
  Phase 1 - Evidence gathering (multi-turn Gemini function calling loop):
            Tools: search_spec, get_requirement, get_section, list_sections.
            Every retrieved chunk enters an EvidencePool with a stable [1..N] ID.
  Phase 2 - Grounded synthesis (Gemini structured JSON output + answer.py verifier):
            Uses the exact same JSON schema and verbatim quote check as Stage 6,
            so Stage 6 and Stage 7 are directly comparable on the same metrics.
  Phase 3 - Verifier-driven self-correction (bounded repair loop):
            If verify_output() drops claims (bad quote / wrong citation number),
            feeds the exact deterministic errors back to Gemini for a targeted repair
            and keeps the new result only if it strictly improves verification.

Requires:
  pip install -U google-genai
  $env:GEMINI_API_KEY = "your-free-key-from-aistudio.google.com"

Usage:
  python agent.py "Which events cause CanIf to switch off the partial networking transmit filter again?"
"""
import argparse
import json
import os

from answer import SCHEMA, SYSTEM_PROMPT as ANSWER_SYSTEM_PROMPT, render, source_key, verify_output
from retrieve import get_requirement, get_section, list_sections, search

# --- Settings --------------------------------------------------------------
# Fast, balanced Gemini 4 model for agentic tool use. Override with GEMINI_MODEL env var.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
# Low thinking keeps multi-step tool loops fast and light on free-tier quota.
THINKING_LEVEL = os.environ.get("THINKING_LEVEL", "low")

MAX_STEPS = 4        # max tool-calling rounds before moving to synthesis
MAX_EVIDENCE = 15    # cap on unique excerpts kept in the evidence pool
MAX_RETRIES = 1      # max verifier-driven self-correction turns after synthesis

AGENT_SYSTEM_PROMPT = """You are an AUTOSAR specification research agent.
Your job is to gather all specification excerpts needed to answer the user's question accurately, using ONLY the provided tools.

Research strategy:
1. Start with `search_spec` (default mode="hybrid"). Use mode="bm25" when looking up exact identifiers (like SWS_CANIF_00837, CANIF_E_UNINIT, or API names).
2. If an excerpt mentions another requirement ID (e.g. "see [SWS_CANIF_00559]"), call `get_requirement` to fetch it directly.
3. If the question asks for ALL events/conditions/cases, or has multiple parts, call `get_section` on the relevant section number so you do not miss sibling requirements.
4. If your first search misses or looks weak, call `list_sections` with a keyword to navigate by table of contents, or rewrite your search query using AUTOSAR terms.
5. If 1-2 targeted searches and a quick section check show the topic is NOT covered by this specification (for example hardware bus termination or a different AUTOSAR module like CanTp/Dcm), STOP immediately instead of looping.
6. When you have gathered enough excerpts (or confirmed the spec does not cover the question), stop calling tools and reply with a brief 1-sentence summary of what you found.
"""

# --- Tool declarations (Gemini Interactions API format) --------------------
TOOLS = [
    {
        "type": "function",
        "name": "search_spec",
        "description": (
            "Search the AUTOSAR specification using hybrid (dense + BM25), bm25 (exact tokens), "
            "or dense (semantic) retrieval with cross-encoder reranking."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query (natural language or AUTOSAR identifiers).",
                },
                "mode": {
                    "type": "string",
                    "enum": ["hybrid", "bm25", "dense"],
                    "description": "Retrieval mode. Default 'hybrid'; use 'bm25' for exact symbol names.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of excerpts to return (1 to 8, default 5).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "get_requirement",
        "description": "Fetch the exact specification text of a requirement by ID, e.g. 'SWS_CANIF_00837'.",
        "parameters": {
            "type": "object",
            "properties": {
                "req_id": {
                    "type": "string",
                    "description": "Exact requirement ID such as SWS_CANIF_00837 or ECUC_CanIf_00637.",
                },
            },
            "required": ["req_id"],
        },
    },
    {
        "type": "function",
        "name": "get_section",
        "description": (
            "Fetch requirements and prose from a specification section by section number "
            "(e.g. '7.25') or title substring (e.g. 'Partial Networking')."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "section_query": {
                    "type": "string",
                    "description": "Section number like '7.25' or heading keyword like 'Buffer'.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of chunks to return (1 to 15, default 12).",
                },
            },
            "required": ["section_query"],
        },
    },
    {
        "type": "function",
        "name": "list_sections",
        "description": "List sections in the specification table of contents, optionally filtered by a keyword.",
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {
                    "type": "string",
                    "description": "Optional substring filter (e.g. 'buffer', 'wake', 'filter'). Empty lists all.",
                },
            },
        },
    },
]


# --- Evidence pool ---------------------------------------------------------
class EvidencePool:
    """Stores unique retrieved chunks across tool calls with stable 1-based [1..N] numbers."""

    def __init__(self, max_size=MAX_EVIDENCE):
        self.max_size = max_size
        self.hits = []      # ordered list of Hit objects
        self._seen = {}     # normalized text -> 1-based excerpt number

    def add(self, hits):
        """Add hits to the pool; return list of (excerpt_num, Hit, is_new)."""
        out = []
        for h in hits:
            norm = " ".join(h.payload["text"].split())
            if norm in self._seen:
                num = self._seen[norm]
                out.append((num, self.hits[num - 1], False))
                continue
            if len(self.hits) >= self.max_size:
                continue
            self.hits.append(h)
            num = len(self.hits)
            self._seen[norm] = num
            out.append((num, h, True))
        return out

    def format_for_synthesis(self):
        """Format the entire evidence pool as numbered [1]..[N] excerpts for grounded answering."""
        return "\n\n".join(
            f"[{i}] ({source_key(h.payload)}, page {h.payload.get('page')})\n{h.payload['text']}"
            for i, h in enumerate(self.hits, start=1)
        )


# --- Gemini client helper --------------------------------------------------
_client = None


def _get_client():
    """Create the Google GenAI client once (reads GEMINI_API_KEY from the environment)."""
    global _client
    if _client is None:
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "google-genai SDK is not installed. Run: pip install -U google-genai"
            ) from exc
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Get a free key at https://aistudio.google.com/apikey "
                "and run: $env:GEMINI_API_KEY = 'your-key'"
            )
        _client = genai.Client()
    return _client


# --- Tool execution --------------------------------------------------------
def _int_arg(args, key, default, lo, hi):
    """Read an integer tool argument, falling back to the default when the model sends
    something that is not a number (e.g. "five" or null), and clamp it to [lo, hi]."""
    try:
        value = int(args.get(key, default))
    except (TypeError, ValueError, OverflowError):
        value = default
    return max(lo, min(value, hi))


def _safe_run_tool(name, args, pool):
    """Run a tool, but turn any exception into an error payload for the model,
    so one bad call (or a retrieval failure) does not crash the whole agent run."""
    try:
        return _run_tool(name, args, pool)
    except Exception as exc:   # any tool failure goes back to the model as an error
        safe_args = dict(args) if isinstance(args, dict) else {"raw": args}
        trace = {"tool": name, "args": safe_args, "found": 0, "new_excerpts": 0,
                 "sources": [], "error": f"{type(exc).__name__}: {exc}"}
        return {"error": f"Tool {name!r} failed: {type(exc).__name__}: {exc}"}, trace


def _run_tool(name, args, pool):
    """Execute one local retrieval tool, update the EvidencePool, and return (tool_payload, trace_entry)."""
    args = args or {}

    if name == "search_spec":
        query = str(args.get("query", "")).strip()
        mode = args.get("mode", "hybrid")
        if mode not in ("hybrid", "bm25", "dense"):
            mode = "hybrid"
        top_k = _int_arg(args, "top_k", 5, 1, 8)
        hits = search(query, k=top_k, mode=mode, rerank_results=True) if query else []
        added = pool.add(hits)
        excerpts = [
            {
                "excerpt": num,
                "source": source_key(h.payload),
                "section": h.payload.get("section", ""),
                "page": h.payload.get("page"),
                "score": round(float(h.score), 3),
                "text": h.payload["text"],
            }
            for num, h, _ in added
        ]
        trace = {
            "tool": name,
            "args": {"query": query, "mode": mode, "top_k": top_k},
            "found": len(hits),
            "new_excerpts": sum(1 for _, _, is_new in added if is_new),
            "sources": [e["source"] for e in excerpts],
        }
        return {"excerpts": excerpts, "pool_size": len(pool.hits)}, trace

    if name == "get_requirement":
        req_id = str(args.get("req_id", "")).strip()
        hits = get_requirement(req_id)
        added = pool.add(hits)
        excerpts = [
            {
                "excerpt": num,
                "source": source_key(h.payload),
                "section": h.payload.get("section", ""),
                "page": h.payload.get("page"),
                "text": h.payload["text"],
            }
            for num, h, _ in added
        ]
        trace = {
            "tool": name,
            "args": {"req_id": req_id},
            "found": len(hits),
            "new_excerpts": sum(1 for _, _, is_new in added if is_new),
            "sources": [e["source"] for e in excerpts],
        }
        if not excerpts:
            return {"error": f"No requirement found with ID {req_id!r}."}, trace
        return {"excerpts": excerpts, "pool_size": len(pool.hits)}, trace

    if name == "get_section":
        section_query = str(args.get("section_query", "")).strip()
        limit = _int_arg(args, "limit", 12, 1, 15)
        hits = get_section(section_query, limit=limit)
        added = pool.add(hits)
        excerpts = [
            {
                "excerpt": num,
                "source": source_key(h.payload),
                "section": h.payload.get("section", ""),
                "page": h.payload.get("page"),
                "text": h.payload["text"],
            }
            for num, h, _ in added
        ]
        trace = {
            "tool": name,
            "args": {"section_query": section_query, "limit": limit},
            "found": len(hits),
            "new_excerpts": sum(1 for _, _, is_new in added if is_new),
            "sources": [e["source"] for e in excerpts],
        }
        if not excerpts:
            return {"error": f"No section matched {section_query!r}."}, trace
        return {"excerpts": excerpts, "pool_size": len(pool.hits)}, trace

    if name == "list_sections":
        keyword = str(args.get("keyword", "")).strip()
        sections = list_sections(keyword)
        trace = {
            "tool": name,
            "args": {"keyword": keyword},
            "found": len(sections),
            "new_excerpts": 0,
            "sources": [s["section"] for s in sections[:5]],
        }
        # Cap list output so an unfiltered TOC lookup stays compact.
        return {"sections": sections[:40], "total": len(sections)}, trace

    trace = {"tool": name, "args": args, "found": 0, "new_excerpts": 0, "sources": []}
    return {"error": f"Unknown tool: {name!r}"}, trace


# --- Trace formatting helpers ----------------------------------------------
def _format_args(args):
    return ", ".join(f"{k}={v!r}" for k, v in (args or {}).items() if v != "")


def _format_sources(sources):
    preview = ", ".join(sources[:5])
    if len(sources) > 5:
        preview += f", +{len(sources) - 5} more"
    return preview


def format_trace_line(t):
    """Format one trace entry as a single readable line."""
    return (
        f"  Step {t['step']} | {t['tool']}({_format_args(t['args'])}) -> "
        f"{t['found']} found ({t['new_excerpts']} new) [{_format_sources(t['sources'])}]"
        + (f" ERROR {t['error']}" if t.get("error") else "")
    )


def render_trace(trace):
    """Pretty-print the full sequence of tool calls the agent made."""
    if not trace:
        return "(no tool calls)"
    return "\n".join(format_trace_line(t) for t in trace)


# --- Phase 1: Agentic retrieval loop ---------------------------------------
def gather_evidence(question, max_steps=MAX_STEPS, model=GEMINI_MODEL, verbose=True):
    """Run the Gemini Interactions API tool loop until the agent has enough evidence or hits max_steps.
    When verbose=True, prints each tool call live as it runs.
    Returns (EvidencePool, trace_list, notes_text)."""
    client = _get_client()
    pool = EvidencePool()
    trace = []

    if verbose:
        print(f"\n=== Agent Trace ({model}) ===", flush=True)

    current_input = f"Question: {question}"
    previous_id = None
    notes = ""

    for step_num in range(1, max_steps + 1):
        # In the Interactions API, tools, system_instruction, and generation_config are
        # interaction-scoped, so we pass them on every turn alongside previous_interaction_id.
        interaction = client.interactions.create(
            model=model,
            input=current_input,
            system_instruction=AGENT_SYSTEM_PROMPT,
            tools=TOOLS,
            generation_config={"thinking_level": THINKING_LEVEL},
            previous_interaction_id=previous_id,
        )
        previous_id = interaction.id

        function_results = []
        for step in interaction.steps or []:
            if step.type == "function_call":
                if verbose:
                    print(
                        f"  Step {step_num} | {step.name}({_format_args(step.arguments)}) -> ",
                        end="",
                        flush=True,
                    )
                payload, tr = _safe_run_tool(step.name, step.arguments, pool)
                tr["step"] = step_num
                trace.append(tr)
                if verbose:
                    print(
                        f"{tr['found']} found ({tr['new_excerpts']} new) "
                        f"[{_format_sources(tr['sources'])}]"
                        + (f" ERROR {tr['error']}" if tr.get("error") else ""),
                        flush=True,
                    )
                function_results.append({
                    "type": "function_result",
                    "name": step.name,
                    "call_id": step.id,
                    "result": [{"type": "text", "text": json.dumps(payload)}],
                })

        # No more tool calls -> agent is ready to answer.
        if not function_results:
            notes = (interaction.output_text or "").strip()
            break

        # Send all tool results back in the next turn (supports parallel tool calls natively).
        current_input = function_results

    if verbose:
        if not trace:
            print("  (no tool calls)", flush=True)
        if notes:
            print(f"  Agent note: {notes}", flush=True)
        print(
            f"  Done gathering: {len(trace)} tool calls, {len(pool.hits)} unique excerpts.",
            flush=True,
        )

    return pool, trace, notes


# --- Phase 2: Grounded structured synthesis --------------------------------
def synthesize_with_gemini(question, pool, model=GEMINI_MODEL):
    """Ask Gemini to produce the strict Stage-6 JSON answer over the numbered EvidencePool.
    Returns (parsed_json_dict, interaction_id) so Phase 3 can chain a repair turn if needed."""
    client = _get_client()
    context = pool.format_for_synthesis()
    interaction = client.interactions.create(
        model=model,
        input=f"Excerpts:\n{context}\n\nQuestion: {question}",
        system_instruction=ANSWER_SYSTEM_PROMPT,
        generation_config={"thinking_level": THINKING_LEVEL},
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": SCHEMA,
        },
    )
    return json.loads(interaction.output_text), interaction.id


# --- Phase 3: Verifier-driven self-correction ------------------------------
def _result_rank(res):
    """Comparable score for choosing the better verified result (higher is better).
    Prefers non-refused answers, more verified claims, and fewer verifier errors."""
    return (
        0 if res["refused"] else 1,
        len(res["claims"]),
        -(len(res["dropped"]) + len(res["invalid_citations"])),
    )


def _build_repair_feedback(result, num_excerpts):
    """Turn deterministic verifier failures into an actionable repair prompt for Gemini."""
    issues = []
    for i, d in enumerate(result["dropped"], start=1):
        claim = d.get("claim", {})
        issues.append(
            f"{i}. Dropped claim: {claim.get('text', '')!r}\n"
            f"   Cited: {claim.get('citations')} | Quote: {claim.get('quote', '')!r}\n"
            f"   Reason: {d['why']}"
        )
    if result["invalid_citations"]:
        issues.append(
            f"- Out-of-range excerpt numbers cited: {result['invalid_citations']} "
            f"(valid numbers are 1..{num_excerpts})."
        )

    return (
        "Your previous JSON answer had deterministic citation/quote verification failures:\n"
        + "\n".join(issues)
        + "\n\nPlease return a corrected complete JSON answer following the exact same schema:\n"
        "- Keep all valid claims that already passed.\n"
        "- For each failed claim, either fix its excerpt number (1.."
        f"{num_excerpts}) and copy a contiguous WORD-FOR-WORD quote of at least 4 words "
        "directly from that excerpt, OR remove the claim if no excerpt actually states it.\n"
        "- Do not invent quotes or use outside knowledge."
    )


def repair_with_gemini(feedback, previous_interaction_id, model=GEMINI_MODEL):
    """Send verifier feedback as a stateful follow-up turn to repair failed citations/quotes.
    Reuses previous_interaction_id so the numbered excerpts are already in server context."""
    client = _get_client()
    interaction = client.interactions.create(
        model=model,
        input=feedback,
        system_instruction=ANSWER_SYSTEM_PROMPT,
        generation_config={"thinking_level": THINKING_LEVEL},
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": SCHEMA,
        },
        previous_interaction_id=previous_interaction_id,
    )
    return json.loads(interaction.output_text), interaction.id


def ask_agent(question, max_steps=MAX_STEPS, max_retries=MAX_RETRIES, model=GEMINI_MODEL, verbose=True):
    """Full Stage 7 pipeline:
      1. Gather evidence via Gemini tool calling
      2. Synthesize strict JSON claims + deterministic quote verification
      3. Self-correct if verification dropped claims or flagged invalid citations
    When verbose=True (default), streams tool-call and self-correction traces live.
    Returns an answer.py-compatible result dict plus 'hits', 'trace', 'notes', 'retries', 'repairs'."""
    pool, trace, notes = gather_evidence(
        question, max_steps=max_steps, model=model, verbose=verbose
    )

    if not pool.hits:
        return {
            "refused": True,
            "reason": "agent retrieved no excerpts",
            "claims": [],
            "dropped": [],
            "invalid_citations": [],
            "quote_failures": 0,
            "sources": {},
            "snapped": [],
            "hits": [],
            "trace": trace,
            "notes": notes,
            "retries": 0,
            "repairs": [],
        }

    if verbose:
        print("  Synthesizing grounded answer...", flush=True)
    out, synth_id = synthesize_with_gemini(question, pool, model=model)
    best = verify_output(out, pool.hits)
    repairs = []

    # Self-correction triggers ONLY when deterministic verification caught a concrete error
    # (dropped claims or invalid citation numbers). Clean refusals on negative questions
    # have 0 dropped claims and are NOT retried, avoiding hallucination pressure.
    for attempt in range(1, max_retries + 1):
        if not best["dropped"] and not best["invalid_citations"]:
            break

        reasons = ", ".join(sorted({d["why"] for d in best["dropped"]}))
        if best["invalid_citations"]:
            reasons = (reasons + ", " if reasons else "") + "invalid citation number"
        if verbose:
            print(
                f"  Verifier caught issues ({reasons}) -> self-correcting (retry {attempt}/{max_retries})...",
                flush=True,
            )

        feedback = _build_repair_feedback(best, len(pool.hits))
        repaired_out, synth_id = repair_with_gemini(feedback, synth_id, model=model)
        candidate = verify_output(repaired_out, pool.hits)

        accepted = _result_rank(candidate) > _result_rank(best)
        repairs.append({
            "attempt": attempt,
            "before": {
                "refused": best["refused"],
                "claims": len(best["claims"]),
                "dropped": len(best["dropped"]),
                "invalid_citations": len(best["invalid_citations"]),
            },
            "after": {
                "refused": candidate["refused"],
                "claims": len(candidate["claims"]),
                "dropped": len(candidate["dropped"]),
                "invalid_citations": len(candidate["invalid_citations"]),
            },
            "accepted": accepted,
        })
        if accepted:
            best = candidate

        if verbose:
            status = "accepted" if accepted else "kept previous"
            print(
                f"  Repair {attempt}: {len(candidate['claims'])} verified claims, "
                f"{len(candidate['dropped'])} dropped ({status})",
                flush=True,
            )

    best["hits"] = pool.hits
    best["trace"] = trace
    best["notes"] = notes
    best["retries"] = len(repairs)
    best["repairs"] = repairs
    return best


def main():
    parser = argparse.ArgumentParser(description="Stage 7 - Agentic RAG with Gemini Interactions API")
    parser.add_argument("question")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES,
                        help="max verifier-driven self-correction retries (0 to disable)")
    parser.add_argument("--model", default=GEMINI_MODEL)
    parser.add_argument("--show-pool", action="store_true", help="print all excerpts gathered in the evidence pool")
    parser.add_argument("--quiet", action="store_true", help="hide live tool-call traces")
    args = parser.parse_args()

    res = ask_agent(
        args.question,
        max_steps=args.max_steps,
        max_retries=args.max_retries,
        model=args.model,
        verbose=not args.quiet,
    )

    if args.show_pool:
        print("\n=== Evidence Pool ===")
        for i, h in enumerate(res["hits"], start=1):
            print(f"[{i}] {source_key(h.payload)} (page {h.payload.get('page')})")

    print("\n=== Answer ===")
    print(render(res))


if __name__ == "__main__":
    main()
