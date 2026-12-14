# Stage 7 Requirements & Change Log — Agentic RAG with Self-Correction

This document summarizes all requirements, design decisions, and file-level changes introduced for **Stage 7: Evaluated Agentic RAG** in `AutosarRag`.

---

## 1. Goal & Scope

Upgrade `AutosarRag` from single-shot retrieval (Stages 1–6) to a **multi-step, tool-using, self-correcting Agentic RAG pipeline** powered by Google's free-tier **Gemini Interactions API**, while keeping Stages 1–6 fully local and untouched for direct before/after benchmarking on `validation/testset_CANif.jsonl`.

### Key Requirements
1. **Zero re-ingestion:** Reuse the existing structured Qdrant store (`./qdrant_data`) and its chunk metadata (`kind`, `req_id`, `section`, `page`).
2. **Structured retrieval tools:** Give the agent deterministic tools to follow cross-references, read sibling requirements in a section, and navigate by table of contents.
3. **Grounded synthesis with identical verification:** Enforce the exact same Stage-6 JSON claim schema (`supported`, `claims[].{text, citations, quote}`) and verbatim quote check (`verify_output()`).
4. **Live observability:** Stream tool calls and self-correction steps live to stdout as they execute, with an option to run quietly during batch evaluation.
5. **Bounded, safe self-correction:** Trigger repair only on deterministic verifier failures (never on clean negative refusals) and accept a repair only if it strictly improves verification.
6. **Head-to-head evaluation & trajectory metrics:** Benchmark Stage 7 against Stage 6 in `evaluate.py`, tracking multi-requirement completeness (`all-IDs`, `cited all`) and agent efficiency (`avg tool calls`, `tool usage`, `retries`, `repairs accepted`).

---

## 2. Architecture Overview

```text
Question
   │
   ▼
Phase 1: Evidence Gathering (agent.py — Gemini Interactions API tool loop)
   ├─ search_spec(query, mode, top_k)   → hybrid / bm25 / dense + cross-encoder rerank
   ├─ get_requirement(req_id)           → exact lookup (follows [SWS_...] / [ECUC_...] refs)
   ├─ get_section(section_query, limit) → sibling requirements + prose in a section
   └─ list_sections(keyword)            → spec table of contents navigation
   │   ↳ deduplicated EvidencePool with stable [1..N] excerpt IDs (cap: MAX_EVIDENCE=15)
   ▼
Phase 2: Grounded Synthesis (agent.py + answer.py)
   ├─ Gemini structured JSON output (response_format: application/json + Stage-6 SCHEMA)
   └─ Deterministic verification via answer.verify_output() (valid numbers, quote_in, snap_citation)
   ▼
Phase 3: Verifier-Driven Self-Correction (agent.py, up to MAX_RETRIES=1)
   ├─ Triggered ONLY if verify_output() dropped claims or flagged invalid citation numbers
   ├─ Stateful follow-up via previous_interaction_id with exact failure diagnostics
   └─ Monotonic guard (_result_rank): keeps repaired output only if strictly better
```

---

## 3. File-by-File Changes

### `retrieve.py` (Step 1 — Structured Lookup Tools)
* Added `_section_sort_key()` for natural section ordering (`7.2` before `7.10`).
* Added `get_requirement(req_id)` — case-insensitive exact lookup on `req_id` (strips `[...]` brackets; returns all continuation chunks if a long requirement was split).
* Added `get_section(section_query, limit=12)` — fetches requirements and prose by exact section number prefix (so `7.1` does not match `7.11`) or title substring. Default `limit=12` ensures sections such as `7.25 Partial Networking` (9 requirements, with `SWS_CANIF_00896` at position #9) are not truncated.
* Added `list_sections(keyword="")` — returns a naturally sorted TOC summary (`section`, `page`, `requirements` count, `prose` count).

### `answer.py` (Step 2 — Reusable Verifier)
* Extracted `verify_output(out, hits)` from `answer()` so Stage 6 (`answer.py`) and Stage 7 (`agent.py`) share the exact same citation validation, verbatim quote check (`quote_in`), and citation snapping (`snap_citation`) with zero behavior change to Stages 1–6.

### `agent.py` (Steps 2 & 3 — Gemini Tool Loop, Live Traces & Self-Correction)
* **SDK & API:** Uses `google-genai >= 3.8.0` and the modern `client.interactions.create(...)` Interactions API (`GEMINI_API_KEY` from environment).
* **Tool Declarations & Dispatch (`TOOLS`, `_run_tool`):** Exposes `search_spec`, `get_requirement`, `get_section`, and `list_sections` to Gemini with argument clamping and clean error payloads.
* **`EvidencePool`:** Deduplicates retrieved chunks across tool calls by normalized text, assigns stable 1-based `[1..N]` excerpt IDs, caps pool size at `MAX_EVIDENCE = 15`, and formats excerpts for synthesis.
* **Phase 1 (`gather_evidence`):** Stateful multi-turn loop using `previous_interaction_id` (re-passing interaction-scoped `tools`, `system_instruction`, and `generation_config`), supporting parallel tool calls up to `MAX_STEPS = 4`.
* **Live Trace Streaming:** Streams each tool call immediately before execution (`Step N | tool(args) -> `) and appends results (`X found (Y new) [sources]`) on completion with `flush=True`. Controlled via `verbose=True` (CLI `--quiet` disables).
* **Phase 2 (`synthesize_with_gemini`):** Enforces Stage-6 JSON `SCHEMA` via `response_format={"type": "text", "mime_type": "application/json", "schema": SCHEMA}` and returns `(parsed_json, interaction_id)`.
* **Phase 3 (`_build_repair_feedback`, `repair_with_gemini`, `_result_rank`):**
  * Triggers only when `best["dropped"]` or `best["invalid_citations"]` is non-empty (clean negative refusals trigger `0` retries).
  * Chains onto Phase 2 via `previous_interaction_id` so excerpts are not re-sent.
  * Compares `(not refused, verified_claims, -(dropped + invalid_citations))` and accepts the repair only on strict improvement.
  * Records `retries` and per-attempt `repairs` metadata in the returned result dict.
* **Standalone CLI:** Supports `--max-steps`, `--max-retries`, `--model`, `--show-pool`, and `--quiet`.

### `ask.py` (Step 4 — Unified CLI)
* Added `--agent`, `--max-steps`, `--max-retries`, `--model`, and `--quiet`.
* Lazily imports `agent.py` only when `--agent` is passed so local Stages 1–6 remain decoupled from `google-genai`.
* Supports `--show-chunks` in agent mode to inspect the gathered `EvidencePool`.

### `evaluate.py` (Step 4 — Agentic & Multi-Requirement Evaluation)
* Added `--agent`, `--max-steps`, `--max-retries`, `--model`, `--delay` (free-tier RPM pacing), `--verbose`, and configurable `--out-dir` (default `results/`, replacing the previously hardcoded `resultsllama3.1_8b` folder).
* Added `all_expected_retrieved()` (`all-IDs`) and `cited_all` (`cited all IDs`) to measure full coverage on multi-requirement questions in both classic and agent modes.
* Added **`=== Agent Trajectory ===`** summary section and saved JSON fields:
  * `avg_tool_calls` (overall, answerable, negative)
  * `avg_pool_size`
  * `tool_usage` breakdown per tool name
  * `retries_triggered` and `repairs_accepted`
  * Per-question `trace` and `repairs` logs.

### `requirements.txt`, `.gitignore`, & `README.md`
* **`requirements.txt`:** Added `google-genai>=3.8.0`.
* **`.gitignore`:** Added `.env` to avoid accidentally committing API keys.
* **`README.md`:** Documented Stage 7 in the stages table, requirements, `ask.py --agent`, `Agentic mode (agent.py)` (tools, API key setup, flags, self-correction behavior), `evaluate.py --agent` metrics, repository layout, and tuning knobs.

---

## 4. Configuration & Free-Tier Model Options

| Setting | Env Var / Flag | Default | Notes |
|---|---|---|---|
| API Key | `GEMINI_API_KEY` | *(required for Stage 7)* | Free key from Google AI Studio (`aistudio.google.com/apikey`) |
| Model | `GEMINI_MODEL` / `--model` | `gemini-4-hydrogen` | See alternatives below for higher free-tier RPD / lower latency |
| Thinking Level | `THINKING_LEVEL` | `low` | `low` is minimum for Gemini 4; `minimal` works on Flash-Lite / `gemini-3.6-flash` |
| Max Tool Steps | `--max-steps` | `4` | Upper bound on Phase 1 tool-calling rounds |
| Max Self-Correction Retries | `--max-retries` | `1` | Set `0` to A/B test without Phase 3 repair |
| Evidence Pool Cap | `MAX_EVIDENCE` | `15` | Max unique chunks passed to synthesis |
| Eval Pacing Delay | `--delay` | `0.0` | Recommended `--delay 2` during 30-question free-tier evals |

### Recommended Free-Tier Alternative Models
If you hit the daily RPD limit on `gemini-4-hydrogen` or want lower latency, each model has a separate RPD pool:
* **`gemini-3.5-flash-lite`** (`THINKING_LEVEL=minimal`) — fastest & highest throughput with function calling + structured JSON output.
* **`gemini-3.1-flash-lite`** (`THINKING_LEVEL=minimal`) — lightweight high-RPD fallback.
* **`gemini-3.6-flash`** / **`gemini-3.8-flash`** — mid-tier reasoning fallbacks.
* **`gemma-4-31b-it`** / **`gemma-4-26b-a4b-it`** — open-weight Gemma 4 models hosted on AI Studio.

---

## 5. Verification Summary

All Stage 7 components were verified locally against `./qdrant_data`:
1. **Structured lookups (`retrieve.py`):** Confirmed `get_requirement('[SWS_CANIF_00751]')`, `get_section('7.25')` (all 9 requirements including `SWS_CANIF_00896`), and `list_sections('partial')`.
2. **EvidencePool & Verifier (`agent.py` + `answer.py`):** Verified deduplication across overlapping lookups and verbatim quote verification mapping `[1]` → `SWS_CANIF_00751`.
3. **Live trace streaming:** Verified live step-by-step stdout output with `flush=True`.
4. **Self-correction scenarios (3/3 passed):**
   * *Scenario A:* Paraphrased quote fails verifier → stateful repair turn via `previous_interaction_id` recovers verbatim quote (`accepted`).
   * *Scenario B:* Regressing repair is rejected by `_result_rank` (`kept previous`).
   * *Scenario C:* Clean negative refusal triggers `0` retries.
5. **CLI & Evaluation (`ask.py`, `evaluate.py`):** Verified `ask.py --help`, classic `evaluate.py --mode bm25`, and mock end-to-end `evaluate.py --agent` with retrieval, answer, and trajectory summaries.

---

## 6. Known Performance Notes & Next Optimization Ideas

* **Latency & RPD usage:** Each agentic question currently makes 3–5 sequential Gemini calls (tool loop turns + stop note + separate synthesis call + optional repair) plus local CPU cold-start loading of `bge-small` and `ms-marco-MiniLM` on single CLI runs.
* **Planned optimization:** Pre-seed Turn 1 locally with top-5 hybrid results and combine tool calling with `response_format` JSON output in a single loop—reducing most questions from 4–5 API calls down to 1–2.
* **Future Stage 8 ideas:** Add a Gemini LLM-as-a-Judge scorer for faithfulness/completeness and expand `validation/testset_CANif.jsonl` with harder multi-hop cross-reference questions.
