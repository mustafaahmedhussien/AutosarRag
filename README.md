# AutosarRag

A small, fully local retrieval-augmented generation (RAG) pipeline for asking questions about AUTOSAR specifications. It reads a spec PDF (built and tested on the AUTOSAR Classic Platform **SWS CAN Interface**), stores it in a local Qdrant vector store, retrieves the most relevant requirements for a question, and asks a local LLM through Ollama for an answer that cites the requirement IDs it relies on. If the retrieved parts of the spec don't support an answer, it says "I don't know" instead of guessing.

Everything in Stages 1–6 runs locally on your machine with no cloud APIs or API keys. Stage 7 (`agent.py`) adds an optional agentic retrieval mode powered by Google's free Gemini API (`gemini-4-hydrogen`).

The repository is organised as a series of stages, each one an improvement over the last, with an evaluation script and saved results so the effect of each change can be measured.

## How it works

```
spec PDF ──► ingest_structured.py ──► Qdrant (./qdrant_data)
                                          │
question ──► retrieve.py ─────────────────┘
               dense (bge-small) + BM25  →  Reciprocal Rank Fusion  →  optional cross-encoder rerank
                     │
                     ▼
             answer.py  →  Ollama (llama3.1:8b)  →  JSON claims with numbered citations
                     │
                     ▼
             quote check: every claim must quote its cited excerpt verbatim, or it is dropped
```

| Stage | What changes | File |
|---|---|---|
| 1. Naive ingest | Fixed-size 1,500-character windows with 200 characters of overlap | `ingest.py` |
| 3. Structure-aware ingest | One chunk per requirement (`[SWS_…]`, `[ECUC_…]`) with its section heading attached; text between requirements becomes "prose" chunks; page headers and footers removed; hyphenated line breaks rejoined | `ingest_structured.py` |
| 4. Hybrid retrieval | Dense search (embeddings in Qdrant) plus BM25 keyword search, fused with Reciprocal Rank Fusion. Dense handles meaning; BM25 handles exact tokens like `SWS_CANIF_00837` or `CANIF_E_UNINIT` | `retrieve.py` |
| 5. Reranking | Optional cross-encoder re-scores the top 30 candidates and keeps the best k | `retrieve.py` |
| 6. Grounded answers | Excerpts are numbered `[1]..[k]` so the model can't invent requirement IDs; Ollama enforces a JSON schema; each claim must carry a verbatim quote that the code checks against the cited excerpt; nothing left means "I don't know" | `answer.py` |
| 7. Agentic retrieval + self-correction | Gemini calls local retrieval tools (`search_spec`, `get_requirement`, `get_section`, `list_sections`) in a multi-step loop, builds a deduplicated evidence pool, produces a grounded JSON answer, and runs a bounded verifier-driven repair turn if any claim fails citation or quote verification | `agent.py` |

Stage 2 was an evaluation-only step (building the test set), so it has no script of its own.

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com) running locally, with a model pulled (default `llama3.1:8b`) for Stages 1–6
- Optional (for Stage 7 `agent.py`): a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) and `google-genai>=3.8.0` (included in `requirements.txt`)
- The AUTOSAR spec PDF. It is not included in this repository; download it from [autosar.org](https://www.autosar.org/standards). The pipeline was developed against `AUTOSAR_CP_SWS_CANInterface.pdf`.

The embedding model (`BAAI/bge-small-en-v1.5`) and reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) are downloaded from Hugging Face automatically on first use.

## Setup

```bash
git clone https://github.com/mustafaahmedhussien/AutosarRag.git
cd AutosarRag

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

ollama pull llama3.1:8b
```

Put the spec PDF in the project folder, then build the vector store:

```bash
# Optional: preview a few chunks without storing anything
python ingest_structured.py AUTOSAR_CP_SWS_CANInterface.pdf --preview 5

# Build ./qdrant_data (wipes any previous store first)
python ingest_structured.py AUTOSAR_CP_SWS_CANInterface.pdf
```
Use `--module` to change the module name written into each chunk header if you ingest a spec other than CanIf (default `CanIf`).

## Asking questions

```bash
python ask.py "What does CanIf_SetBaudrate call?"
python ask.py --rerank --show-chunks "What happens if the transmit buffer is full?"
python ask.py --mode dense "When does CanIf go offline?"
python ask.py --agent "Which events cause CanIf to switch off the partial networking transmit filter again?"
```

| Option | Meaning |
|---|---|
| `--mode dense\|bm25\|hybrid` | Retrieval method (default `hybrid`) |
| `--rerank` | Rerank 30 candidates with the cross-encoder |
| `--show-chunks` | Print the first 400 characters of each retrieved chunk (or evidence pool with `--agent`) |
| `--agent` | Stage 7: run the Gemini agentic retrieval + self-correction pipeline (`agent.py`) |

The output lists the retrieved chunks (page, score, requirement ID), followed by the answer with each claim's citation and supporting quote.

To use a different Ollama model, set `LLM_MODEL`:

```bash
LLM_MODEL=qwen2.5:7b python ask.py "..."
```

## Agentic mode (`agent.py`)

For multi-requirement questions or questions that follow cross-references, `agent.py` lets Gemini (`gemini-4-hydrogen` via the Interactions API) drive retrieval across multiple tool calls instead of a single fixed top-5 search:

- `search_spec(query, mode, top_k)` — hybrid, BM25, or dense search with cross-encoder reranking
- `get_requirement(req_id)` — exact lookup of a referenced requirement ID (e.g. `SWS_CANIF_00837`)
- `get_section(section_query, limit)` — fetch sibling requirements and prose from a section (e.g. `7.25`)
- `list_sections(keyword)` — inspect the specification table of contents when searches miss

Set your Gemini API key (free tier from [Google AI Studio](https://aistudio.google.com/apikey)):

```bash
export GEMINI_API_KEY="your-api-key"       # Linux / macOS
# PowerShell: $env:GEMINI_API_KEY = "your-api-key"
```

Then ask a question (either via `agent.py` directly or `ask.py --agent`):

```bash
python agent.py "Which events cause CanIf to switch off the partial networking transmit filter again?"
python agent.py --show-pool "What happens to transmit requests when a CAN controller is stopped?"
python agent.py --max-steps 6 --max-retries 1 --model gemini-4-hydrogen "What does CanIf_SetBaudrate call?"
python agent.py --quiet "What termination resistance is required at each end of a CAN bus?"
```

| Option | Meaning |
|---|---|
| `--max-steps N` | Maximum tool-calling rounds before synthesis (default `4`) |
| `--max-retries N` | Maximum verifier-driven self-correction retries after synthesis (default `1`; `0` to disable) |
| `--model NAME` | Gemini model to use (default `GEMINI_MODEL` env var or `gemini-4-hydrogen`) |
| `--show-pool` | Print every unique excerpt gathered in the evidence pool |
| `--quiet` | Hide live tool-call traces while the agent runs |

Tool-call traces and self-correction retries stream live as they happen. If `verify_output()` drops a claim (bad quote or invalid excerpt number), `agent.py` feeds the exact deterministic failure back to Gemini via `previous_interaction_id` and accepts the repair only if it strictly improves verification. Clean refusals on negative questions trigger `0` retries.

## Evaluation

`validation/testset_CANif.jsonl` holds 30 hand-written questions about the CAN Interface spec: 26 answerable ones (behaviour, exact-term and multi-requirement questions), each tagged with the requirement IDs that answer it, and 4 negative questions the spec does not answer.

```bash
python evaluate.py --testset validation/testset_CANif.jsonl                                  # retrieval only, fast, no LLM
python evaluate.py --testset validation/testset_CANif.jsonl --rerank                         # add the cross-encoder
python evaluate.py --testset validation/testset_CANif.jsonl --rerank --answers               # also score LLM answers (slow)
python evaluate.py --testset validation/testset_CANif.jsonl --rerank --answers --label stage6-cited   # save results as JSON
python evaluate.py --testset validation/testset_CANif.jsonl --agent --delay 2 --label stage7-agent    # Stage 7 agentic eval (free-tier friendly pacing)
```

Metrics:

- **hit@1 / hit@5 (or hit@pool with `--agent`)**: the expected requirement is the top chunk / in the top 5 (or gathered pool)
- **all-IDs**: every expected requirement ID was retrieved (key metric for multi-requirement questions)
- **MRR**: mean reciprocal rank of the first correct chunk
- **cited / cited all**: a surviving claim cites an expected requirement ID / every expected ID
- **false refusals**: an answerable question got "I don't know"
- **refused**: a negative question correctly got "I don't know"
- **bad citations / quote failures**: citations to non-existent excerpts, and claims dropped because their quote wasn't found in the cited excerpt
- **Agent trajectory (`--agent`)**: average tool calls (answerable vs. negative), average evidence pool size, per-tool usage counts, and self-corrections triggered/accepted

With `--rerank`, it also prints the top reranker score for answerable versus negative questions, which you can use to calibrate `MIN_RERANK_SCORE` in `answer.py` (default `-1`, set from an earlier run; set it to `None` to turn the retrieval gate off).

Use `--out-dir` to choose where `--label` saves JSON files (default `results/`).

### Results so far

Measured on the 26 answerable questions (negatives were refused 100% of the time in every run that scored answers).

| Run | hit@1 | hit@5 | MRR | cited | false refusals |
|---|---|---|---|---|---|
| Stage 1, naive chunks | 27% | 62% | 0.42 | 15% | |
| Stage 3, structured chunks (dense) | 42% | 69% | 0.52 | 38% | |
| Stage 4, BM25 only | 38% | 58% | 0.46 | | |
| Stage 4, hybrid | 50% | 77% | 0.59 | | |
| Stage 5, hybrid + rerank | 50% | 85% | 0.63 | | |
| Stage 6, hybrid + rerank + cited answers | 50% | 73% | 0.60 | 42% | 35% |
| Stage 6, llama3.1:8b | 50% | 69% | 0.59 | 46% | 12% |

Files are in `results/` and `resultsllama3.1_8b/`.

These numbers were recorded **before** a fix to how chunks are stored and cited. The earlier Qdrant store mixed structured chunks with duplicated stage-1 chunks, which crowded the top 5 and got cited by page instead of requirement ID. The current code wipes the store before ingesting, filters retrieval to structured chunks, removes duplicates, snaps citations to the right requirement, and scores retrieval by requirement ID. A full re-run of the evaluation is still to do, and is expected to change these figures.

## Traceability (SRS → SWS links)

A follow-up project: given a high-level requirement such as `[SRS_Can_01008]`, find the `SWS_CANIF_...` requirements that implement it. Step 1 builds the labelled test set from the spec itself:

```bash
python extract_traceability.py AUTOSAR_CP_SWS_CANInterface.pdf [--srs AUTOSAR_CP_SRS_CAN.pdf]
```

It reads the links from two places in the spec, the chapter 6 "Requirements Tracing" table and the `Upstream requirements:` line under each SWS requirement, and cross-checks them. For the CAN Interface R24-11 spec they agree exactly: 42 upstream requirements (30 `SRS_Can`, 11 `SRS_BSW`, 1 `RS_Ids`), 158 links, 138 distinct SWS requirements. Annex A lists 31 more upstream requirements as "not applicable"; those are written separately as negatives (correct answer: no links).

Outputs in `traceability/`:

| File | Content |
|---|---|
| `testset_CANInterface.jsonl` | One record per upstream requirement: `srs_id`, `title` (from the chapter 6 table), `text`/`rationale` (only with `--srs`), `relevant` (the SWS IDs) |
| `links_CANInterface.csv` | One row per link, with which source it came from |
| `not_applicable_CANInterface.jsonl` | Annex A upstream requirements with no implementing SWS |

Things to know before Stage 2:

- Most queries have one correct link: 30 of 42 upstream requirements map to a single SWS requirement, and three (`SRS_BSW_00323`, `SRS_Can_02003`, `RS_Ids_00810`) map to 39, 38 and 15. Report recall@k per bucket, or macro-averaged, so those three don't dominate.
- The SWS chunks contain their own `Upstream requirements: SRS_...` line, which gives the answer away to BM25 if the SRS ID ends up in the query. Use only the SRS text as the query, and strip that line from the indexed text for a fair test (a real tool would run on SWS text that has no tags yet).
- `ingest_structured.py` now also indexes the 14 `SWS_CANIF_CONSTR_...` configuration constraints, which are linked from `SRS_Can_02003`. Re-run it to rebuild the store.

### Step 2: hybrid search with the SRS text as the query

```bash
python evaluate_trace.py AUTOSAR_CP_SWS_CANInterface.pdf --mode hybrid          # also: bm25, dense, --rerank
```

`evaluate_trace.py` rebuilds the search corpus from the PDF with the Stage 3 chunker, keeps only the SWS requirement chunks (373 requirements), and removes each chunk's `Upstream requirements:` line. It embeds them in memory, so the Qdrant store isn't used. It reports recall@1/5/10/20/50, hit@10, nDCG@10 and MRR, macro-averaged and per bucket (1 link, 2–5, >5), plus micro recall@10 over all 158 links. Per-query ranks go to `traceability/results/`.

BM25 baseline (SRS titles only; dense and hybrid still to be run locally):

| | n | recall@10 | recall@50 | nDCG@10 | MRR |
|---|---|---|---|---|---|
| all (macro) | 42 | 0.43 | 0.67 | 0.27 | 0.24 |
| 1 link | 30 | 0.53 | 0.80 | 0.31 | 0.26 |
| 2–5 links | 8 | 0.15 | 0.27 | 0.10 | 0.10 |
| >5 links | 4 | 0.24 | 0.45 | 0.33 | 0.34 |

## Repository layout

| File | Purpose |
|---|---|
| `ingest.py` | Stage 1: naive fixed-size chunking (kept for comparison) |
| `ingest_structured.py` | Stage 3: per-requirement chunking; builds `./qdrant_data` |
| `retrieve.py` | Dense, BM25 and hybrid search, optional reranking, and structured lookup tools (`get_requirement`, `get_section`, `list_sections`) |
| `answer.py` | Prompts Ollama for cited JSON answers and verifies citations and quotes (`verify_output`) |
| `agent.py` | Stage 7: Gemini Interactions API agentic retrieval loop with live traces and grounded synthesis |
| `ask.py` | Command-line interface for asking a question |
| `evaluate.py` | Scores retrieval and answers against a test set passed with `--testset` (required) |
| `extract_traceability.py` | Extracts the SRS → SWS traceability links from a spec into `traceability/` |
| `evaluate_trace.py` | Traceability step 2: scores SRS → SWS retrieval (recall@k, nDCG, MRR) |
| `list_requirements.py` | Extracts every requirement ID with its page and opening text into `requirements.csv`, to help write test questions |
| `requirements.csv` | Output of `list_requirements.py` for the CAN Interface spec (561 requirements) |
| `validation/testset_CANif.jsonl` | Evaluation questions with expected requirement IDs |
| `results/`, `resultsllama3.1_8b/` | Saved evaluation runs |

`qdrant_data/` and the spec PDF are not tracked; rebuild the store with `ingest_structured.py`.

## Tuning knobs

| Setting | File | Default |
|---|---|---|
| `TOP_K` (chunks shown to the LLM) | `ask.py` | 5 |
| `CANDIDATES` (per retriever, before fusion or rerank) | `retrieve.py` | 30 |
| `RRF_K` | `retrieve.py` | 60 |
| `EMBED_MODEL` (must match between ingest and retrieve) | `ingest_structured.py`, `retrieve.py` | `BAAI/bge-small-en-v1.5` |
| `RERANK_MODEL` | `retrieve.py` | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `LLM_MODEL` (env var) | `answer.py` | `llama3.1:8b` |
| `MIN_RERANK_SCORE` (refuse before calling the LLM) | `answer.py` | `-1` (`None` turns it off) |
| `MIN_QUOTE_WORDS`, `QUOTE_MATCH` (quote check strictness) | `answer.py` | 4, 0.8 |
| `MAX_CHARS` (split long requirement chunks) | `ingest_structured.py` | 1800 |
| `GEMINI_MODEL` (env var) | `agent.py` | `gemini-4-hydrogen` |
| `THINKING_LEVEL` (env var) | `agent.py` | `low` |
| `MAX_STEPS` (max tool-calling rounds) | `agent.py` | 4 |
| `MAX_RETRIES` (max verifier-driven repair turns) | `agent.py` | 1 |
| `MAX_EVIDENCE` (unique excerpts kept in pool) | `agent.py` | 15 |

## Ideas for next steps

- Re-run the full evaluation after the citation fix and update the table above
- Re-check `MIN_RERANK_SCORE` against `evaluate.py --rerank` output on the current store
- Make the `evaluate.py` output folder configurable
- Ingest more AUTOSAR specs (CanTp, CanSM, PduR) into the same store
- Try a larger embedding model such as `bge-m3`

## Disclaimer

AUTOSAR specifications are © AUTOSAR GbR and are not redistributed here. This project is an independent experiment and is not affiliated with AUTOSAR.

## Quality gate (CI)

Every pull request into `main` runs `.github/workflows/quality-gate.yml`, and `main` is protected so a PR can only merge once the `quality-gate` check passes. The check is offline and fast (no models, no Qdrant store, no LLM):

1. `ruff check .` for real bugs (syntax errors, undefined names, unused imports/variables; rules in `ruff.toml`)
2. `python -m compileall` on every script (skipping a `.venv`/`venv` folder inside the repo)
3. `pytest` (tests in `tests/`): quote checks, citation snapping and output verification in `answer.py`, tokenizer/dedupe/RRF in `retrieve.py`, scoring in `evaluate.py`, and sanity checks on the test sets and result JSON files

Run it locally before pushing:

```bash
pip install -r requirements-dev.txt
ruff check .
python -m compileall -q -x "[\\/]\.?venv[\\/]" .
pytest -q
```

The `-x` pattern keeps `compileall` out of a virtualenv inside the repo folder (`.venv` or `venv`), whose third-party files may not compile on your Python version.
