"""
Ask a question: retrieve chunks, then get a cited answer (or "I don't know").

Usage:
    python ask.py "What does CanIf_SetBaudrate call?"
    python ask.py --rerank --show-chunks "What happens if the transmit buffer is full?"
    python ask.py --mode dense "When does CanIf go offline?"
    python ask.py --agent "Which events cause CanIf to switch off the partial networking transmit filter again?"
"""
import argparse

from answer import answer, render   # answer(): asks the LLM and checks citations; render(): pretty-prints it
from retrieve import search          # search(): finds the chunks most relevant to the question

TOP_K = 5   # how many chunks to retrieve and show to the LLM


def main():
    # Step 1: read the question and options from the command line.
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--mode", default="hybrid", choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--rerank", action="store_true", help="rerank 30 candidates with a cross-encoder")
    parser.add_argument("--show-chunks", action="store_true")
    parser.add_argument("--agent", action="store_true", help="Stage 7: use Gemini agentic retrieval + self-correction")
    parser.add_argument("--max-steps", type=int, default=4, help="agent mode: max tool-calling rounds")
    parser.add_argument("--max-retries", type=int, default=1, help="agent mode: max self-correction retries")
    parser.add_argument("--model", default=None, help="agent mode: override GEMINI_MODEL")
    parser.add_argument("--quiet", action="store_true", help="agent mode: hide live tool-call traces")
    args = parser.parse_args()

    # Stage 7 agentic path (Gemini tool calling + verifier-driven self-correction).
    if args.agent:
        from agent import GEMINI_MODEL, ask_agent
        res = ask_agent(
            args.question,
            max_steps=args.max_steps,
            max_retries=args.max_retries,
            model=args.model or GEMINI_MODEL,
            verbose=not args.quiet,
        )
        if args.show_chunks:
            print(f"\n=== Evidence Pool ({len(res['hits'])} excerpts) ===")
            for i, h in enumerate(res["hits"], start=1):
                rid = h.payload.get("req_id") or h.payload.get("section") or ""
                print(f"{i}. page {h.payload['page']}  {rid}")
                print("   " + h.payload["text"][:400].replace("\n", " ") + " ...\n")
        print("\n=== Answer ===")
        print(render(res))
        return

    # Step 2: retrieve the TOP_K best chunks for the question.
    hits = search(args.question, k=TOP_K, mode=args.mode, rerank_results=args.rerank)

    # Step 3: print what was retrieved (page, score, and requirement ID or section).
    print(f"\n=== Retrieved ({args.mode}{' + rerank' if args.rerank else ''}) ===")
    for i, h in enumerate(hits):
        rid = h.payload.get("req_id") or h.payload.get("section") or ""
        print(f"{i + 1}. page {h.payload['page']}  score {h.score:.3f}  {rid}")
        if args.show_chunks:   # optionally show the first 400 characters of each chunk
            print("   " + h.payload["text"][:400].replace("\n", " ") + " ...\n")

    # Step 4: send question + chunks to the LLM, verify the answer, and print it.
    print("\n=== Answer ===")
    print(render(answer(args.question, hits)))


if __name__ == "__main__":
    main()
