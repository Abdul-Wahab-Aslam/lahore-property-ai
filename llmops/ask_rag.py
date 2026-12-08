"""Ask a question against the pgvector RAG index.

Usage (from project root):
    python -m llmops.ask_rag "How do I transfer a plot in DHA Lahore?"
    python -m llmops.ask_rag "..." --k 5 --show-context
    python -m llmops.ask_rag "..." --prompt prompts/property_assistant_v2.txt
"""

import argparse

from llmops.rag import DEFAULT_PROMPT, answer


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG question answering over Lahore property docs")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=3, help="number of chunks to retrieve (default 3)")
    parser.add_argument("--prompt", default=str(DEFAULT_PROMPT), help="system prompt file")
    parser.add_argument("--show-context", action="store_true", help="print the retrieved chunks")
    parser.add_argument("--no-guard", action="store_true", help="disable guardrails (for comparison)")
    args = parser.parse_args()

    result = answer(args.question, k=args.k, prompt_file=args.prompt, guard=not args.no_guard, channel="cli")

    print(result["answer"])
    print("\n--- sources (cosine similarity = 1 - (embedding <=> query))")
    for n, (src, chunk) in enumerate(zip(result["sources"], result["chunks"]), start=1):
        print(f"  [{n}] {src['source']}#{src['chunk_index']}  sim={src['similarity']:.3f}")
        if args.show_context:
            print(f"      {chunk['content']}")
    print(
        f"\n--- model: {result['model']} | prompt: {result['prompt_file']} "
        f"| tokens in: {result['prompt_tokens']} | tokens out: {result['completion_tokens']} "
        f"| {result['latency_s']}s"
    )


if __name__ == "__main__":
    main()
