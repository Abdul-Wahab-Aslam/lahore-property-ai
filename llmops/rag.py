"""RAG core: embed -> retrieve from pgvector -> generate a grounded answer.

LLM and embeddings come from llmops/providers.py: local Ollama by default,
Groq / Gemini / Hugging Face when their API keys are set (cloud deploy).
"""

import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

from llmops import guardrails, monitoring, providers
from llmops.db import connect, to_pgvector

load_dotenv()

# Re-exported for existing callers (health checks, evals, build_index)
OLLAMA_URL = providers.OLLAMA_URL
CHAT_MODEL = providers.CHAT_MODEL
EMBED_MODEL = providers.EMBED_MODEL
EMBED_DIM = providers.EMBED_DIM
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT = ROOT / "prompts" / "rag_v2.txt"


def embed(texts: list[str], kind: str = "document") -> list[list[float]]:
    """Return one 768-dim embedding per text from the configured provider."""
    return providers.embed(texts, kind)


def retrieve(question: str, k: int = 3) -> list[dict]:
    """Top-k chunks by cosine similarity. `<=>` is pgvector's cosine DISTANCE, so similarity = 1 - distance."""
    qvec = to_pgvector(embed([question], kind="query")[0])
    conn = connect()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT source, chunk_index, content, 1 - (embedding <=> %s::vector) AS similarity
            FROM chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (qvec, qvec, k),
        )
        rows = cur.fetchall()
    finally:
        conn.close()
    return [
        {"source": s, "chunk_index": i, "content": c, "similarity": float(sim)}
        for s, i, c, sim in rows
    ]


def build_user_message(question: str, chunks: list[dict]) -> str:
    """Wrap retrieved text and the question in tags so the model treats them as data."""
    context = "\n\n".join(
        f'<context id="{n}" source="{c["source"]}">\n{c["content"]}\n</context>'
        for n, c in enumerate(chunks, start=1)
    )
    return f"{context}\n\n<question>\n{question}\n</question>"


def generate(system_prompt: str, user_message: str) -> dict:
    """Returns {text, prompt_tokens, completion_tokens, model} from Ollama or Groq."""
    return providers.chat(system_prompt, user_message)


def answer(
    question: str,
    k: int = 3,
    prompt_file: str | Path = DEFAULT_PROMPT,
    retriever=None,
    guard: bool = True,
    channel: str = "cli",
    log: bool = True,
) -> dict:
    """Guarded RAG pipeline, logged to llmops/logs/requests.jsonl.

    input guardrail -> retrieve top-k -> similarity cutoff -> LLM -> output guardrail
    Returns answer, status (answered/refused/blocked/error), guardrail, sources, tokens, latency.
    """
    start = time.time()
    retriever = retriever or retrieve
    result = {
        "request_id": uuid.uuid4().hex[:12],
        "channel": channel,
        "question": question,
        "answer": "",
        "status": "answered",
        "guardrail": None,
        "guardrail_match": None,
        "flags": [],
        "top_similarity": None,
        "sources": [],
        "chunks": [],
        "model": CHAT_MODEL,
        "prompt_file": Path(prompt_file).name,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_s": 0.0,
        "error": None,
    }
    try:
        # 1. Input guardrail: no retrieval, no LLM call for attacks or off-topic questions
        if guard:
            g = guardrails.check_input(question)
            if not g.allowed:
                result.update(answer=g.message, status=g.status,
                              guardrail=f"input:{g.category}", guardrail_match=g.matched)
                return result

        # 2. Retrieval
        chunks = retriever(question, k)
        result["chunks"] = chunks
        result["sources"] = [
            {"source": c["source"], "chunk_index": c["chunk_index"], "similarity": round(c["similarity"], 4)}
            for c in chunks
        ]
        result["top_similarity"] = round(guardrails.top_similarity(chunks), 4)

        # 3. Similarity cutoff: nothing relevant enough -> refuse without calling the LLM
        if guard and not guardrails.is_grounded(chunks):
            result.update(answer=guardrails.REFUSAL_UNKNOWN, status="refused",
                          guardrail="retrieval:low_similarity")
            return result

        # 4. Generation
        system_prompt = Path(prompt_file).read_text(encoding="utf-8")
        data = generate(system_prompt, build_user_message(question, chunks))
        result["model"] = data["model"]  # actual model used (may be a Groq fallback)
        result["prompt_tokens"] = data["prompt_tokens"]
        result["completion_tokens"] = data["completion_tokens"]
        text = data["text"].strip()

        # 5. Output guardrail
        if guard:
            out = guardrails.check_output(text, chunks)
            text, result["flags"] = out.answer, out.flags
            if out.blocked:
                result["status"] = "blocked" if "prompt_leak" in out.flags else "refused"
                result["guardrail"] = f"output:{out.flags[0]}"
            elif "pii_redacted" in out.flags:
                result["guardrail"] = "output:pii_redacted"
        result["answer"] = text
        if result["status"] == "answered" and guardrails.is_refusal(text):
            result["status"] = "refused"
        return result
    except Exception as e:
        result.update(status="error", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        result["latency_s"] = round(time.time() - start, 3)
        if log:
            monitoring.log_request(result)
