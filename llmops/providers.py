"""LLM + embedding providers: local Ollama by default, cloud APIs when keys are set.

Chat (LLM_PROVIDER, auto-detected if unset)
    ollama  local Ollama /api/chat (default; OLLAMA_URL, OLLAMA_MODEL)
    groq    any OpenAI-compatible /chat/completions API, used when GROQ_API_KEY is set
            (GROQ_MODEL default llama-3.1-8b-instant, GROQ_BASE_URL default https://api.groq.com/openai/v1)

Embeddings (EMBED_PROVIDER, auto-detected if unset); all return 768-dim vectors
    ollama  nomic-embed-text via /api/embed (default)
    gemini  gemini-embedding-001 with outputDimensionality=768, used when GEMINI_API_KEY is set
    hf      Hugging Face Inference feature-extraction, used when HF_API_TOKEN is set
            (HF_EMBED_MODEL default sentence-transformers/all-mpnet-base-v2, 768-dim)

Cloud providers keep the container tiny (no model weights in RAM), which is what makes a
512 MB host such as Render's free tier possible. The index and the queries MUST use the same
embedding model: switching provider requires POST /reindex (GET /health checks this).
"""

import os

import requests
from dotenv import load_dotenv

load_dotenv()

EMBED_DIM = 768

# ---------------------------------------------------------------- configuration
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"

HF_API_TOKEN = os.getenv("HF_API_TOKEN", "").strip()
HF_EMBED_MODEL = os.getenv("HF_EMBED_MODEL", "sentence-transformers/all-mpnet-base-v2")
HF_URL = "https://router.huggingface.co/hf-inference/models"

LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or ("groq" if GROQ_API_KEY else "ollama")).lower()
EMBED_PROVIDER = (os.getenv("EMBED_PROVIDER")
                  or ("gemini" if GEMINI_API_KEY else "hf" if HF_API_TOKEN else "ollama")).lower()

CHAT_MODEL = {"groq": GROQ_MODEL, "ollama": OLLAMA_MODEL}[LLM_PROVIDER]
EMBED_MODEL = {"gemini": GEMINI_EMBED_MODEL, "hf": HF_EMBED_MODEL, "ollama": OLLAMA_EMBED_MODEL}[EMBED_PROVIDER]
EMBED_ID = f"{EMBED_PROVIDER}:{EMBED_MODEL}"  # stored with the index to detect provider mismatches

# nomic-embed-text is trained with task prefixes; Gemini takes a task type instead.
NOMIC_PREFIX = {"document": "search_document: ", "query": "search_query: "}
GEMINI_TASK = {"document": "RETRIEVAL_DOCUMENT", "query": "RETRIEVAL_QUERY"}


# ---------------------------------------------------------------- chat
def chat(system_prompt: str, user_message: str) -> dict:
    """Return {text, prompt_tokens, completion_tokens, model} from the configured LLM (temperature 0)."""
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_message}]
    if LLM_PROVIDER == "groq":
        r = requests.post(
            f"{GROQ_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json={"model": GROQ_MODEL, "messages": messages, "temperature": 0},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage", {})
        return {"text": data["choices"][0]["message"]["content"],
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "model": GROQ_MODEL}

    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": OLLAMA_MODEL, "messages": messages, "stream": False, "options": {"temperature": 0}},
        timeout=300,
    )
    r.raise_for_status()
    data = r.json()
    return {"text": data["message"]["content"],
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "model": OLLAMA_MODEL}


# ---------------------------------------------------------------- embeddings
def _embed_ollama(texts: list[str], kind: str) -> list[list[float]]:
    r = requests.post(f"{OLLAMA_URL}/api/embed",
                      json={"model": OLLAMA_EMBED_MODEL, "input": [NOMIC_PREFIX[kind] + t for t in texts]},
                      timeout=120)
    r.raise_for_status()
    return r.json()["embeddings"]


def _embed_gemini(texts: list[str], kind: str) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), 100):  # batchEmbedContents accepts up to 100 texts
        r = requests.post(
            f"{GEMINI_URL}/{GEMINI_EMBED_MODEL}:batchEmbedContents",
            headers={"x-goog-api-key": GEMINI_API_KEY},
            json={"requests": [{"model": f"models/{GEMINI_EMBED_MODEL}",
                                "content": {"parts": [{"text": t}]},
                                "taskType": GEMINI_TASK[kind],
                                "outputDimensionality": EMBED_DIM} for t in texts[i:i + 100]]},
            timeout=60,
        )
        r.raise_for_status()
        vectors += [e["values"] for e in r.json()["embeddings"]]
    return vectors


def _embed_hf(texts: list[str], kind: str) -> list[list[float]]:
    r = requests.post(f"{HF_URL}/{HF_EMBED_MODEL}/pipeline/feature-extraction",
                      headers={"Authorization": f"Bearer {HF_API_TOKEN}"},
                      json={"inputs": texts, "options": {"wait_for_model": True}},
                      timeout=120)
    r.raise_for_status()
    return r.json()


def embed(texts: list[str], kind: str = "document") -> list[list[float]]:
    """One 768-dim vector per text. kind = 'document' (indexing) or 'query' (search)."""
    fn = {"ollama": _embed_ollama, "gemini": _embed_gemini, "hf": _embed_hf}[EMBED_PROVIDER]
    vectors = fn(texts, kind)
    if len(vectors) != len(texts) or any(len(v) != EMBED_DIM for v in vectors):
        raise ValueError(f"Expected {len(texts)} x {EMBED_DIM}-dim embeddings from {EMBED_ID}")
    return vectors


# ---------------------------------------------------------------- health
def describe() -> dict:
    return {"llm": {"provider": LLM_PROVIDER, "model": CHAT_MODEL},
            "embeddings": {"provider": EMBED_PROVIDER, "model": EMBED_MODEL, "dims": EMBED_DIM}}


def health() -> dict:
    """Cheap reachability checks that spend no tokens."""
    checks = {}
    if "ollama" in (LLM_PROVIDER, EMBED_PROVIDER):
        needed = [m for p, m in ((LLM_PROVIDER, OLLAMA_MODEL), (EMBED_PROVIDER, OLLAMA_EMBED_MODEL)) if p == "ollama"]
        try:
            tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()
            names = {m["name"].split(":")[0] for m in tags.get("models", [])}
            missing = [m for m in needed if m.split(":")[0] not in names]
            checks["ollama"] = {"ok": not missing, "url": OLLAMA_URL, **({"missing_models": missing} if missing else {})}
        except Exception as e:  # noqa: BLE001
            checks["ollama"] = {"ok": False, "url": OLLAMA_URL, "error": str(e)}
    if LLM_PROVIDER == "groq":
        try:
            r = requests.get(f"{GROQ_BASE_URL}/models", headers={"Authorization": f"Bearer {GROQ_API_KEY}"}, timeout=5)
            checks["llm"] = {"ok": r.status_code == 200, "provider": "groq", "model": GROQ_MODEL,
                             **({} if r.status_code == 200 else {"error": f"HTTP {r.status_code}"})}
        except Exception as e:  # noqa: BLE001
            checks["llm"] = {"ok": False, "provider": "groq", "error": str(e)}
    if EMBED_PROVIDER in ("gemini", "hf"):
        key = GEMINI_API_KEY if EMBED_PROVIDER == "gemini" else HF_API_TOKEN
        checks["embeddings"] = {"ok": bool(key), "provider": EMBED_PROVIDER, "model": EMBED_MODEL,
                                **({} if key else {"error": "API key not set"})}
    return checks
