"""LLM + embedding providers: local Ollama by default, cloud APIs when keys are set.

Chat (LLM_PROVIDER, auto-detected if unset)
    ollama  local Ollama /api/chat (default; OLLAMA_URL, OLLAMA_MODEL)
    groq    any OpenAI-compatible /chat/completions API, used when GROQ_API_KEY is set
            (GROQ_MODEL default llama-3.3-70b-versatile, GROQ_BASE_URL default https://api.groq.com/openai/v1)
            If Groq answers 404 / model_decommissioned for a model, the next one in
            GROQ_FALLBACK_MODELS (default llama-3.1-8b-instant) is tried and remembered.

Embeddings (EMBED_PROVIDER, auto-detected if unset); all return 768-dim vectors
    ollama  nomic-embed-text via /api/embed (default)
    gemini  gemini-embedding-001 with outputDimensionality=768, used when GEMINI_API_KEY is set
    hf      Hugging Face Inference feature-extraction, used when HF_API_TOKEN is set
            (HF_EMBED_MODEL default sentence-transformers/all-mpnet-base-v2, 768-dim)

Cloud providers keep the container tiny (no model weights in RAM), which is what makes a
512 MB host such as Render's free tier possible. The index and the queries MUST use the same
embedding model: switching provider requires POST /reindex (GET /health checks this).
"""

import logging
import os

import requests
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger("uvicorn.error")

EMBED_DIM = 768


def _clean(value: str) -> str:
    """Trim whitespace/quotes that often sneak into dashboard env vars."""
    return value.strip().strip('"').strip("'")

# ---------------------------------------------------------------- configuration
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

GROQ_API_KEY = _clean(os.getenv("GROQ_API_KEY", ""))
# Accept ".../openai/v1", ".../openai/v1/" or a full ".../chat/completions" URL: all become the base URL.
GROQ_BASE_URL = (_clean(os.getenv("GROQ_BASE_URL") or "https://api.groq.com/openai/v1")
                 .rstrip("/").removesuffix("/chat/completions"))
GROQ_MODEL = _clean(os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile")
GROQ_FALLBACK_MODELS = [m for m in (_clean(x) for x in
                        (os.getenv("GROQ_FALLBACK_MODELS") or "llama-3.1-8b-instant").split(","))
                        if m and m != GROQ_MODEL]
_groq_active_model = GROQ_MODEL  # switches to a fallback once if the configured model is unavailable

GEMINI_API_KEY = _clean(os.getenv("GEMINI_API_KEY", ""))
# "models/gemini-embedding-001" and "gemini-embedding-001" both work.
GEMINI_EMBED_MODEL = _clean(os.getenv("GEMINI_EMBED_MODEL") or "gemini-embedding-001").removeprefix("models/")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"
if GEMINI_EMBED_MODEL in ("text-embedding-004", "embedding-001"):
    # Retired by Google (Jan 2026) -> 404 NOT_FOUND. gemini-embedding-001 is the replacement.
    log.warning("GEMINI_EMBED_MODEL=%s is retired; using gemini-embedding-001", GEMINI_EMBED_MODEL)
    GEMINI_EMBED_MODEL = "gemini-embedding-001"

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


class ProviderError(RuntimeError):
    """Upstream API error that keeps the provider's own message (visible in Render logs and /ask 503s)."""


def _check(r: requests.Response, what: str) -> None:
    if r.ok:
        return
    hint = {401: "check the API key", 403: "key lacks access", 404: "wrong URL or model name",
            429: "rate limit / free-tier quota"}.get(r.status_code, "")
    try:  # Groq and Gemini both return {"error": {"message": ...}}
        detail = r.json()["error"]["message"]
    except Exception:  # noqa: BLE001
        detail = r.text[:400]
    msg = f"{what} -> HTTP {r.status_code} ({hint or 'see detail'}): {detail}"
    log.error(msg)
    raise ProviderError(msg)


# ---------------------------------------------------------------- chat
def _model_unavailable(r: requests.Response) -> bool:
    """Groq: 404 model_not_found, or 400 model_decommissioned / 'does not exist'."""
    if r.status_code == 404:
        return True
    if r.status_code == 400:
        try:
            err = r.json().get("error", {})
        except Exception:  # noqa: BLE001
            return False
        text = f"{err.get('code', '')} {err.get('message', '')}".lower()
        return any(k in text for k in ("model_not_found", "decommissioned", "does not exist", "not found"))
    return False


def _groq_chat(messages: list[dict]) -> dict:
    """Chat via Groq; on an unknown/retired model, fall back through GROQ_FALLBACK_MODELS."""
    global _groq_active_model, CHAT_MODEL
    candidates = [_groq_active_model] + [m for m in [GROQ_MODEL, *GROQ_FALLBACK_MODELS] if m != _groq_active_model]
    for i, model in enumerate(candidates):
        r = requests.post(
            f"{GROQ_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json={"model": model, "messages": messages, "temperature": 0},
            timeout=60,
        )
        if _model_unavailable(r) and i < len(candidates) - 1:
            log.warning("Groq model %s unavailable (HTTP %s); falling back to %s",
                        model, r.status_code, candidates[i + 1])
            continue
        _check(r, f"Groq chat {GROQ_BASE_URL}/chat/completions model={model}")
        if model != _groq_active_model:
            _groq_active_model = CHAT_MODEL = model  # remember the working model for later calls
        data = r.json()
        usage = data.get("usage", {})
        return {"text": data["choices"][0]["message"]["content"],
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "model": model}
    raise ProviderError("No Groq model available")  # unreachable: the last candidate raises in _check


def chat(system_prompt: str, user_message: str) -> dict:
    """Return {text, prompt_tokens, completion_tokens, model} from the configured LLM (temperature 0)."""
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_message}]
    if LLM_PROVIDER == "groq":
        return _groq_chat(messages)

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
        _check(r, f"Gemini embed {GEMINI_EMBED_MODEL}:batchEmbedContents")
        vectors += [e["values"] for e in r.json()["embeddings"]]
    return vectors


def _embed_hf(texts: list[str], kind: str) -> list[list[float]]:
    r = requests.post(f"{HF_URL}/{HF_EMBED_MODEL}/pipeline/feature-extraction",
                      headers={"Authorization": f"Bearer {HF_API_TOKEN}"},
                      json={"inputs": texts, "options": {"wait_for_model": True}},
                      timeout=120)
    _check(r, f"Hugging Face embed {HF_EMBED_MODEL}")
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
    return {"llm": {"provider": LLM_PROVIDER, "model": CHAT_MODEL,
                    **({"fallbacks": GROQ_FALLBACK_MODELS} if LLM_PROVIDER == "groq" else {})},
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
            checks["llm"] = {"ok": r.status_code == 200, "provider": "groq", "model": _groq_active_model,
                             **({} if r.status_code == 200 else {"error": f"HTTP {r.status_code}"})}
        except Exception as e:  # noqa: BLE001
            checks["llm"] = {"ok": False, "provider": "groq", "error": str(e)}
    if EMBED_PROVIDER in ("gemini", "hf"):
        key = GEMINI_API_KEY if EMBED_PROVIDER == "gemini" else HF_API_TOKEN
        checks["embeddings"] = {"ok": bool(key), "provider": EMBED_PROVIDER, "model": EMBED_MODEL,
                                **({} if key else {"error": "API key not set"})}
    return checks
