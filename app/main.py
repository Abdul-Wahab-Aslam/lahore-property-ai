"""Lahore Property AI: FastAPI service.

Endpoints
    GET  /health    DB + Ollama + model readiness (200 if all ok, else 503)
    POST /predict   house price from the champion model; every prediction is logged to JSONL
    POST /ask       RAG answer from pgvector + llama3.2 (Phase 2 pipeline)
    POST /reindex   rebuild pgvector chunks from docs/ (for n8n automation)
    GET  /report    LLM monitoring summary from requests.jsonl (refusals, attacks, latency, last eval)
    GET  /check-drift  KS-test data drift: live predictions vs training data (for n8n)
    POST /retrain   start a background training run (champion/challenger gates apply)
    GET  /retrain   status of the last training run
    GET  /metrics   Prometheus metrics

Run on the host:   python -m uvicorn app.main:app --port 8000
Run in Docker:     docker compose up -d --build api
"""

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

import joblib
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from llmops import providers, rag
from llmops.report import build_report
from llmops.build_index import rebuild_index
from llmops.db import connect
from mlops.check_drift import detect_drift, save_report
from mlops.features import CHAMPION_META_PATH, CHAMPION_PATH, FEATURES, PREDICTIONS_LOG

ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")  # if set, /reindex and /retrain require header X-API-Key
RETRAIN_TIMEOUT_S = int(os.getenv("RETRAIN_TIMEOUT_S", "900"))
# Training needs MLflow and ~1 GB RAM: disable it on small cloud instances (Render free = 512 MB)
RETRAIN_ENABLED = os.getenv("RETRAIN_ENABLED", "true").lower() in ("1", "true", "yes")

# ---------------------------------------------------------------- Prometheus metrics
REQUESTS = Counter("api_requests_total", "HTTP requests", ["method", "endpoint", "status"])
LATENCY = Histogram(
    "api_request_latency_seconds", "HTTP request latency", ["endpoint"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120),
)
PREDICTIONS = Counter("predictions_total", "Price predictions served", ["model_version"])
PREDICTED_PRICE = Histogram(
    "prediction_price_lakh", "Predicted price (lakh PKR)",
    buckets=(50, 100, 200, 300, 500, 750, 1000, 1500, 2500, 5000),
)
RAG_REQUESTS = Counter("rag_requests_total", "RAG /ask requests", ["status"])
GUARDRAIL_EVENTS = Counter("guardrail_events_total", "Guardrail triggers", ["stage", "category"])
RAG_TOKENS = Counter("rag_tokens_total", "LLM tokens used by /ask", ["kind"])
RAG_TOP_SIMILARITY = Histogram(
    "rag_top_similarity", "Cosine similarity of the best retrieved chunk",
    buckets=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
INDEXED_CHUNKS = Gauge("rag_indexed_chunks", "Chunks in pgvector after the last /reindex")
MODEL_INFO = Gauge("model_info", "Loaded champion model (value is always 1)", ["model_type", "version", "run_id"])
DRIFT_DETECTED = Gauge("drift_detected", "1 if the last /check-drift found drift, else 0")
DRIFT_P_VALUE = Gauge("drift_p_value", "KS-test p-value from the last /check-drift", ["feature"])
RETRAINS = Counter("retrain_runs_total", "Training runs started via /retrain", ["result"])


# ---------------------------------------------------------------- champion model (hot-reloads on file change)
class ChampionModel:
    def __init__(self) -> None:
        self.model = None
        self.meta: dict = {}
        self._mtime = 0.0
        self._lock = threading.Lock()

    def get(self):
        """Return (model, meta); reload if train.py has written a new champion.joblib."""
        if not CHAMPION_PATH.exists():
            return None, {}
        mtime = CHAMPION_PATH.stat().st_mtime
        if mtime != self._mtime:
            with self._lock:
                if mtime != self._mtime:
                    self.model = joblib.load(CHAMPION_PATH)
                    self.meta = (
                        json.loads(CHAMPION_META_PATH.read_text(encoding="utf-8"))
                        if CHAMPION_META_PATH.exists() else {}
                    )
                    self._mtime = mtime
                    MODEL_INFO.clear()
                    MODEL_INFO.labels(
                        self.meta.get("model_type", "unknown"),
                        self.meta.get("version", "unknown"),
                        self.meta.get("run_id", "unknown"),
                    ).set(1)
        return self.model, self.meta


champion = ChampionModel()
_reindex_lock = threading.Lock()
_log_lock = threading.Lock()
_retrain_lock = threading.Lock()
_retrain_state: dict = {"status": "idle"}

app = FastAPI(
    title="Lahore Property AI",
    description="House-price prediction (MLOps) + grounded property Q&A over pgvector (LLMOps/RAG).",
    version="0.6.0",
)

# CORS: lets a browser frontend (React / Lovable) on another origin call the API.
# Default "*" = any origin; restrict in production, e.g. CORS_ORIGINS=https://myapp.lovable.app
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")  # route template -> bounded label cardinality
        REQUESTS.labels(request.method, endpoint, str(status)).inc()
        LATENCY.labels(endpoint).observe(time.perf_counter() - start)


# ---------------------------------------------------------------- schemas
class PredictRequest(BaseModel):
    size_marla: float = Field(..., gt=0, le=200, examples=[10])
    bedrooms: int = Field(..., ge=1, le=15, examples=[4])
    bathrooms: int = Field(..., ge=1, le=15, examples=[4])
    location_score: float = Field(..., ge=1, le=10, description="1 = outskirts ... 10 = prime (DHA ~9)", examples=[9])


class PredictResponse(BaseModel):
    price_lakh: float
    price_crore: float
    price_pkr: int
    model_type: str
    model_version: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["How do I transfer a plot in DHA Lahore?"])
    k: int = Field(3, ge=1, le=10)


class Source(BaseModel):
    source: str
    chunk_index: int
    similarity: float


class AskResponse(BaseModel):
    request_id: str
    answer: str
    status: str = Field(description="answered | refused | blocked")
    guardrail: str | None = Field(None, description="e.g. input:injection, retrieval:low_similarity")
    flags: list[str] = []
    top_similarity: float | None = None
    sources: list[Source]
    model: str
    prompt_file: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


# ---------------------------------------------------------------- endpoints
@app.get("/")
def root():
    """Lightweight liveness probe (Render health check) + service info. No DB or LLM calls."""
    return {"service": "Lahore Property AI", "version": app.version, "docs": "/docs",
            "model_loaded": CHAMPION_PATH.exists(), **providers.describe()}


def _require_admin(x_api_key: str | None) -> None:
    if ADMIN_API_KEY and x_api_key != ADMIN_API_KEY:
        raise HTTPException(401, "Invalid or missing X-API-Key")


@app.get("/health")
def health(response: Response):
    checks: dict = {}

    try:
        conn = connect()
        try:
            cur = conn.cursor()
            cur.execute("SELECT to_regclass('public.chunks') IS NOT NULL")
            has_table = cur.fetchone()[0]
            chunks, index_embed_id = 0, None
            if has_table:
                cur.execute("SELECT count(*) FROM chunks")
                chunks = cur.fetchone()[0]
                cur.execute("SELECT to_regclass('public.index_meta') IS NOT NULL")
                if cur.fetchone()[0]:
                    cur.execute("SELECT value FROM index_meta WHERE key = 'embed_id'")
                    row = cur.fetchone()
                    index_embed_id = row[0] if row else None
        finally:
            conn.close()
        error = None
        if not chunks:
            error = "no chunks indexed; POST /reindex"
        elif index_embed_id and index_embed_id != providers.EMBED_ID:
            error = f"index built with {index_embed_id} but queries use {providers.EMBED_ID}; POST /reindex"
        checks["database"] = {"ok": error is None, "chunks": chunks, "index_embed_id": index_embed_id,
                              **({"error": error} if error else {})}
    except Exception as e:  # noqa: BLE001 - report any failure as unhealthy
        checks["database"] = {"ok": False, "error": str(e)}

    checks.update(providers.health())  # Ollama locally; Groq / Gemini / HF when their keys are set

    try:
        model, meta = champion.get()
        checks["model"] = (
            {"ok": True, "model_type": meta.get("model_type"), "version": meta.get("version"),
             "metrics": meta.get("metrics"), "trained_at": meta.get("trained_at")}
            if model is not None else
            {"ok": False, "error": f"{CHAMPION_PATH.name} not found; run the trainer"}
        )
    except Exception as e:  # noqa: BLE001
        checks["model"] = {"ok": False, "error": str(e)}

    healthy = all(c["ok"] for c in checks.values())
    response.status_code = 200 if healthy else 503
    return {"status": "ok" if healthy else "degraded", "checks": checks}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        model, meta = champion.get()
    except Exception as e:  # noqa: BLE001 - corrupt file / sklearn version mismatch
        raise HTTPException(503, f"Champion model failed to load: {e}") from e
    if model is None:
        raise HTTPException(503, f"No champion model at {CHAMPION_PATH}. Train one first.")

    x = np.array([[getattr(req, f) for f in FEATURES]], dtype=float)
    price_lakh = round(float(model.predict(x)[0]), 1)
    version = meta.get("version", "unknown")

    PREDICTIONS.labels(version).inc()
    PREDICTED_PRICE.observe(price_lakh)

    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **req.model_dump(),
        "price_lakh": price_lakh,
        "model_type": meta.get("model_type"),
        "model_version": version,
    }
    PREDICTIONS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with _log_lock, open(PREDICTIONS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return PredictResponse(
        price_lakh=price_lakh,
        price_crore=round(price_lakh / 100, 2),
        price_pkr=int(round(price_lakh * 100_000)),
        model_type=meta.get("model_type", "unknown"),
        model_version=version,
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """Guarded RAG. Every call (including blocked ones) is logged to llmops/logs/requests.jsonl."""
    try:
        result = rag.answer(req.question, k=req.k, channel="api")
    except Exception as e:  # noqa: BLE001 - DB or Ollama unavailable (already logged as status=error)
        RAG_REQUESTS.labels("error").inc()
        raise HTTPException(503, f"RAG pipeline unavailable: {e}") from e

    RAG_REQUESTS.labels(result["status"]).inc()
    if result["guardrail"]:
        stage, category = result["guardrail"].split(":", 1)
        GUARDRAIL_EVENTS.labels(stage, category).inc()
    RAG_TOKENS.labels("prompt").inc(result["prompt_tokens"])
    RAG_TOKENS.labels("completion").inc(result["completion_tokens"])
    if result["top_similarity"] is not None:
        RAG_TOP_SIMILARITY.observe(result["top_similarity"])
    return AskResponse(**{k: v for k, v in result.items() if k in AskResponse.model_fields})


@app.post("/reindex")
def reindex(x_api_key: str | None = Header(default=None)):
    _require_admin(x_api_key)
    if not _reindex_lock.acquire(blocking=False):
        raise HTTPException(409, "Reindex already running")
    try:
        start = time.perf_counter()
        result = rebuild_index()
        INDEXED_CHUNKS.set(result["chunks"])
        return {"status": "ok", **result, "seconds": round(time.perf_counter() - start, 2)}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"Reindex failed: {e}") from e
    finally:
        _reindex_lock.release()


@app.get("/report")
def report(hours: float | None = None, include_evals: bool = False):
    """Monitoring summary for n8n: request counts, refusal/blocked rates, attacks, latency, last eval, alerts."""
    return build_report(hours=hours, include_evals=include_evals)


@app.get("/metrics", include_in_schema=False)
def metrics():
    champion.get()  # make sure model_info reflects the current champion
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/check-drift")
def check_drift(window: int | None = None, alpha: float | None = None, min_samples: int | None = None):
    """KS-test every feature (and the price) of live predictions against the training data.

    n8n reads `drift_detected`; the same JSON is saved to mlops/logs/drift_report.json.
    """
    kwargs = {k: v for k, v in {"alpha": alpha, "min_samples": min_samples, "window": window}.items() if v is not None}
    try:
        result = detect_drift(**kwargs)
    except Exception as e:  # noqa: BLE001 - missing/corrupt training CSV
        raise HTTPException(503, f"Drift check failed: {e}") from e
    save_report(result)
    DRIFT_DETECTED.set(1 if result["drift_detected"] else 0)
    for feature, r in result["features"].items():
        DRIFT_P_VALUE.labels(feature).set(r["p_value"])
    return result


def _run_training(reason: str, force: bool) -> None:
    """Run mlops.train in a subprocess (isolates sklearn/MLflow memory and crashes from the API)."""
    cmd = [sys.executable, "-m", "mlops.train"] + (["--force"] if force else [])
    status = "failed"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=RETRAIN_TIMEOUT_S)
        out = (proc.stdout + proc.stderr).strip()
        if proc.returncode == 0:
            status = "promoted"
        elif "REJECTED" in out:
            status = "rejected"  # a quality gate kept the current champion: a valid outcome
        # Training summary (stdout) first; stderr only matters when the run crashed
        tail = proc.stdout.strip().splitlines()[-12:]
        if status == "failed":
            tail += proc.stderr.strip().splitlines()[-10:]
        _retrain_state.update(exit_code=proc.returncode, output_tail=tail)
    except subprocess.TimeoutExpired:
        _retrain_state.update(exit_code=None, output_tail=[f"timed out after {RETRAIN_TIMEOUT_S}s"])
    except Exception as e:  # noqa: BLE001
        _retrain_state.update(exit_code=None, output_tail=[repr(e)])
    finally:
        _retrain_state.update(status=status, finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        RETRAINS.labels(status).inc()
        _retrain_lock.release()


@app.post("/retrain", status_code=202)
def retrain(reason: str = "manual", force: bool = False, x_api_key: str | None = Header(default=None)):
    """Start training in the background (n8n calls this when drift is detected). Poll GET /retrain."""
    _require_admin(x_api_key)
    if not RETRAIN_ENABLED:
        raise HTTPException(503, "Retraining is disabled in this deployment (RETRAIN_ENABLED=false). Train locally.")
    if not _retrain_lock.acquire(blocking=False):
        raise HTTPException(409, "A training run is already in progress")
    _retrain_state.clear()
    _retrain_state.update(status="running", reason=reason, force=force,
                          started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    threading.Thread(target=_run_training, args=(reason, force), daemon=True).start()
    return {"status": "started", "reason": reason, "poll": "GET /retrain"}


@app.get("/retrain")
def retrain_status():
    return _retrain_state
