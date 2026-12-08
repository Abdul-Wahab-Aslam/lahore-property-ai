"""JSONL request monitoring: one line per /ask (or CLI / eval) request.

File: llmops/logs/requests.jsonl  (override with REQUEST_LOG env var)
Each record: ts, request_id, channel, question, status, guardrail, guardrail_match,
             top_similarity, sources, prompt/completion tokens, latency_s, model, prompt_file, error
"""

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent / "logs"
REQUEST_LOG = Path(os.getenv("REQUEST_LOG", LOG_DIR / "requests.jsonl"))
EVAL_RESULTS = LOG_DIR / "eval_results.json"

_lock = threading.Lock()
LOGGED_FIELDS = (
    "request_id", "channel", "question", "status", "guardrail", "guardrail_match", "flags",
    "top_similarity", "sources", "prompt_tokens", "completion_tokens", "latency_s",
    "model", "prompt_file", "answer_chars", "error",
)


def log_request(result: dict) -> None:
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
    record.update({k: result.get(k) for k in LOGGED_FIELDS})
    record["answer_chars"] = len(result.get("answer") or "")
    REQUEST_LOG.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(REQUEST_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_requests(path: Path = REQUEST_LOG) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # tolerate a partially written line
    return rows
