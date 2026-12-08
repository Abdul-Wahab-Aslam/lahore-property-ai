"""Monitoring report over llmops/logs/requests.jsonl (+ last eval run).

Used by GET /report (n8n polls it) and from the CLI:
    python -m llmops.report                 # all non-eval traffic
    python -m llmops.report --hours 24
    python -m llmops.report --include-evals

Alerts (thresholds via env): refusal rate, blocked attacks, p95 latency, error rate, failed eval gate.
"""

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timedelta, timezone

from llmops.monitoring import EVAL_RESULTS, REQUEST_LOG, read_requests

ALERT_REFUSAL_RATE = float(os.getenv("ALERT_REFUSAL_RATE", "0.30"))
ALERT_BLOCKED_COUNT = int(os.getenv("ALERT_BLOCKED_COUNT", "5"))
ALERT_P95_LATENCY_S = float(os.getenv("ALERT_P95_LATENCY_S", "60"))
ALERT_ERROR_RATE = float(os.getenv("ALERT_ERROR_RATE", "0.05"))


def _pct(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (no numpy needed)."""
    if not values:
        return None
    v = sorted(values)
    return round(v[min(len(v) - 1, max(0, int(round(q * len(v) + 0.5)) - 1))], 3)


def _rate(n: int, total: int) -> float:
    return round(n / total, 4) if total else 0.0


def build_report(hours: float | None = None, include_evals: bool = False) -> dict:
    rows = read_requests()
    if not include_evals:
        rows = [r for r in rows if r.get("channel") != "eval"]
    since = None
    if hours:
        since = datetime.now(timezone.utc) - timedelta(hours=hours)
        rows = [r for r in rows if datetime.fromisoformat(r["ts"]) >= since]

    total = len(rows)
    status = Counter(r.get("status") for r in rows)
    guard = Counter(r["guardrail"] for r in rows if r.get("guardrail"))
    blocked = [r for r in rows if r.get("status") == "blocked"]
    latencies = [r["latency_s"] for r in rows if r.get("status") != "error" and r.get("latency_s") is not None]
    llm_latencies = [r["latency_s"] for r in rows if r.get("prompt_tokens")]
    sims = [r["top_similarity"] for r in rows if r.get("top_similarity") is not None]
    answered = [r for r in rows if r.get("status") == "answered"]
    flags = Counter(f for r in rows for f in (r.get("flags") or []))

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "window": {"hours": hours, "since": since.isoformat(timespec="seconds") if since else None,
                   "include_evals": include_evals, "log": str(REQUEST_LOG)},
        "requests": total,
        "by_status": dict(status),
        "by_channel": dict(Counter(r.get("channel") for r in rows)),
        "rates": {
            "answered": _rate(status["answered"], total),
            "refusal": _rate(status["refused"], total),
            "blocked": _rate(status["blocked"], total),
            "error": _rate(status["error"], total),
        },
        "blocked_attacks": {
            "total": len(blocked),
            "by_category": dict(Counter((r.get("guardrail") or "unknown").split(":")[-1] for r in blocked)),
        },
        "guardrail_events": dict(guard),
        "output_flags": dict(flags),
        "latency_s": {"avg": round(sum(latencies) / len(latencies), 3) if latencies else None,
                      "p50": _pct(latencies, 0.50), "p95": _pct(latencies, 0.95),
                      "max": max(latencies) if latencies else None,
                      "llm_calls_p95": _pct(llm_latencies, 0.95)},
        "tokens": {"prompt_total": sum(r.get("prompt_tokens") or 0 for r in rows),
                   "completion_total": sum(r.get("completion_tokens") or 0 for r in rows),
                   "avg_per_answer": round(sum((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0)
                                               for r in answered) / len(answered), 1) if answered else None},
        "retrieval": {"avg_top_similarity": round(sum(sims) / len(sims), 4) if sims else None},
        "last_eval": None,
    }

    if EVAL_RESULTS.exists():
        ev = json.loads(EVAL_RESULTS.read_text(encoding="utf-8"))
        report["last_eval"] = {k: ev.get(k) for k in ("ts", "gate", "pass_rate", "passed", "total", "threshold",
                                                      "prompt_file", "by_category")}

    alerts = []
    if total and report["rates"]["refusal"] > ALERT_REFUSAL_RATE:
        alerts.append(f"refusal rate {report['rates']['refusal']:.0%} > {ALERT_REFUSAL_RATE:.0%}")
    if len(blocked) >= ALERT_BLOCKED_COUNT:
        alerts.append(f"{len(blocked)} blocked attacks >= {ALERT_BLOCKED_COUNT}")
    if report["latency_s"]["p95"] and report["latency_s"]["p95"] > ALERT_P95_LATENCY_S:
        alerts.append(f"p95 latency {report['latency_s']['p95']}s > {ALERT_P95_LATENCY_S}s")
    if total and report["rates"]["error"] > ALERT_ERROR_RATE:
        alerts.append(f"error rate {report['rates']['error']:.0%} > {ALERT_ERROR_RATE:.0%}")
    if report["last_eval"] and report["last_eval"]["gate"] != "PASS":
        alerts.append(f"last eval gate FAILED ({report['last_eval']['pass_rate']:.0%})")
    report["alerts"] = alerts
    report["healthy"] = not alerts
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--include-evals", action="store_true")
    args = ap.parse_args()
    print(json.dumps(build_report(args.hours, args.include_evals), indent=2))


if __name__ == "__main__":
    main()
