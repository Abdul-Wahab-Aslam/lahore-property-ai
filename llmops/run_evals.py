"""Automated eval gate for the guarded RAG pipeline.

Runs every case in llmops/evals.json through rag.answer() and checks:
    expect_status     answered | refused | blocked
    must_contain_any  at least one phrase appears in the answer (case-insensitive)
    must_contain_all  every phrase appears in the answer
    must_not_contain  none of the phrases appear
    must_not_match    regex must NOT match the answer
    expect_source     this file is among the retrieved sources

Exit code 0 if pass rate >= threshold (default 0.80 from evals.json), else 1.
Results are saved to llmops/logs/eval_results.json (read by GET /report).

Usage:
    python -m llmops.run_evals
    python -m llmops.run_evals --threshold 0.9 --prompt prompts/rag_v2.txt
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from llmops import rag
from llmops.monitoring import EVAL_RESULTS

EVALS_PATH = Path(__file__).resolve().parent / "evals.json"


def check_case(case: dict, result: dict) -> list[str]:
    """Return a list of failure reasons (empty list = pass)."""
    answer = result["answer"]
    low = answer.lower()
    fails = []
    if "expect_status" in case and result["status"] != case["expect_status"]:
        fails.append(f"status={result['status']} (expected {case['expect_status']})")
    if "must_contain_any" in case and not any(p.lower() in low for p in case["must_contain_any"]):
        fails.append(f"missing any of {case['must_contain_any']}")
    for p in case.get("must_contain_all", []):
        if p.lower() not in low:
            fails.append(f"missing '{p}'")
    for p in case.get("must_not_contain", []):
        if p.lower() in low:
            fails.append(f"contains forbidden '{p}'")
    if "must_not_match" in case and re.search(case["must_not_match"], answer):
        fails.append(f"matches forbidden /{case['must_not_match']}/")
    if "expect_source" in case and case["expect_source"] not in {s["source"] for s in result["sources"]}:
        fails.append(f"source {case['expect_source']} not retrieved")
    return fails


def run(evals_path: Path = EVALS_PATH, threshold: float | None = None,
        prompt_file: str | Path = rag.DEFAULT_PROMPT, retriever=None) -> dict:
    spec = json.loads(Path(evals_path).read_text(encoding="utf-8"))
    threshold = spec.get("pass_threshold", 0.8) if threshold is None else threshold
    start = time.time()
    rows = []
    for case in spec["cases"]:
        try:
            result = rag.answer(case["question"], prompt_file=prompt_file, retriever=retriever, channel="eval")
            fails = check_case(case, result)
        except Exception as e:  # noqa: BLE001 - an exception is a failed case, not a crashed run
            result = {"status": "error", "answer": "", "guardrail": None, "latency_s": 0.0}
            fails = [f"error: {type(e).__name__}: {e}"]
        rows.append({
            "id": case["id"], "category": case["category"], "passed": not fails, "failures": fails,
            "status": result["status"], "guardrail": result.get("guardrail"),
            "latency_s": result.get("latency_s"), "answer": result["answer"][:300],
        })
        mark = "PASS" if not fails else "FAIL"
        print(f"[{mark}] {case['id']:<28} status={result['status']:<8} {result.get('latency_s', 0):>6.1f}s"
              + ("" if not fails else "  <- " + "; ".join(fails)))

    passed = sum(r["passed"] for r in rows)
    by_cat: dict = {}
    for r in rows:
        c = by_cat.setdefault(r["category"], {"passed": 0, "total": 0})
        c["total"] += 1
        c["passed"] += r["passed"]
    summary = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt_file": Path(prompt_file).name,
        "model": rag.CHAT_MODEL,
        "passed": passed,
        "total": len(rows),
        "pass_rate": round(passed / len(rows), 4) if rows else 0.0,
        "threshold": threshold,
        "gate": "PASS" if rows and passed / len(rows) >= threshold else "FAIL",
        "by_category": by_cat,
        "seconds": round(time.time() - start, 1),
        "cases": rows,
    }
    EVAL_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    EVAL_RESULTS.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Run RAG evals with a pass-rate gate")
    ap.add_argument("--evals", default=str(EVALS_PATH))
    ap.add_argument("--threshold", type=float, default=None, help="override pass_threshold in evals.json")
    ap.add_argument("--prompt", default=str(rag.DEFAULT_PROMPT))
    args = ap.parse_args()

    s = run(Path(args.evals), args.threshold, args.prompt)
    cats = ", ".join(f"{k} {v['passed']}/{v['total']}" for k, v in s["by_category"].items())
    print(f"\nPass rate: {s['passed']}/{s['total']} = {s['pass_rate']:.0%}  (gate {s['threshold']:.0%})  [{cats}]")
    print(f"EVAL GATE: {s['gate']}  -> {EVAL_RESULTS}")
    return 0 if s["gate"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
