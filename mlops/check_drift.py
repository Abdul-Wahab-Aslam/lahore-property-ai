"""Data-drift detection with the two-sample Kolmogorov-Smirnov test.

Reference: the training data, mlops/data/house_prices.csv
Current:   live traffic, mlops/logs/predictions.jsonl (written by POST /predict)

For every input feature, plus the price (training target vs. served prediction), we run
scipy.stats.ks_2samp(reference, current). The KS statistic D is the largest gap between
the two empirical CDFs; the p-value is the probability of a gap at least that large if
both samples came from the same distribution.

Decision rule
    A feature drifts when p < alpha (default 0.05). Five tests run at once, so by default
    alpha is Bonferroni-corrected (alpha / n_tests = 0.01) to keep the false-alarm rate
    near 5% overall. Set DRIFT_CORRECTION=none to apply the raw alpha to each test.
    Fewer than MIN_SAMPLES live predictions -> status "insufficient_data", no drift claimed.

Usage
    python -m mlops.check_drift                    # exit 0 = no drift, 1 = drift detected
    python -m mlops.check_drift --window 200       # only the last 200 predictions
    python -m mlops.check_drift --alpha 0.05 --min-samples 30
Result is also written to mlops/logs/drift_report.json (read by GET /check-drift and n8n).
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
from scipy.stats import ks_2samp

from mlops.features import DATA_PATH, FEATURES, LOG_DIR, PREDICTIONS_LOG, TARGET, load_dataset

ALPHA = float(os.getenv("DRIFT_ALPHA", "0.05"))
MIN_SAMPLES = int(os.getenv("DRIFT_MIN_SAMPLES", "30"))
CORRECTION = os.getenv("DRIFT_CORRECTION", "bonferroni").lower()  # bonferroni | none
DRIFT_REPORT = LOG_DIR / "drift_report.json"
COLUMNS = FEATURES + [TARGET]


def load_reference() -> dict[str, np.ndarray]:
    X, y = load_dataset(DATA_PATH)
    ref = {f: X[:, i] for i, f in enumerate(FEATURES)}
    ref[TARGET] = y
    return ref


def load_current(window: int | None = None) -> dict[str, np.ndarray]:
    rows = []
    if PREDICTIONS_LOG.exists():
        with open(PREDICTIONS_LOG, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    rows.append([float(rec[c]) for c in COLUMNS])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue  # skip corrupt / partial lines instead of failing the whole check
    if window:
        rows = rows[-window:]
    arr = np.array(rows, dtype=float).reshape(-1, len(COLUMNS))
    return {c: arr[:, i] for i, c in enumerate(COLUMNS)}


def detect_drift(alpha: float = ALPHA, min_samples: int = MIN_SAMPLES,
                 window: int | None = None, correction: str = CORRECTION) -> dict:
    ref = load_reference()
    cur = load_current(window)
    n_cur = len(cur[TARGET])
    effective_alpha = alpha / len(COLUMNS) if correction == "bonferroni" else alpha

    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test": "ks_2samp",
        "alpha": alpha,
        "correction": correction,
        "effective_alpha": round(effective_alpha, 5),
        "min_samples": min_samples,
        "window": window,
        "reference_rows": len(ref[TARGET]),
        "current_rows": n_cur,
        "features": {},
        "drifted_features": [],
    }

    if n_cur < min_samples:
        report.update(status="insufficient_data", drift_detected=False,
                      message=f"Need at least {min_samples} predictions, have {n_cur}.")
        return report

    for col in COLUMNS:
        res = ks_2samp(ref[col], cur[col])
        p = float(res.pvalue)
        drift = p < effective_alpha
        report["features"][col] = {
            "ks_statistic": round(float(res.statistic), 4),
            "p_value": float(f"{p:.4g}"),
            "drift": drift,
            "reference_mean": round(float(ref[col].mean()), 2),
            "current_mean": round(float(cur[col].mean()), 2),
        }
        if drift:
            report["drifted_features"].append(col)

    detected = bool(report["drifted_features"])
    report.update(
        status="drift" if detected else "ok",
        drift_detected=detected,
        min_p_value=min(v["p_value"] for v in report["features"].values()),
        message=(f"Drift in {', '.join(report['drifted_features'])}: consider retraining."
                 if detected else "No significant drift."),
    )
    return report


def save_report(report: dict) -> None:
    DRIFT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    DRIFT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="KS-test data drift check (exit 0 = ok, 1 = drift)")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    ap.add_argument("--window", type=int, default=None, help="only the last N predictions")
    ap.add_argument("--correction", choices=["bonferroni", "none"], default=CORRECTION)
    args = ap.parse_args()

    report = detect_drift(args.alpha, args.min_samples, args.window, args.correction)
    save_report(report)

    print(f"Reference: {report['reference_rows']} rows ({DATA_PATH.name})   "
          f"Current: {report['current_rows']} predictions ({PREDICTIONS_LOG.name})")
    print(f"KS test, alpha={report['alpha']} ({report['correction']}) -> per-feature cutoff p < {report['effective_alpha']}")
    for col, r in report["features"].items():
        print(f"  {col:<15} D={r['ks_statistic']:.3f}  p={r['p_value']:<10.4g} "
              f"mean {r['reference_mean']:>8} -> {r['current_mean']:>8}  {'DRIFT' if r['drift'] else 'ok'}")
    print(f"{report['status'].upper()}: {report['message']}  -> {DRIFT_REPORT}")
    return 1 if report["drift_detected"] else 0


if __name__ == "__main__":
    sys.exit(main())
