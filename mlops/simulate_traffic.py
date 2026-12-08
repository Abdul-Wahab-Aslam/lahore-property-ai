"""Send synthetic /predict traffic so drift detection can be demonstrated end to end.

    normal: houses drawn from the same distribution as the training data (no drift expected)
    drift:  a market shift: mostly premium locations (mean location_score 9 instead of 6)

Usage (host or container):
    python -m mlops.simulate_traffic --mode normal --n 60
    python -m mlops.simulate_traffic --mode drift  --n 60 --url http://localhost:8000
"""

import argparse
import random
import sys

import requests

from mlops.features import FEATURES
from mlops.generate_data import generate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["normal", "drift"], default="normal")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else random.randint(1000, 999_999)
    rows = generate(args.n, seed=seed, location_mean=9.0 if args.mode == "drift" else 6.0)

    ok = 0
    for row in rows:
        payload = {f: row[f] for f in FEATURES}
        r = requests.post(f"{args.url}/predict", json=payload, timeout=10)
        if r.status_code == 200:
            ok += 1
        else:
            print(f"  {r.status_code}: {r.text[:200]}")
            if r.status_code == 503:
                return 1  # no champion model: stop early
    print(f"Sent {ok}/{args.n} '{args.mode}' predictions (seed {seed}) to {args.url}/predict")
    return 0 if ok == args.n else 1


if __name__ == "__main__":
    sys.exit(main())
