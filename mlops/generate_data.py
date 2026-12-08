"""Generate a reproducible synthetic Lahore house-price dataset.

Price logic is calibrated to the ranges in docs/*.txt, for example a 10 marla house
in Bahria Town (location_score ~6) at ~PKR 3-5 crore = 300-500 lakh.

    location_score: 1-10 (higher = more premium area)
        ~9  DHA Lahore (developed phases)
        ~7  Johar Town
        ~6  Bahria Town Lahore
        ~3  outer / developing areas

Usage:  python -m mlops.generate_data        (writes mlops/data/house_prices.csv)
        python -m mlops.generate_data --rows 1000 --seed 7 --out some.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from mlops.features import DATA_PATH, FEATURES, TARGET

SIZES = np.array([3, 5, 7, 8, 10, 12, 15, 20, 40])  # marla (20 = 1 kanal, 40 = 2 kanal)
SIZE_P = np.array([0.06, 0.24, 0.08, 0.10, 0.22, 0.07, 0.06, 0.13, 0.04])


def generate(n: int = 600, seed: int = 42, location_mean: float = 6.0) -> list[dict]:
    rng = np.random.default_rng(seed)
    size = rng.choice(SIZES, size=n, p=SIZE_P)
    bedrooms = np.clip(np.round(1 + size / 4 + rng.normal(0, 0.8, n)), 1, 8).astype(int)
    bathrooms = np.clip(bedrooms + rng.integers(-1, 2, n), 1, 9).astype(int)
    location_score = np.clip(np.round(rng.normal(location_mean, 2.0, n), 1), 1.0, 10.0)

    per_marla_lakh = 8 + 5 * location_score             # 13 (score 1) .. 58 (score 10) lakh per marla
    base = size * per_marla_lakh + bedrooms * 8 + bathrooms * 5
    price_lakh = np.round(base * rng.normal(1.0, 0.08, n), 1)  # +/- ~8% market noise

    return [
        dict(zip(FEATURES + [TARGET], (int(s), int(b), int(ba), float(l), float(p))))
        for s, b, ba, l, p in zip(size, bedrooms, bathrooms, location_score, price_lakh)
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=DATA_PATH)
    args = ap.parse_args()

    rows = generate(args.rows, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FEATURES + [TARGET])
        w.writeheader()
        w.writerows(rows)

    prices = np.array([r[TARGET] for r in rows])
    print(f"Wrote {len(rows)} rows to {args.out}")
    print(f"price_lakh  min={prices.min():.0f}  median={np.median(prices):.0f}  max={prices.max():.0f}")


if __name__ == "__main__":
    main()
