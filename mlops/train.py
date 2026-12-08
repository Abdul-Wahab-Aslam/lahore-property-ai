"""Train candidate models, track every run in MLflow, and promote a champion.

Flow:
  1. Load mlops/data/house_prices.csv, 80/20 split (fixed seed).
  2. Train each candidate -> log params, metrics (MAE, RMSE, R2, MAPE) and the model to MLflow.
  3. Pick the best candidate by MAE (the "challenger").
  4. Quality gate: challenger R2 must be >= MIN_R2 (default 0.80).
  5. Champion/challenger: if a champion already exists, it is re-scored on the same test set;
     the challenger is promoted only if its MAE is not worse (or with --force).
  6. Promotion = register in the MLflow Model Registry with alias "champion",
     and export mlops/model/champion.joblib + champion.json for the API.

Runs where MLflow works (inside Docker on Windows hosts that block pandas DLLs):
    docker compose run --rm trainer
    (= python -m mlops.train with MLFLOW_TRACKING_URI=http://mlflow:5000)
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
import sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from mlops.features import CHAMPION_META_PATH, CHAMPION_PATH, DATA_PATH, FEATURES, MODEL_DIR, load_dataset
from mlops.modeling import SEED, TEST_SIZE, candidates, evaluate, split

EXPERIMENT = "lahore-house-price"
REGISTERED_MODEL = "lahore-house-price"
MIN_R2 = float(os.getenv("MIN_R2", "0.80"))

# MLflow 3.x saves sklearn models with skops (not pickle) by default. skops refuses to load
# any type that is not on its built-in safe list (e.g. sklearn.tree._tree.Tree inside
# RandomForest / GradientBoosting), so we must declare those types explicitly.
# We only ever trust types from these package prefixes - never arbitrary classes.
TRUSTED_PREFIXES = ("sklearn.", "numpy.")
STATIC_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


def skops_trusted_types(model) -> list[str]:
    """Types skops flags as untrusted for this fitted model, restricted to TRUSTED_PREFIXES."""
    try:
        import skops.io as sio
        found = sio.get_untrusted_types(data=sio.dumps(model))
    except Exception:
        found = []
    rejected = [t for t in found if not t.startswith(TRUSTED_PREFIXES)]
    if rejected:
        raise RuntimeError(f"Refusing to trust non-sklearn/numpy types: {rejected}")
    return sorted(set(found) | set(STATIC_TRUSTED_TYPES))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="promote even if not better than current champion")
    args = ap.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(EXPERIMENT)
    print(f"MLflow tracking: {mlflow.get_tracking_uri()}  experiment: {EXPERIMENT}")

    X, y = load_dataset()
    X_train, X_test, y_train, y_test = split(X, y)
    print(f"Data: {len(X)} rows ({len(X_train)} train / {len(X_test)} test) from {DATA_PATH.name}")

    results = []
    for name, model in candidates().items():
        with mlflow.start_run(run_name=name) as run:
            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)
            mlflow.log_params({
                "model_type": name,
                "features": ",".join(FEATURES),
                "test_size": TEST_SIZE,
                "seed": SEED,
                "rows": len(X),
                **{f"hp_{k}": v for k, v in model.get_params().items() if isinstance(v, (int, float, str, bool))},
            })
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(DATA_PATH), artifact_path="data")
            info = mlflow.sklearn.log_model(
                model,
                name="model",
                signature=infer_signature(X_train, model.predict(X_train[:5])),
                input_example=X_train[:3],
                serialization_format="skops",
                skops_trusted_types=skops_trusted_types(model),
            )
            results.append({"name": name, "model": model, "metrics": metrics,
                            "run_id": run.info.run_id, "model_uri": info.model_uri})
        print(f"  {name:<18} MAE={metrics['mae']:8.2f}  RMSE={metrics['rmse']:8.2f}  "
              f"R2={metrics['r2']:.4f}  MAPE={metrics['mape']:.2%}")

    best = min(results, key=lambda r: r["metrics"]["mae"])
    print(f"Challenger: {best['name']} (MAE={best['metrics']['mae']:.2f}, R2={best['metrics']['r2']:.4f})")

    # Gate 1: absolute quality bar
    if best["metrics"]["r2"] < MIN_R2:
        print(f"REJECTED: R2 {best['metrics']['r2']:.4f} < MIN_R2 {MIN_R2}. Champion unchanged.")
        return 1

    # Gate 2: must not be worse than the current champion on the same test set
    if CHAMPION_PATH.exists() and not args.force:
        current = joblib.load(CHAMPION_PATH)
        current_mae = evaluate(current, X_test, y_test)["mae"]
        print(f"Current champion MAE on this test set: {current_mae:.2f}")
        if best["metrics"]["mae"] > current_mae:
            print("REJECTED: challenger is worse than the current champion. Champion unchanged.")
            return 1

    # Promote: registry alias + local export for the API
    client = MlflowClient()
    version = mlflow.register_model(best["model_uri"], REGISTERED_MODEL).version
    client.set_registered_model_alias(REGISTERED_MODEL, "champion", version)
    client.set_tag(best["run_id"], "champion", "true")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["model"], CHAMPION_PATH)
    meta = {
        "model_type": best["name"],
        "registered_model": REGISTERED_MODEL,
        "version": str(version),
        "alias": "champion",
        "run_id": best["run_id"],
        "metrics": best["metrics"],
        "features": FEATURES,
        "train_rows": len(X_train),
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version.split()[0],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    CHAMPION_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"PROMOTED: {REGISTERED_MODEL} v{version} @champion -> {CHAMPION_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
