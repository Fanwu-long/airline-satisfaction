"""Collect experiment metrics into a machine-readable report."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "artifacts" / "metrics"
OUT = ROOT / "docs" / "legacy" / "v1_leaderboard_snapshot.json"

FIELDS = [
    "auc",
    "auc_ci95",
    "log_loss",
    "brier",
    "ece",
    "ks",
    "lift_top10pct",
    "fold_aucs",
    "fold_mean",
    "fold_std",
]


def collect() -> dict:
    models: dict[str, dict] = {}
    for path in sorted(METRICS.glob("*.json")):
        if path.name == "all_models.json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "auc" not in payload:
            continue
        models[payload.get("model", path.stem)] = {key: payload.get(key) for key in FIELDS}
    return models


def main() -> None:
    models = collect()
    stack = models.get("stack", {})
    report = {
        "project": {
            "name": "Airline Satisfaction",
            "competition": "Kaggle Playground S6E10",
            "url": "https://www.kaggle.com/competitions/playground-series-s6e10",
            "metric": "ROC AUC",
            "train_rows": 699635,
            "test_rows": 299844,
            "features": 21,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
        "leaderboard": {
            "public_lb": 0.96188,
            "private_lb": 0.96238,
            "rank": 164,
            "teams": 3734,
            "percentile": 4.39,
            "final_submission": "G4 public OOF stack",
        },
        "ablation": [
            {
                "stage": "Baseline",
                "change": "LightGBM, raw features",
                "oof_auc": 0.958691,
                "public_lb": 0.95802,
                "private_lb": 0.95927,
            },
            {
                "stage": "T1",
                "change": "+ original-data target rates",
                "oof_auc": 0.959667,
                "public_lb": 0.95915,
                "private_lb": 0.96021,
            },
            {
                "stage": "T2",
                "change": "CatBoost + Flight Distance categorical",
                "oof_auc": 0.960255,
                "public_lb": 0.96014,
                "private_lb": 0.96069,
            },
            {
                "stage": "T3",
                "change": "+ original-only teacher",
                "oof_auc": 0.960671,
                "public_lb": 0.96043,
                "private_lb": 0.96104,
            },
            {
                "stage": "In-house stack",
                "change": "CatBoost + LightGBM + XGBoost logit stack",
                "oof_auc": round(stack.get("auc", 0.0), 6),
                "public_lb": None,
                "private_lb": None,
            },
            {
                "stage": "G4",
                "change": "+ public OOF library (18 members)",
                "oof_auc": 0.962183,
                "public_lb": 0.96188,
                "private_lb": 0.96238,
            },
        ],
        "models": models,
        "stack": {
            "members": models.get("stack", {}).get("members", ["catboost", "lgbm", "xgb"]),
            "oof_auc": stack.get("auc"),
            "log_loss": stack.get("log_loss"),
            "brier": stack.get("brier"),
            "ece": stack.get("ece"),
            "lift_top10pct": stack.get("lift_top10pct"),
        },
        "reproduction": {
            "command": "airline-satisfaction train --model all && airline-satisfaction stack --max-corr 0.9995",
            "seed": 42,
            "folds": 5,
            "environment": "Python 3.14, CPU (24 threads)",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    print(json.dumps(report["stack"], indent=2))


if __name__ == "__main__":
    main()
