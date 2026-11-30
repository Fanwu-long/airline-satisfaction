"""Bundle the best model for inference / the FastAPI service."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .config import TARGET, default_artifacts_dir
from .utils import load_json, save_json


def export_model(
    artifacts_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Copy the feature builder and a fitted model into a self-contained folder."""

    artifacts = Path(artifacts_dir or default_artifacts_dir()).expanduser().resolve()
    target_dir = Path(out_dir or artifacts / "model").expanduser().resolve()
    metadata_path = artifacts / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"missing {metadata_path}; train a model first")
    metadata = load_json(metadata_path)
    name = model_name or metadata["best_model"]

    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(artifacts / "feature_builder.joblib", target_dir / "feature_builder.joblib")

    if name == "catboost":
        shutil.copy2(artifacts / "models" / "catboost.cbm", target_dir / "catboost.cbm")
    else:
        shutil.copy2(artifacts / "models" / f"{name}.joblib", target_dir / f"{name}.joblib")

    model_metrics = {}
    metrics_path = artifacts / "metrics" / f"{name}.json"
    if metrics_path.exists():
        model_metrics = load_json(metrics_path)

    bundle = {
        "model": name,
        "target": TARGET,
        "oof_auc": model_metrics.get("auc"),
        "log_loss": model_metrics.get("log_loss"),
        "features": metadata.get("features", {}),
        "trained_at": metadata.get("trained_at"),
        "seed": metadata.get("seed"),
        "version": metadata.get("version"),
        "threshold": 0.5,
    }
    save_json(target_dir / "metadata.json", bundle)
    return bundle
