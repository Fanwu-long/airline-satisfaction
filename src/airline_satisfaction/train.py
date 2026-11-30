"""Train single models with out-of-fold predictions."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import __version__
from .config import ID_COL, default_artifacts_dir, default_data_dir
from .cv import fold_slices, make_folds
from .data import Dataset, load_dataset, stratified_subsample
from .features import FeatureBuilder
from .metrics import summary
from .models import (
    MODEL_NAMES,
    ModelSettings,
    make_model,
)
from .utils import save_json, save_submission

LOGGER = logging.getLogger(__name__)


@dataclass
class TrainOptions:
    data_dir: Path = field(default_factory=default_data_dir)
    artifacts_dir: Path = field(default_factory=default_artifacts_dir)
    models: list[str] = field(default_factory=lambda: list(MODEL_NAMES))
    seed: int = 42
    n_splits: int = 5
    with_original: bool = True
    extended: bool = False
    max_rows: int | None = None
    teacher_estimators: int = 800
    bootstrap: int = 50
    settings: ModelSettings = field(default_factory=ModelSettings)
    save_models: bool = True

    def resolved(self) -> TrainOptions:
        self.data_dir = Path(self.data_dir).expanduser().resolve()
        self.artifacts_dir = Path(self.artifacts_dir).expanduser().resolve()
        unknown = [m for m in self.models if m not in MODEL_NAMES]
        if unknown:
            raise ValueError(f"unknown models {unknown}; choose from {MODEL_NAMES}")
        return self


def _prepare_matrix(
    builder: FeatureBuilder,
    frame: pd.DataFrame,
    model_name: str,
) -> tuple[pd.DataFrame, list[int] | None]:
    matrix = builder.transform(frame)
    if model_name == "catboost":
        matrix, cat_indices = builder.catboost_frame(matrix)
        return matrix, cat_indices
    return matrix, None


def train_one_model(
    dataset: Dataset,
    builder: FeatureBuilder,
    model_name: str,
    folds: np.ndarray,
    options: TrainOptions,
) -> dict[str, Any]:
    """Train one model, write OOF/test arrays and metrics, return the metrics."""

    started = time.time()
    y = dataset.y
    X, cat_indices = _prepare_matrix(builder, dataset.train, model_name)
    X_test, _ = _prepare_matrix(builder, dataset.test, model_name)
    cat_cols = builder.sklearn_categoricals()
    oof = np.zeros(len(X), dtype=np.float64)
    fold_aucs: list[float] = []

    for fold, train_idx, valid_idx in fold_slices(folds):
        fold_start = time.time()
        model = make_model(model_name, X, cat_cols, options.settings)
        if model_name == "catboost":
            from catboost import Pool

            model.fit(
                Pool(X.iloc[train_idx], y[train_idx], cat_features=cat_indices), verbose=False
            )
            pred = model.predict_proba(Pool(X.iloc[valid_idx], cat_features=cat_indices))[:, 1]
        else:
            model.fit(X.iloc[train_idx], y[train_idx])
            pred = model.predict_proba(X.iloc[valid_idx])[:, 1]
        oof[valid_idx] = pred
        fold_auc = float(np.nan)
        from sklearn.metrics import roc_auc_score

        fold_auc = float(roc_auc_score(y[valid_idx], pred))
        fold_aucs.append(fold_auc)
        LOGGER.info(
            "%s fold %d/%d auc=%.6f (%.1fs)",
            model_name,
            fold + 1,
            options.n_splits,
            fold_auc,
            time.time() - fold_start,
        )

    metrics = summary(y, oof, n_boot=options.bootstrap, seed=options.seed)
    metrics.update(
        {
            "model": model_name,
            "fold_aucs": fold_aucs,
            "fold_mean": float(np.mean(fold_aucs)),
            "fold_std": float(np.std(fold_aucs)),
            "fold_gap": float(max(fold_aucs) - min(fold_aucs)),
            "n_splits": options.n_splits,
            "seed": options.seed,
            "feature_builder": builder.metadata(),
            "elapsed_seconds": round(time.time() - started, 1),
            "version": __version__,
        }
    )

    LOGGER.info("%s OOF AUC=%.6f (%.1fs)", model_name, metrics["auc"], metrics["elapsed_seconds"])

    # Refit on all rows for the test predictions.
    full = make_model(model_name, X, cat_cols, options.settings)
    if model_name == "catboost":
        from catboost import Pool

        full.fit(Pool(X, y, cat_features=cat_indices), verbose=False)
        test_pred = full.predict_proba(Pool(X_test, cat_features=cat_indices))[:, 1]
        if options.save_models:
            model_dir = options.artifacts_dir / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            full.save_model(str(model_dir / "catboost.cbm"))
    else:
        full.fit(X, y)
        test_pred = full.predict_proba(X_test)[:, 1]
        if options.save_models:
            model_dir = options.artifacts_dir / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(full, model_dir / f"{model_name}.joblib")

    oof_dir = options.artifacts_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    np.save(oof_dir / f"{model_name}_oof.npy", oof)
    np.save(oof_dir / f"{model_name}_test.npy", test_pred)

    save_json(options.artifacts_dir / "metrics" / f"{model_name}.json", metrics)
    save_submission(
        dataset.sample,
        dataset.test[ID_COL],
        test_pred,
        options.artifacts_dir / f"submission_{model_name}.csv",
    )
    return metrics


def train(options: TrainOptions) -> dict[str, dict[str, Any]]:
    """Run the full training workflow for the requested models."""

    options = options.resolved()
    options.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (options.artifacts_dir / "metrics").mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(options.data_dir, with_original=options.with_original)
    if options.max_rows:
        dataset.train, dataset.test = stratified_subsample(
            dataset.train, dataset.test, options.max_rows, options.seed
        )
        dataset.sample = dataset.sample[
            dataset.sample[ID_COL].isin(dataset.test[ID_COL])
        ].reset_index(drop=True)
        LOGGER.info("subsampled to train=%s test=%s", dataset.train.shape, dataset.test.shape)

    builder = FeatureBuilder.fit(
        dataset.original if options.with_original else None,
        seed=options.seed,
        extended=options.extended,
        teacher_estimators=options.teacher_estimators,
    )
    builder.save(options.artifacts_dir / "feature_builder.joblib")

    y = dataset.y
    folds = make_folds(y, options.n_splits, options.seed)
    np.save(options.artifacts_dir / "folds.npy", folds)
    np.save(options.artifacts_dir / "y.npy", y)
    dataset.test[ID_COL].to_csv(options.artifacts_dir / "test_ids.csv", index=False)

    results: dict[str, dict[str, Any]] = {}
    for model_name in options.models:
        results[model_name] = train_one_model(dataset, builder, model_name, folds, options)

    best_name = max(results, key=lambda name: results[name]["auc"])
    metadata = {
        "version": __version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "best_model": best_name,
        "models": {
            name: {"oof_auc": m["auc"], "log_loss": m["log_loss"]} for name, m in results.items()
        },
        "features": builder.metadata(),
        "seed": options.seed,
        "n_splits": options.n_splits,
        "with_original": options.with_original,
        "n_train": int(len(dataset.train)),
        "n_test": int(len(dataset.test)),
        "settings": asdict(options.settings),
    }
    save_json(options.artifacts_dir / "metadata.json", metadata)
    save_json(options.artifacts_dir / "metrics" / "all_models.json", results)
    LOGGER.info("best model: %s (OOF AUC %.6f)", best_name, results[best_name]["auc"])
    return results
