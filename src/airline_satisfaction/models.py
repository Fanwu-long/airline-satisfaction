"""Model factories and CatBoost helpers."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

MODEL_NAMES = ("lgbm", "catboost", "xgb")


@dataclass
class ModelSettings:
    """Hyper-parameters shared by all training entry points."""

    seed: int = 42
    lgbm_estimators: int = 400
    xgb_estimators: int = 600
    catboost_iterations: int = 800
    catboost_depth: int = 8
    catboost_learning_rate: float = 0.05
    thread_count: int = -1


def _preprocessor(frame: pd.DataFrame, cat_cols: list[str]) -> ColumnTransformer:
    num_cols = [c for c in frame.columns if c not in cat_cols]
    return ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ],
        sparse_threshold=0.3,
    )


def make_lgbm(frame: pd.DataFrame, cat_cols: list[str], settings: ModelSettings) -> Pipeline:
    return Pipeline(
        [
            ("pre", _preprocessor(frame, cat_cols)),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=settings.lgbm_estimators,
                    learning_rate=0.05,
                    num_leaves=63,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=settings.seed,
                    n_jobs=settings.thread_count,
                    verbose=-1,
                ),
            ),
        ]
    )


def make_xgb(frame: pd.DataFrame, cat_cols: list[str], settings: ModelSettings) -> Pipeline:
    return Pipeline(
        [
            ("pre", _preprocessor(frame, cat_cols)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=settings.xgb_estimators,
                    learning_rate=0.04,
                    max_depth=7,
                    min_child_weight=20,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    tree_method="hist",
                    eval_metric="auc",
                    random_state=settings.seed,
                    n_jobs=settings.thread_count,
                    verbosity=0,
                ),
            ),
        ]
    )


def make_catboost(settings: ModelSettings) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=settings.catboost_iterations,
        learning_rate=settings.catboost_learning_rate,
        depth=settings.catboost_depth,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=settings.seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=settings.thread_count,
    )


def catboost_pool(
    frame: pd.DataFrame,
    target: pd.Series | None = None,
    cat_indices: list[int] | None = None,
) -> Pool:
    return Pool(frame, label=target, cat_features=cat_indices)


def catboost_predict(
    model: CatBoostClassifier, frame: pd.DataFrame, cat_indices: list[int]
) -> object:
    return model.predict_proba(Pool(frame, cat_features=cat_indices))[:, 1]


def make_model(
    name: str,
    frame: pd.DataFrame,
    cat_cols: list[str],
    settings: ModelSettings,
) -> Pipeline | CatBoostClassifier:
    if name == "lgbm":
        return make_lgbm(frame, cat_cols, settings)
    if name == "xgb":
        return make_xgb(frame, cat_cols, settings)
    if name == "catboost":
        return make_catboost(settings)
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
