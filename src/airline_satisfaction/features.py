"""Feature engineering: original-data target rates and an original-only teacher."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import (
    CATBOOST_CATEGORICAL_COLUMNS,
    CATEGORICAL_COLUMNS,
    COMBO_NAME,
    DELAY_COLUMNS,
    FEATURE_COLUMNS,
    LOOKUP_PREFIX,
    RATING_COLUMNS,
    SMOOTH,
    TARGET,
)

LOGGER = logging.getLogger(__name__)


def key_series(series: pd.Series) -> pd.Series:
    """Stable string keys; missing values become the literal token `nan`."""

    return series.map(lambda v: "nan" if pd.isna(v) else str(v))


def _rate_map(keys: pd.Series, y: np.ndarray, p0: float, smooth: float) -> dict[str, float]:
    frame = pd.DataFrame({"k": keys.to_numpy(), "y": y})
    grouped = frame.groupby("k", sort=False)["y"].agg(["sum", "count"])
    rates = (grouped["sum"] + smooth * p0) / (grouped["count"] + smooth)
    return {str(k): float(v) for k, v in rates.items()}


def _apply_rate(keys: pd.Series, rate_map: dict[str, float]) -> np.ndarray:
    return keys.map(lambda k: rate_map.get(k, np.nan)).to_numpy(dtype=float)


def combo_key(frame: pd.DataFrame) -> pd.Series:
    return (
        key_series(frame["Type of Travel"])
        + "|"
        + key_series(frame["Class"])
        + "|"
        + key_series(frame["Customer Type"])
    )


@dataclass
class LookupEncoder:
    """Smoothed target-rate encoder fitted on an external, labelled dataset.

    Every feature value (including continuous ones such as Age) maps to the
    satisfaction rate observed in the *original* dataset. Because the original
    dataset is disjoint from the competition data, this is leakage-free with
    respect to the competition target.
    """

    feature_columns: list[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))
    maps: dict[str, dict[str, float]] = field(default_factory=dict)
    p0: float = 0.5
    smooth: float = SMOOTH

    @classmethod
    def fit(
        cls,
        original: pd.DataFrame,
        feature_columns: list[str] | None = None,
        smooth: float = SMOOTH,
    ) -> LookupEncoder:
        columns = list(feature_columns or FEATURE_COLUMNS)
        missing = [c for c in columns + [TARGET] if c not in original.columns]
        if missing:
            raise KeyError(f"original data missing {missing}")
        from .data import normalise_target

        target = normalise_target(original[TARGET])
        if target.isna().any():
            raise ValueError("original data contains unmappable target values")
        y = target.astype(int).to_numpy()
        p0 = float(y.mean())
        maps = {col: _rate_map(key_series(original[col]), y, p0, smooth) for col in columns}
        maps[COMBO_NAME] = _rate_map(combo_key(original), y, p0, smooth)
        return cls(feature_columns=columns, maps=maps, p0=p0, smooth=smooth)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        for col in self.feature_columns:
            out[f"{LOOKUP_PREFIX}{col}"] = _apply_rate(key_series(out[col]), self.maps[col])
        out[f"{LOOKUP_PREFIX}{COMBO_NAME}"] = _apply_rate(combo_key(out), self.maps[COMBO_NAME])
        return out

    @property
    def encoded_columns(self) -> list[str]:
        return [f"{LOOKUP_PREFIX}{c}" for c in self.feature_columns] + [
            f"{LOOKUP_PREFIX}{COMBO_NAME}"
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_columns": self.feature_columns,
            "maps": self.maps,
            "p0": self.p0,
            "smooth": self.smooth,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LookupEncoder:
        return cls(
            feature_columns=list(payload["feature_columns"]),
            maps={
                k: {str(vk): float(vv) for vk, vv in v.items()} for k, v in payload["maps"].items()
            },
            p0=float(payload["p0"]),
            smooth=float(payload["smooth"]),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> LookupEncoder:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _categorical_columns(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    return [
        c
        for c in columns
        if pd.api.types.is_string_dtype(frame[c])
        or pd.api.types.is_object_dtype(frame[c])
        or pd.api.types.is_categorical_dtype(frame[c])
        or pd.api.types.is_bool_dtype(frame[c])
    ]


def fit_teacher(
    original: pd.DataFrame,
    feature_columns: list[str] | None = None,
    seed: int = 42,
    n_estimators: int = 800,
) -> Pipeline:
    """Fit a LightGBM teacher on the original dataset only.

    Predictions of this model on the competition rows become the `ogp_lgb`
    feature. The teacher never sees competition labels.
    """

    columns = list(feature_columns or FEATURE_COLUMNS)
    X = original[columns].copy()
    from .data import normalise_target

    target = normalise_target(original[TARGET])
    if target.isna().any():
        raise ValueError("original data contains unmappable target values")
    y = target.astype(int).to_numpy()
    cat_cols = _categorical_columns(X, columns)
    num_cols = [c for c in columns if c not in cat_cols]

    pre = ColumnTransformer(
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
        ]
    )
    pipe = Pipeline(
        [
            ("pre", pre),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=n_estimators,
                    learning_rate=0.03,
                    num_leaves=63,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=seed,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )
    pipe.fit(X, y)
    return pipe


def _predict_in_chunks(pipe: Pipeline, X: pd.DataFrame, chunk: int = 50_000) -> np.ndarray:
    out = np.empty(len(X), dtype=np.float64)
    for start in range(0, len(X), chunk):
        end = min(start + chunk, len(X))
        out[start:end] = pipe.predict_proba(X.iloc[start:end])[:, 1]
    return out


@dataclass
class FeatureBuilder:
    """Transforms raw passenger rows into the model matrix.

    The builder is serialisable so training and inference share exactly the same
    feature logic.
    """

    feature_columns: list[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))
    categorical_columns: list[str] = field(default_factory=lambda: list(CATEGORICAL_COLUMNS))
    catboost_categorical_columns: list[str] = field(
        default_factory=lambda: list(CATBOOST_CATEGORICAL_COLUMNS)
    )
    lookup: LookupEncoder | None = None
    teacher: Pipeline | None = None
    extended: bool = False

    @property
    def uses_original(self) -> bool:
        return self.lookup is not None or self.teacher is not None

    @classmethod
    def fit(
        cls,
        original: pd.DataFrame | None = None,
        feature_columns: list[str] | None = None,
        extended: bool = False,
        seed: int = 42,
        teacher_estimators: int = 800,
    ) -> FeatureBuilder:
        columns = list(feature_columns or FEATURE_COLUMNS)
        builder = cls(feature_columns=columns, extended=extended)
        if original is not None and len(original):
            LOGGER.info("fitting target-rate lookups on original data (%s rows)", len(original))
            builder.lookup = LookupEncoder.fit(original, columns)
            LOGGER.info("fitting original-only teacher")
            builder.teacher = fit_teacher(
                original, columns, seed=seed, n_estimators=teacher_estimators
            )
        return builder

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_columns if c not in frame.columns]
        if missing:
            raise KeyError(f"input is missing required columns: {missing}")
        raw = frame[self.feature_columns].copy()
        out = raw.copy()
        if self.lookup is not None:
            out = self.lookup.transform(out)
        if self.teacher is not None:
            out["ogp_lgb"] = _predict_in_chunks(self.teacher, raw)
        if self.extended:
            out = add_extended_features(out)
        return out

    def catboost_frame(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
        """Return a CatBoost-ready frame with categorical columns as strings."""

        out = frame.copy()
        for col in self.catboost_categorical_columns:
            out[col] = key_series(out[col])
        indices = [out.columns.get_loc(c) for c in self.catboost_categorical_columns]
        return out, indices

    def sklearn_categoricals(self) -> list[str]:
        return [c for c in self.categorical_columns if c in self.feature_columns]

    def numeric_columns(self, frame: pd.DataFrame) -> list[str]:
        cats = set(self.sklearn_categoricals())
        return [c for c in frame.columns if c not in cats]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> FeatureBuilder:
        return joblib.load(path)

    def metadata(self) -> dict[str, Any]:
        return {
            "feature_columns": self.feature_columns,
            "categorical_columns": self.categorical_columns,
            "catboost_categorical_columns": self.catboost_categorical_columns,
            "uses_lookups": self.lookup is not None,
            "uses_teacher": self.teacher is not None,
            "extended_features": self.extended,
        }


def add_extended_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Optional, lightly-engineered aggregates.

    Kept behind a flag because the core experiments showed that raw + external
    rates were already strong and extra aggregates did not improve validation.
    """

    out = frame.copy()
    delays = out[DELAY_COLUMNS].apply(pd.to_numeric, errors="coerce")
    out["delay_total"] = delays.sum(axis=1)
    ratings = out[RATING_COLUMNS].apply(pd.to_numeric, errors="coerce")
    out["rating_mean"] = ratings.mean(axis=1)
    out["rating_std"] = ratings.std(axis=1)
    out["rating_min"] = ratings.min(axis=1)
    out["rating_max"] = ratings.max(axis=1)
    out["zero_ratings"] = (ratings <= 0).sum(axis=1)
    return out
