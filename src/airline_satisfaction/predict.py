"""Inference from a saved model bundle."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from .config import ID_COL, TARGET
from .features import FeatureBuilder

LOGGER = logging.getLogger(__name__)


class Predictor:
    """Load a FeatureBuilder + fitted model and score passenger rows."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir).expanduser().resolve()
        builder_path = self.model_dir / "feature_builder.joblib"
        if not builder_path.exists():
            raise FileNotFoundError(f"missing {builder_path}")
        self.builder: FeatureBuilder = FeatureBuilder.load(builder_path)
        metadata_path = self.model_dir / "metadata.json"
        self.metadata: dict[str, Any] = (
            json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        )
        self.model_name = self.metadata.get("model") or self._infer_model_name()
        self.cat_indices: list[int] | None = None
        if self.model_name == "catboost":
            self.model = CatBoostClassifier()
            self.model.load_model(str(self.model_dir / "catboost.cbm"))
        else:
            self.model = joblib.load(self.model_dir / f"{self.model_name}.joblib")

    def _infer_model_name(self) -> str:
        if (self.model_dir / "catboost.cbm").exists():
            return "catboost"
        for name in ("lgbm", "xgb"):
            if (self.model_dir / f"{name}.joblib").exists():
                return name
        raise FileNotFoundError(f"no model file found in {self.model_dir}")

    def predict_frame(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = self.builder.transform(frame)
        if self.model_name == "catboost":
            matrix, self.cat_indices = self.builder.catboost_frame(matrix)
            return self.model.predict_proba(Pool(matrix, cat_features=self.cat_indices))[:, 1]
        return self.model.predict_proba(matrix)[:, 1]

    def predict_csv(
        self,
        input_path: str | Path,
        output_path: str | Path,
        threshold: float = 0.5,
    ) -> pd.DataFrame:
        frame = pd.read_csv(input_path)
        probabilities = self.predict_frame(frame)
        out = pd.DataFrame({ID_COL: frame[ID_COL] if ID_COL in frame else np.arange(len(frame))})
        out[TARGET] = probabilities
        out["prediction"] = (probabilities >= threshold).astype(int)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_path, index=False)
        LOGGER.info("wrote %d predictions to %s", len(out), output_path)
        return out
