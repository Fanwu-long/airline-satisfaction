from __future__ import annotations

import json

import joblib
import numpy as np

from airline_satisfaction.features import FeatureBuilder
from airline_satisfaction.models import ModelSettings, make_lgbm
from airline_satisfaction.predict import Predictor


def test_predictor_roundtrip(tmp_path, toy_frames):
    train, test, _ = toy_frames
    builder = FeatureBuilder.fit(original=None)
    matrix = builder.transform(train)
    model = make_lgbm(matrix, builder.sklearn_categoricals(), ModelSettings(lgbm_estimators=20))
    model.fit(matrix, train["satisfaction"].astype(int))

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    builder.save(model_dir / "feature_builder.joblib")
    joblib.dump(model, model_dir / "lgbm.joblib")
    (model_dir / "metadata.json").write_text(json.dumps({"model": "lgbm"}), encoding="utf-8")

    predictor = Predictor(model_dir)
    probabilities = predictor.predict_frame(test)
    assert len(probabilities) == len(test)
    assert np.all((probabilities >= 0) & (probabilities <= 1))

    input_path = tmp_path / "input.csv"
    test.to_csv(input_path, index=False)
    output = predictor.predict_csv(input_path, tmp_path / "out.csv")
    assert list(output.columns) == ["id", "satisfaction", "prediction"]
