from __future__ import annotations

import json

import numpy as np
import pandas as pd

from airline_satisfaction.research.controlled import RawPredictor, load_controlled_partitions
from airline_satisfaction.research.data import FEATURES
from airline_satisfaction.research.pilot import evaluate
from airline_satisfaction.research.quality import SharedPreprocessor, training_views


class FixedModel:
    def __init__(self):
        self.seen_columns = None

    def predict_proba(self, frame):
        self.seen_columns = list(frame.columns)
        return np.clip(frame["Age"].to_numpy(dtype=float) / 100, 0.01, 0.99)


def test_v2_holdout_label_changes_cannot_select_calibration_or_thresholds(tmp_path, toy_frames):
    raw = toy_frames[0].copy()
    raw["Inflight service"] = 4
    raw["satisfaction"] = np.where(raw["satisfaction"], "satisfied", "neutral or dissatisfied")
    source = tmp_path / "source"
    source.mkdir()
    raw.to_csv(source / "train.csv", index=False)
    config = {"source_dir": str(source), "holdout_rows": 100, "holdout_seed": 20261203}
    pilot = {
        "train_rows": 120,
        "tune_rows": 60,
        "probability_rows": 60,
        "conformal_rows": 60,
        "split_seed": 20261202,
    }
    data = load_controlled_partitions(config, pilot)
    train, y = data.xy("train")
    prep = SharedPreprocessor.fit(train)
    model = FixedModel()
    predictor = RawPredictor(model, prep)
    cfg = {
        "calibrators": ["identity", "temperature", "sigmoid", "isotonic"],
        "calibration_selection": "tune logloss",
        "conformal_methods": ["lac"],
        "alphas": [0.1],
        "nominal_automatic_coverages": [1, 0.9, 0.5],
        "stress_seed": 20261205,
    }
    first = tmp_path / "first"
    evaluate(predictor, data, cfg, first)
    selected = json.loads((first / "frozen_selection.json").read_text())
    data.frames["test"]["target_non_satisfied"] = 1 - data.frames["test"]["target_non_satisfied"]
    second = tmp_path / "second"
    evaluate(predictor, data, cfg, second)
    assert selected == json.loads((second / "frozen_selection.json").read_text())
    assert len(model.seen_columns) == len(FEATURES) + 14
    assert not {"id", "satisfaction", "target_non_satisfied", "record_hash"} & set(
        model.seen_columns
    )
    assert set(np.unique(y)) == {0, 1}


def test_v2_augmentation_is_controlled_across_model_rng_and_seed(toy_frames):
    raw = toy_frames[0].copy()
    raw["Inflight service"] = 4
    y = raw.satisfaction.astype(int).to_numpy()
    a, ya, ma = training_views(raw, y, augmented=True)
    np.random.seed(9876)
    b, yb, mb = training_views(raw, y, augmented=True)
    pd.testing.assert_frame_equal(a, b)
    np.testing.assert_array_equal(ya, yb)
    assert ma == mb
    assert len(a) == 2 * len(raw)
    plain, yp, mp = training_views(raw, y, augmented=False)
    assert len(plain) == len(a)
    np.testing.assert_array_equal(ya, yp)
    assert mp["added_missing_count"] == 0
