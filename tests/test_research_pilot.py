from __future__ import annotations

import json

import numpy as np

from airline_satisfaction.research.data import FEATURES, SurveyPartitions
from airline_satisfaction.research.pilot import evaluate, fixed_coverage_cutoffs, selective_metrics


class RecordingPredictor:
    def __init__(self, output):
        self.output = output
        self.predict_calls = 0

    def predict_proba(self, frame):
        self.predict_calls += 1
        if self.predict_calls > 3:
            # Three development predictions precede test access. Selection is already persisted.
            assert (self.output / "frozen_selection.json").exists()
        return np.clip(frame["Age"].to_numpy(dtype=float) / 100, 0.02, 0.98)


def test_test_labels_cannot_change_fitted_calibration_choice(tmp_path, toy_frames):
    raw = toy_frames[0].copy()
    raw["Inflight service"] = 4
    raw["target_non_satisfied"] = (~raw["satisfaction"]).astype(int)
    frames = {
        name: chunk.reset_index(drop=True)
        for name, chunk in zip(
            ["train", "tune", "probability_calibration", "conformal_calibration", "test"],
            [raw.iloc[i : i + 120] for i in range(0, 600, 120)],
            strict=True,
        )
    }
    config = {
        "calibrators": ["identity", "temperature", "sigmoid", "isotonic"],
        "calibration_selection": "minimum tuning logloss",
        "conformal_methods": ["lac", "aps"],
        "alphas": [0.1],
        "nominal_automatic_coverages": [1, 0.9, 0.5],
        "stress_seed": 42,
    }
    first = tmp_path / "first"
    evaluate(RecordingPredictor(first), SurveyPartitions(frames, {}), config, first)
    frozen_first = json.loads((first / "frozen_selection.json").read_text())
    changed = {name: frame.copy() for name, frame in frames.items()}
    changed["test"]["target_non_satisfied"] = 1 - changed["test"]["target_non_satisfied"]
    second = tmp_path / "second"
    evaluate(RecordingPredictor(second), SurveyPartitions(changed, {}), config, second)
    frozen_second = json.loads((second / "frozen_selection.json").read_text())
    assert frozen_first == frozen_second
    for name in frames:
        assert set(FEATURES).issubset(frames[name].columns)


def test_threshold_reports_actual_not_requested_coverage():
    cutoffs = fixed_coverage_cutoffs(
        np.array([0.01, 0.02, 0.1, 0.2, 0.7, 0.85, 0.95, 0.99]), [1, 0.5]
    )
    result = selective_metrics(
        np.array([0, 1, 0, 1]), np.array([0.49, 0.51, 0.48, 0.52]), cutoffs["0.5"]
    )
    assert result["accepted_fraction"] == 0
    assert result["accepted_error"] is None
    assert result["review_fraction"] == 1
    assert cutoffs["1"] == 0.5
