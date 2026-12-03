"""Tiny fictional fixtures test the annual protocol; they are not SFO observations."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airline_satisfaction.research.sfo import SFOPreprocessor, audit_dataset
from airline_satisfaction.research.sfo_report import verify_sfo
from airline_satisfaction.research.sfo_run import evaluate_model, run
from airline_satisfaction.research.sfo_sources import Q7_FEATURES, sha256


class DeterministicPredictor:
    def predict_proba(self, x):
        return np.clip((6 - x["Q7ART"].to_numpy(dtype=float)) / 6, 0.05, 0.95)


def make_source(n, seed):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.integers(0, 7, (n, 14)), columns=Q7_FEATURES)
    frame["Q7ALL"] = rng.integers(1, 6, n)
    frame["RESPNUM"] = np.arange(n)
    frame["RUNID"] = np.arange(n) // 5
    frame["WEIGHT"] = rng.uniform(0.5, 1.5, n)
    return frame


@pytest.fixture()
def tiny_protocol(tmp_path):
    root = tmp_path / "sources"
    root.mkdir()
    for year, n in [(2016, 400), (2017, 200)]:
        make_source(n, year).to_csv(root / f"survey_{year}.csv", index=False)
    config = {
        "protocol": "sfo-unit-fixture",
        "data_dir": str(root),
        "expected_sha256": {
            f"survey_{y}.csv": sha256(root / f"survey_{y}.csv") for y in [2016, 2017]
        },
        "split_seed": 20261206,
        "training_seeds": [42, 43, 44],
        "models": ["logistic"],
        "calibrators": ["identity", "temperature", "sigmoid", "isotonic"],
        "conformal_methods": ["lac", "aps"],
        "decision_nominal_coverage": 0.9,
        "cluster_bootstrap_resamples": 20,
    }
    return config


def test_2017_labels_cannot_change_calibration_or_thresholds(tmp_path, tiny_protocol):
    train, test, splits, _ = audit_dataset(Path(tiny_protocol["data_dir"]), tiny_protocol)
    prep = SFOPreprocessor.fit(train.x.iloc[splits["train"]])
    first = evaluate_model(
        DeterministicPredictor(), train, test, splits, prep, tiny_protocol, tmp_path / "first"
    )
    test.y = 1 - test.y
    second = evaluate_model(
        DeterministicPredictor(), train, test, splits, prep, tiny_protocol, tmp_path / "second"
    )
    assert first["frozen"] == second["frozen"]
    assert first["selected_metrics"]["brier"] != second["selected_metrics"]["brier"]
    assert prep.columns == tuple(train.x.columns)


def test_end_to_end_verifier_rejects_tampered_result(tmp_path, tiny_protocol):
    pytest.importorskip("tabm")  # run metadata records the research environment.
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(tiny_protocol), encoding="utf-8")
    output = tmp_path / "run"
    result = run(config_path, output)
    _, checks = verify_sfo(output, result)
    assert checks["passed"]
    bad = copy.deepcopy(result)
    bad["runs"][0]["evaluation"]["selected_metrics"]["brier"] += 0.01
    with pytest.raises(AssertionError, match="Mismatch"):
        verify_sfo(output, bad)
    aggregate_bad = copy.deepcopy(result)
    aggregate_bad["aggregate"][0]["log_loss_mean"] += 0.02
    with pytest.raises(AssertionError, match="Mismatch"):
        verify_sfo(output, aggregate_bad)
    with pytest.raises(FileExistsError):
        run(config_path, output)
    pred_path = output / "logistic_42" / "predictions.npz"
    with np.load(pred_path) as saved:
        arrays = {k: saved[k] for k in saved.files}
    arrays["respondent_ids"][0] = -99
    np.savez_compressed(pred_path, **arrays)
    with pytest.raises(AssertionError):
        verify_sfo(output, result)
