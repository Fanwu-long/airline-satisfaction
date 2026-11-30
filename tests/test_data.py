from __future__ import annotations

import pandas as pd
import pytest

from airline_satisfaction.config import TARGET
from airline_satisfaction.data import (
    DataError,
    load_competition_data,
    normalise_target,
    stratified_subsample,
    validate_competition_frame,
)


def test_normalise_target_variants():
    series = pd.Series([True, False, "satisfied", "neutral or dissatisfied", 1, 0, "1", "0"])
    out = normalise_target(series)
    assert out.tolist() == [1, 0, 1, 0, 1, 0, 1, 0]


def test_validation_rejects_out_of_range(toy_frames):
    train, _, _ = toy_frames
    bad = train.copy()
    bad.loc[0, "Inflight wifi service"] = 9
    with pytest.raises(DataError):
        validate_competition_frame(bad, "train")


def test_validation_requires_columns(toy_frames):
    train, _, _ = toy_frames
    with pytest.raises(DataError):
        validate_competition_frame(train.drop(columns=["Age"]), "train")


def test_subsample_keeps_target(toy_frames):
    train, test, _ = toy_frames
    sampled_train, sampled_test = stratified_subsample(train, test, 100, 42)
    assert TARGET in sampled_train.columns
    assert len(sampled_train) <= 110
    assert len(sampled_test) > 0


def test_load_competition_data(tmp_path, toy_frames):
    train, test, sample = toy_frames
    raw = tmp_path / "raw"
    raw.mkdir()
    train.to_csv(raw / "train.csv", index=False)
    test.to_csv(raw / "test.csv", index=False)
    sample.to_csv(raw / "sample_submission.csv", index=False)
    dataset = load_competition_data(tmp_path)
    assert len(dataset.train) == len(train)
    assert dataset.y.sum() == int(train[TARGET].sum())
