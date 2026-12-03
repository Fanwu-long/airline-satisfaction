from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from airline_satisfaction.research.data import (
    FEATURES,
    RATINGS,
    load_partitions,
    prepare_frame,
    stress_frames,
)


def _source(toy_frames, start=0):
    frame = toy_frames[0].copy()
    frame["id"] += start
    frame["Inflight service"] = 4
    frame["satisfaction"] = np.where(frame["satisfaction"], "satisfied", "neutral or dissatisfied")
    return frame


def test_research_split_has_22_features_and_no_label_in_inputs(tmp_path, toy_frames):
    frame = _source(toy_frames)
    frame.iloc[:480].to_csv(tmp_path / "train.csv", index=False)
    frame.iloc[480:].to_csv(tmp_path / "test.csv", index=False)
    data = load_partitions(
        tmp_path, train_rows=120, tune_rows=60, probability_rows=60, conformal_rows=60, test_rows=0
    )
    assert len(data.frames["test"]) == 120
    assert len(FEATURES) == 22
    x, y = data.xy("train")
    assert "satisfaction" not in x and "id" not in x and "record_hash" not in x
    assert x.shape == (120, 22) and set(y) == {0, 1}
    assert data.manifest["unused_source_train_rows"] == 180
    again = load_partitions(
        tmp_path, train_rows=120, tune_rows=60, probability_rows=60, conformal_rows=60
    )
    assert data.manifest == again.manifest


def test_research_split_rejects_overlap(tmp_path, toy_frames):
    frame = _source(toy_frames)
    frame.to_csv(tmp_path / "train.csv", index=False)
    frame.iloc[:100].to_csv(tmp_path / "test.csv", index=False)
    with pytest.raises(ValueError, match="Overlapping"):
        load_partitions(tmp_path)


def test_duplicates_and_label_direction(toy_frames):
    source = _source(toy_frames)
    duplicate = source.iloc[[0]].copy()
    duplicate["id"] = 100_000
    clean, dropped = prepare_frame(pd.concat([source, duplicate], ignore_index=True))
    assert dropped == 1
    expected = (source["satisfaction"] == "neutral or dissatisfied").astype(int)
    np.testing.assert_array_equal(clean["target_non_satisfied"], expected)
    duplicate["satisfaction"] = (
        "satisfied" if source.iloc[0]["satisfaction"] != "satisfied" else "neutral or dissatisfied"
    )
    with pytest.raises(ValueError, match="Conflicting"):
        prepare_frame(pd.concat([source, duplicate], ignore_index=True))


def test_stress_masks_only_ratings_and_preserves_clean(toy_frames):
    clean = _source(toy_frames)[FEATURES]
    scenarios = stress_frames(clean)
    pd.testing.assert_frame_equal(scenarios["clean"], clean)
    assert (
        scenarios["missing_30pct"][RATINGS].isna().sum().sum()
        > scenarios["missing_10pct"][RATINGS].isna().sum().sum()
    )
    pd.testing.assert_series_equal(scenarios["missing_30pct"]["Age"], clean["Age"])
    assert scenarios["digital_ratings_outage"]["Online boarding"].isna().all()
