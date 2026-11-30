from __future__ import annotations

import numpy as np
import pandas as pd

from airline_satisfaction.config import COMBO_NAME, LOOKUP_PREFIX, TARGET
from airline_satisfaction.data import normalise_target
from airline_satisfaction.features import (
    FeatureBuilder,
    LookupEncoder,
    add_extended_features,
    combo_key,
    key_series,
)


def test_key_series_handles_nan():
    values = key_series(pd.Series(["a", None, np.nan, 1]))
    assert values.tolist() == ["a", "nan", "nan", "1"]


def test_lookup_encoder_fit_and_transform(toy_frames, toy_original):
    train, _, _ = toy_frames
    encoder = LookupEncoder.fit(toy_original)
    encoded = encoder.transform(train)
    assert f"{LOOKUP_PREFIX}Age" in encoded.columns
    assert f"{LOOKUP_PREFIX}{COMBO_NAME}" in encoded.columns
    assert encoded[f"{LOOKUP_PREFIX}Gender"].notna().all()
    assert len(encoder.encoded_columns) == 22


def test_lookup_is_independent_of_competition_target(toy_frames, toy_original):
    train, _, _ = toy_frames
    encoder_a = LookupEncoder.fit(toy_original)
    modified = toy_original.copy()
    modified[TARGET] = 1 - normalise_target(modified[TARGET]).astype(int)
    encoder_b = LookupEncoder.fit(modified)
    out_a = encoder_a.transform(train)[f"{LOOKUP_PREFIX}Seat comfort"].to_numpy()
    out_b = encoder_b.transform(train)[f"{LOOKUP_PREFIX}Seat comfort"].to_numpy()
    assert not np.allclose(out_a, out_b)


def test_unseen_value_becomes_nan(toy_frames, toy_original):
    train, _, _ = toy_frames
    encoder = LookupEncoder.fit(toy_original)
    modified = train.copy()
    modified["Class"] = "Hyperloop"
    encoded = encoder.transform(modified)
    assert encoded[f"{LOOKUP_PREFIX}Class"].isna().all()


def test_combo_key_is_stable(toy_frames):
    train, _, _ = toy_frames
    keys = combo_key(train)
    assert keys.iloc[0].count("|") == 2


def test_builder_without_original(toy_frames):
    train, test, _ = toy_frames
    builder = FeatureBuilder.fit(original=None)
    matrix = builder.transform(train)
    assert matrix.shape[1] == len(builder.feature_columns)
    cat_frame, indices = builder.catboost_frame(matrix)
    assert len(indices) == 5
    assert all(isinstance(value, str) for value in cat_frame["Flight Distance"].head())


def test_builder_with_original(toy_frames, toy_original):
    train, test, _ = toy_frames
    builder = FeatureBuilder.fit(toy_original, teacher_estimators=20)
    matrix = builder.transform(train)
    assert "ogp_lgb" in matrix.columns
    assert matrix["ogp_lgb"].between(0, 1).all()
    assert matrix.shape[1] == len(builder.feature_columns) + 23


def test_extended_features(toy_frames):
    train, _, _ = toy_frames
    extended = add_extended_features(train)
    assert {"delay_total", "rating_mean", "rating_std", "zero_ratings"} <= set(extended.columns)
