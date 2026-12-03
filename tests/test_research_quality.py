from __future__ import annotations

import json
from dataclasses import is_dataclass

import numpy as np
import pandas as pd
import pytest

from airline_satisfaction.research.data import CATEGORICAL, FEATURES, RATINGS
from airline_satisfaction.research.quality import (
    SharedPreprocessor,
    decision_masks,
    fit_confidence_threshold,
    matched_confidence_diagnostic,
    policy_metrics,
    quality_mask,
    training_views,
)

NUMERIC = [column for column in FEATURES if column not in CATEGORICAL]
DIGITAL = ["Inflight wifi service", "Ease of Online booking", "Online boarding"]
INDICATORS = [f"missing__{column}" for column in RATINGS]


def _frame(n=8):
    frame = pd.DataFrame({column: np.arange(n, dtype=float) % 6 for column in NUMERIC})
    for column in CATEGORICAL:
        frame[column] = pd.Series([f"{column}:known"] * n, dtype=object)
    return frame[FEATURES]


def test_preprocessor_train_only_statistics_cannot_be_polluted_by_transform_or_inputs():
    train = _frame(4)
    for column in NUMERIC:
        train[column] = [0.0, 2.0, 6.0, np.nan]
    train[RATINGS[-1]] = np.nan
    train["Arrival Delay in Minutes"] = [np.inf, -np.inf, np.nan, np.nan]
    before = train.copy(deep=True)
    fitted = SharedPreprocessor.fit(train)
    assert is_dataclass(fitted)
    assert set(fitted.numeric_medians) == set(NUMERIC)
    expected = {column: 2.0 for column in NUMERIC}
    expected[RATINGS[-1]] = 0.0
    expected["Arrival Delay in Minutes"] = 0.0
    assert fitted.numeric_medians == expected
    pd.testing.assert_frame_equal(train, before)

    test = _frame(3)
    for column in NUMERIC:
        test[column] = [np.nan, 1e9, -1e9]
    test_before = test.copy(deep=True)
    transformed = fitted.transform(test)
    for column, median in expected.items():
        assert transformed.loc[0, column] == median
        assert transformed.loc[1, column] == 1e9
        assert transformed.loc[2, column] == -1e9
    pd.testing.assert_frame_equal(test, test_before)
    assert fitted.numeric_medians == expected
    train[NUMERIC] = 999.0
    assert fitted.numeric_medians == expected
    fitted.transform(_frame(2))
    assert fitted.numeric_medians == expected


def test_preprocessor_zero_nonfinite_missing_columns_unknown_categories_and_allowlist():
    train = _frame(4)
    train[RATINGS[0]] = [0.0, 2.0, np.inf, np.nan]
    fitted = SharedPreprocessor.fit(train)
    assert fitted.numeric_medians[RATINGS[0]] == 1.0
    test = _frame(5)
    test[RATINGS[0]] = [0.0, np.nan, np.inf, -np.inf, 4.0]
    test[RATINGS[1]] = pd.Series([0, pd.NA, 2, 3, 4], dtype="Int64")
    test["Gender"] = pd.Series(["unknown", None, "0", 7, "known"], dtype=object)
    test["Class"] = pd.Categorical(["Eco", None, "unseen", "Eco", "Eco"])
    test = test.drop(columns=[RATINGS[-1], "Customer Type", "Age"])
    for name in ("id", "satisfaction", "target_non_satisfied", "record_hash", "target", "label"):
        test[name] = 12345
    test[INDICATORS[0]] = 9.0  # Forged indicators must also be ignored.
    test.index = [5, 5, 9, 1, 3]
    before = test.copy(deep=True)
    result = fitted.transform(test)
    pd.testing.assert_frame_equal(test, before)
    assert result.columns.tolist() == [*FEATURES, *INDICATORS]
    assert result.index.tolist() == test.index.tolist()
    np.testing.assert_array_equal(result[INDICATORS[0]], [0.0, 1.0, 1.0, 1.0, 0.0])
    np.testing.assert_array_equal(result[RATINGS[0]], [0.0, 1.0, 1.0, 1.0, 4.0])
    np.testing.assert_array_equal(result[INDICATORS[1]], [0, 1, 0, 0, 0])
    assert (result[INDICATORS[-1]] == 1.0).all()
    assert (result[RATINGS[-1]] == fitted.numeric_medians[RATINGS[-1]]).all()
    assert (result["Age"] == fitted.numeric_medians["Age"]).all()
    assert result["Gender"].tolist() == ["unknown", "<missing>", "0", "7", "known"]
    assert result["Class"].tolist() == ["Eco", "<missing>", "unseen", "Eco", "Eco"]
    assert (result["Customer Type"] == "<missing>").all()
    assert all(result[column].dtype == object for column in CATEGORICAL)
    assert all(result[column].dtype == np.float64 for column in [*NUMERIC, *INDICATORS])
    assert np.isfinite(result[[*NUMERIC, *INDICATORS]]).all().all()
    reordered = test[test.columns[::-1]]
    pd.testing.assert_frame_equal(result, fitted.transform(reordered))


def test_preprocessor_absent_training_columns_and_empty_transform():
    train = pd.DataFrame({"id": [100], "target": [1]})
    fitted = SharedPreprocessor.fit(train)
    assert fitted.numeric_medians == dict.fromkeys(NUMERIC, 0.0)
    result = fitted.transform(pd.DataFrame(index=[42]))
    assert result.shape == (1, 36)
    assert (result[NUMERIC] == 0).all().all()
    assert (result[INDICATORS] == 1).all().all()
    assert (result[CATEGORICAL] == "<missing>").all().all()
    empty = fitted.transform(pd.DataFrame())
    assert empty.shape == (0, 36)
    assert empty.columns.tolist() == [*FEATURES, *INDICATORS]
    with pytest.raises(ValueError, match="at least one"):
        SharedPreprocessor.fit(pd.DataFrame())


def test_numeric_strings_are_parsed_and_unparseable_ratings_are_missing():
    train = _frame(4)
    train[RATINGS[0]] = ["0", "4", "bad", None]
    fitted = SharedPreprocessor.fit(train)
    result = fitted.transform(train)
    assert fitted.numeric_medians[RATINGS[0]] == 2.0
    assert result[RATINGS[0]].tolist() == [0.0, 4.0, 2.0, 2.0]
    assert result[INDICATORS[0]].tolist() == [0.0, 0.0, 1.0, 1.0]
    np.testing.assert_array_equal(
        quality_mask(train, max_missing_ratings=0), [True, True, False, False]
    )


def test_frame_validation_rejects_duplicates_and_non_dataframe():
    duplicated = pd.DataFrame([[1, 2]], columns=[RATINGS[0], RATINGS[0]])
    fitted = SharedPreprocessor.fit(_frame())
    for operation in (SharedPreprocessor.fit, fitted.transform, quality_mask):
        with pytest.raises(ValueError, match="unique"):
            operation(duplicated)
        with pytest.raises(TypeError, match="DataFrame"):
            operation([[1, 2]])


def test_plain_training_views_are_two_identical_raw_copies_without_target_leakage():
    train = _frame(5)
    train.loc[1, RATINGS[0]] = np.nan
    train.loc[2, "Age"] = np.inf
    train.loc[3, "Class"] = None
    train = train.drop(columns=[RATINGS[-1], "Customer Type"])
    for column in ("id", "target", "satisfaction", "target_non_satisfied", "record_hash"):
        train[column] = np.arange(len(train))
    train.index = [9, 8, 7, 6, 5]
    y = pd.Series([0, 1, 0, 1, 1], index=[1, 2, 3, 4, 5])
    before, before_y = train.copy(deep=True), y.copy(deep=True)
    raw, labels, meta = training_views(train, y, augmented=False)
    expected = pd.concat([train.reindex(columns=FEATURES)] * 2, ignore_index=True)
    pd.testing.assert_frame_equal(raw, expected)
    np.testing.assert_array_equal(labels, [*y, *y])
    pd.testing.assert_frame_equal(train, before)
    pd.testing.assert_series_equal(y, before_y)
    assert meta["view_count"] == 2
    assert meta["base_rows"] == 5
    assert meta["actual_added_missing_fraction"] == 0.0
    assert meta["added_missing_count"] == 0
    raw.loc[0, "Age"] = 777
    labels[0] = 1
    pd.testing.assert_frame_equal(train, before)
    pd.testing.assert_series_equal(y, before_y)


def test_augmented_views_use_identical_fixed_mask_across_models_seeds_and_global_rng(monkeypatch):
    train = _frame(100)
    train.loc[0, RATINGS[0]] = np.nan
    y = np.arange(len(train)) % 2
    before = train.copy(deep=True)
    # Legacy/model RNG must be irrelevant: augmentation uses a local Generator.
    monkeypatch.setattr(np.random, "random", lambda *args: pytest.fail("global RNG used"))
    outputs = [training_views(train, y, augmented=True) for _ in range(4)]
    raw, labels, meta = outputs[0]
    for other_raw, other_labels, other_meta in outputs[1:]:
        pd.testing.assert_frame_equal(raw, other_raw)
        np.testing.assert_array_equal(labels, other_labels)
        assert meta == other_meta
    mask = np.random.default_rng(20261204).random((len(train), len(RATINGS))) < 0.15
    expected_second = train.copy()
    expected_second[RATINGS] = expected_second[RATINGS].mask(mask)
    expected = pd.concat([train, expected_second], ignore_index=True)
    pd.testing.assert_frame_equal(raw, expected)
    assert raw.shape == (2 * len(train), 22)
    np.testing.assert_array_equal(labels, np.concatenate([y, y]))
    not_ratings = [column for column in FEATURES if column not in RATINGS]
    pd.testing.assert_frame_equal(
        raw.iloc[len(train) :][not_ratings].reset_index(drop=True), train[not_ratings]
    )
    assert meta["mask_seed"] == 20261204
    assert meta["mask_rate"] == 0.15
    added = int((mask & ~train[RATINGS].isna().to_numpy()).sum())
    assert meta["added_missing_count"] == added
    assert meta["actual_added_missing_fraction"] == added / (len(train) * 14)
    pd.testing.assert_frame_equal(train, before)
    changed, _, _ = training_views(train, y, augmented=True, seed=20261205)
    assert not changed[RATINGS].isna().equals(raw[RATINGS].isna())
    reversed_y, _, _ = training_views(train, 1 - y, augmented=True)
    pd.testing.assert_frame_equal(raw, reversed_y)


@pytest.mark.parametrize("mask_rate", [0.0, 1.0])
def test_augmentation_rate_endpoints_and_actual_new_missingness(mask_rate):
    train = _frame(2)
    train.loc[0, RATINGS[:3]] = [np.nan, np.inf, -np.inf]
    raw, _, meta = training_views(train, [0, 1], augmented=True, mask_rate=mask_rate)
    pd.testing.assert_frame_equal(raw.iloc[:2], train)
    if mask_rate == 0:
        pd.testing.assert_frame_equal(raw.iloc[2:].reset_index(drop=True), train)
        assert meta["actual_added_missing_fraction"] == 0
    else:
        assert raw.iloc[2:][RATINGS].isna().all().all()
        assert meta["added_missing_count"] == 25
        assert meta["actual_added_missing_fraction"] == 25 / 28


def test_quality_counts_raw_missing_zero_and_digital_outage_even_with_relaxed_limit():
    frame = _frame(6)
    frame.loc[0, RATINGS] = 0.0
    frame.loc[1, RATINGS[:2]] = np.nan
    frame.loc[2, ["Food and drink", "Seat comfort", "Cleanliness"]] = np.nan
    frame.loc[3, DIGITAL] = np.nan
    frame.loc[4, RATINGS[:3]] = [np.inf, -np.inf, np.nan]
    frame.loc[5, ["Age", "Class"]] = np.nan
    before = frame.copy(deep=True)
    result = quality_mask(frame)
    np.testing.assert_array_equal(result, [True, True, False, False, False, True])
    assert result.dtype == np.bool_
    relaxed = quality_mask(frame, max_missing_ratings=14)
    np.testing.assert_array_equal(relaxed, [True, True, True, False, True, True])
    pd.testing.assert_frame_equal(frame, before)
    np.testing.assert_array_equal(quality_mask(_frame(3).drop(columns=RATINGS[:2])), [True] * 3)
    np.testing.assert_array_equal(quality_mask(_frame(3).drop(columns=DIGITAL)), [False] * 3)
    np.testing.assert_array_equal(quality_mask(pd.DataFrame(index=[3, 4])), [False, False])
    assert quality_mask(pd.DataFrame()).shape == (0,)


@pytest.mark.parametrize("coverage", [0.0, 0.25, 0.5, 0.9, 1.0])
def test_threshold_exact_lower_quantile_and_coverage_endpoints(coverage):
    p = np.array([0.0, 0.1, 0.2, 0.35, 0.5, 0.51, 0.8, 1.0])
    before = p.copy()
    result = fit_confidence_threshold(p, nominal_coverage=coverage)
    expected = np.quantile(np.maximum(p, 1 - p), 1 - coverage, method="lower")
    assert result == expected
    assert isinstance(result, float)
    np.testing.assert_array_equal(p, before)


def test_decision_masks_are_frozen_threshold_gates_accepting_equal_confidence():
    frame = _frame(4)
    frame.loc[1, DIGITAL] = np.nan
    frame.loc[3, DIGITAL] = np.nan
    frame["target_non_satisfied"] = [0, 1, 0, 1]
    p = np.array([0.5, 0.75, 0.25, 0.6])
    masks = decision_masks(frame, p, threshold=0.75)
    expected = {
        "force_all": [True, True, True, True],
        "confidence_only": [False, True, True, False],
        "quality_only": [True, False, True, False],
        "quality_and_confidence": [False, False, True, False],
    }
    assert masks.keys() == expected.keys()
    for name, mask in masks.items():
        assert mask.dtype == np.bool_
        np.testing.assert_array_equal(mask, expected[name])
    frame["target_non_satisfied"] = 1 - frame["target_non_satisfied"]
    for name, mask in decision_masks(frame, p, threshold=0.75).items():
        np.testing.assert_array_equal(mask, masks[name])
    for mask in decision_masks(pd.DataFrame(), [], threshold=0.75).values():
        assert mask.shape == (0,) and mask.dtype == np.bool_


def test_threshold_ties_are_not_an_exact_coverage_guarantee():
    p = np.full(8, 0.75)
    threshold = fit_confidence_threshold(p, nominal_coverage=0.5)
    assert threshold == 0.75
    assert decision_masks(_frame(8), p, threshold)["confidence_only"].sum() == 8
    diagnostic = matched_confidence_diagnostic(np.ones(8), p, 4)
    assert diagnostic["accepted_count"] == 4
    assert diagnostic["coverage"] == 0.5


def test_policy_metrics_confident_errors_costs_and_false_negative_direction():
    y = np.array([1, 0, 1, 0, 1, 0])
    p = np.array([0.01, 0.99, 0.9, 0.1, 0.2, 0.8])
    accepted = np.array([True, True, True, True, False, False])
    before_y, before_p, before_mask = y.copy(), p.copy(), accepted.copy()
    result = policy_metrics(y, p, accepted, review_costs=(0, 0.05, 0.2, 2))
    assert result["n"] == 6
    assert result["accepted_count"] == 4
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["review_fraction"] == pytest.approx(1 / 3)
    assert result["accepted_error"] == 0.5
    assert result["accepted_errors_per_all"] == pytest.approx(2 / 6)
    assert result["missed_non_satisfied_fraction_all"] == pytest.approx(1 / 6)
    assert result["missed_non_satisfied_accepted_count"] == 1
    assert result["false_positive_accepted_count"] == 1
    assert result["random_at_matched_coverage_expected_error"] == pytest.approx(4 / 6)
    assert set(result["cost_per_record"]) == {"0", "0.05", "0.2", "2"}
    for cost in (0, 0.05, 0.2, 2):
        assert result["cost_per_record"][str(cost)] == pytest.approx(2 / 6 + cost / 3)
        assert result["random_at_matched_coverage_expected_cost"][str(cost)] == pytest.approx(
            (2 / 3) * (4 / 6) + cost / 3
        )
    np.testing.assert_array_equal(y, before_y)
    np.testing.assert_array_equal(p, before_p)
    np.testing.assert_array_equal(accepted, before_mask)
    json.dumps(result, allow_nan=False)


def test_digital_outage_rejects_all_with_undefined_error_and_review_only_cost():
    frame = _frame(3)
    frame[DIGITAL] = np.nan
    y, p = np.array([1, 0, 1]), np.array([0.01, 0.99, 0.9])
    for name in ("quality_only", "quality_and_confidence"):
        accepted = decision_masks(frame, p, threshold=0.75)[name]
        assert not accepted.any()
        metrics = policy_metrics(y, p, accepted)
        diagnostic = matched_confidence_diagnostic(y, p, accepted_count=0)
        assert {
            key: value for key, value in diagnostic.items() if key != "diagnostic_only"
        } == metrics
        assert diagnostic["diagnostic_only"] is True
        assert metrics["accepted_count"] == 0
        assert metrics["coverage"] == 0.0
        assert metrics["review_fraction"] == 1.0
        assert metrics["accepted_error"] is None
        assert metrics["accepted_errors_per_all"] == 0.0
        assert metrics["missed_non_satisfied_fraction_all"] == 0.0
        assert metrics["missed_non_satisfied_accepted_count"] == 0
        assert metrics["false_positive_accepted_count"] == 0
        assert metrics["random_at_matched_coverage_expected_error"] == pytest.approx(2 / 3)
        for cost in (0.01, 0.05, 0.20, 0.50):
            assert metrics["cost_per_record"][str(cost)] == cost
            assert metrics["random_at_matched_coverage_expected_cost"][str(cost)] == cost
        json.dumps(metrics, allow_nan=False)


def test_force_all_matches_full_error_and_probability_half_predicts_non_satisfied():
    y, p = [0, 1, 0, 1], [0.5, 0.5, 0.0, 1.0]
    result = policy_metrics(y, p, [True] * 4)
    assert result["accepted_error"] == 0.25
    assert result["coverage"] == 1.0
    assert result["review_fraction"] == 0.0
    assert result["missed_non_satisfied_fraction_all"] == 0.0
    assert all(value == 0.25 for value in result["cost_per_record"].values())
    assert result["cost_per_record"] == result["random_at_matched_coverage_expected_cost"]


@pytest.mark.parametrize("k", [0, 1, 2, 4, 5])
def test_matched_confidence_exact_coverage_stable_ties_and_custom_costs(k):
    y = np.array([0, 1, 1, 0, 1])
    p = np.array([0.99, 0.99, 0.75, 0.5, 0.0])
    quality_accepted = np.arange(len(y)) < k
    reference = policy_metrics(y, p, quality_accepted)
    expected_order = [4, 0, 1, 2, 3]
    selected = np.zeros(len(y), dtype=bool)
    selected[expected_order[:k]] = True
    expected = policy_metrics(y, p, selected, review_costs=(0.123,))
    result = matched_confidence_diagnostic(y, p, k, review_costs=(0.123,))
    assert result == {**expected, "diagnostic_only": True}
    assert result["accepted_count"] == reference["accepted_count"]
    assert result["coverage"] == reference["coverage"]
    assert "threshold" not in result
    inverted = matched_confidence_diagnostic(1 - y, p, k, review_costs=(0.123,))
    assert inverted == {**policy_metrics(1 - y, p, selected, (0.123,)), "diagnostic_only": True}


def test_high_confidence_is_not_a_correctness_guarantee_at_matched_coverage():
    frame = _frame(4)
    frame.loc[:1, DIGITAL] = np.nan
    y, p = np.array([1, 0, 1, 0]), np.array([0.01, 0.99, 0.75, 0.25])
    quality = policy_metrics(y, p, quality_mask(frame))
    diagnostic = matched_confidence_diagnostic(y, p, quality["accepted_count"])
    assert quality["coverage"] == diagnostic["coverage"] == 0.5
    assert quality["accepted_error"] == 0.0
    assert diagnostic["accepted_error"] == 1.0
    assert diagnostic["random_at_matched_coverage_expected_error"] == 0.5


@pytest.mark.parametrize(
    "bad", [[np.nan], [np.inf], [-0.01], [1.01], [[0.5]], 0.5, [0.2j], ["bad"]]
)
def test_all_probability_entrypoints_validate_inputs(bad):
    for operation in (
        lambda: fit_confidence_threshold(bad),
        lambda: decision_masks(_frame(1), bad, threshold=0.75),
        lambda: policy_metrics([0], bad, [True]),
        lambda: matched_confidence_diagnostic([0], bad, 1),
    ):
        with pytest.raises(ValueError, match="p must"):
            operation()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.1, 1.1, True, "0.9"])
def test_fraction_parameters_reject_invalid_values(bad):
    with pytest.raises(ValueError, match="nominal_coverage"):
        fit_confidence_threshold([0.5], bad)
    with pytest.raises(ValueError, match="threshold"):
        decision_masks(_frame(1), [0.5], bad)
    with pytest.raises(ValueError, match="mask_rate"):
        training_views(_frame(1), [0], augmented=True, mask_rate=bad)


@pytest.mark.parametrize("bad", [-1, 1.5, True, "2", np.nan])
def test_count_and_seed_parameters_reject_invalid_values(bad):
    with pytest.raises(ValueError, match="max_missing_ratings"):
        quality_mask(_frame(), max_missing_ratings=bad)
    with pytest.raises(ValueError, match="accepted_count"):
        matched_confidence_diagnostic([0], [0.5], bad)
    with pytest.raises(ValueError, match="seed"):
        training_views(_frame(1), [0], augmented=True, seed=bad)


@pytest.mark.parametrize("bad_y", [[], [[0]], [2], [np.nan], ["1"], [1j]])
def test_metrics_and_training_validate_binary_nonempty_labels(bad_y):
    with pytest.raises(ValueError, match="y must"):
        policy_metrics(bad_y, [0.5], [True])
    with pytest.raises(ValueError, match="y must"):
        training_views(_frame(1), bad_y, augmented=True)


@pytest.mark.parametrize("bad_cost", [-0.1, np.nan, np.inf, True, "0.1"])
def test_review_cost_validation(bad_cost):
    with pytest.raises(ValueError, match="review_costs"):
        policy_metrics([0], [0.5], [False], review_costs=(bad_cost,))


def test_empty_misaligned_and_nonboolean_arrays_are_rejected():
    with pytest.raises(ValueError, match="empty"):
        fit_confidence_threshold([])
    with pytest.raises(ValueError, match="same length"):
        decision_masks(_frame(1), [0.5, 0.5], 0.75)
    with pytest.raises(ValueError, match="same length"):
        policy_metrics([0], [0.5, 0.6], [True])
    with pytest.raises(ValueError, match="same length"):
        policy_metrics([0], [0.5], [True, False])
    with pytest.raises(ValueError, match="same length"):
        training_views(_frame(2), [0], augmented=False)
    for bad in ([1], ["False"], [[True]], [np.nan]):
        with pytest.raises(ValueError, match="boolean"):
            policy_metrics([0], [0.5], bad)
    with pytest.raises(ValueError, match="exceed"):
        matched_confidence_diagnostic([0], [0.5], 2)
    with pytest.raises(ValueError, match="augmented"):
        training_views(_frame(1), [0], augmented="yes")
