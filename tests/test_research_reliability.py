from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

import airline_satisfaction.research.reliability as reliability
from airline_satisfaction.research.reliability import (
    class_and_group_coverage,
    conformal_metrics,
    fit_calibrator,
    fit_conformal,
    probability_metrics,
    risk_coverage,
)

CALIBRATORS = ("identity", "temperature", "sigmoid", "isotonic")


@pytest.mark.parametrize("method", CALIBRATORS)
def test_calibrators_endpoints_empty_batch_and_input_immutability(method):
    y = np.array([0, 1, 0, 1])
    p = np.array([0.0, 0.25, 0.75, 1.0])
    before_y, before_p = y.copy(), p.copy()
    calibrator = fit_calibrator(method, y, p)
    transformed = calibrator.transform(p)
    assert transformed.shape == p.shape
    assert np.all(np.isfinite(transformed))
    assert np.all((transformed >= 0) & (transformed <= 1))
    assert calibrator.transform(np.array([])).shape == (0,)
    np.testing.assert_array_equal(y, before_y)
    np.testing.assert_array_equal(p, before_p)
    assert calibrator.metadata["method"] == method
    assert calibrator.metadata["n_calibration"] == len(y)
    assert calibrator.metadata["positive_label"] == 1


def test_identity_preserves_valid_probabilities_without_aliasing():
    p = np.array([0.0, 0.5, 1.0])
    result = fit_calibrator("identity", np.array([0, 1, 1]), p).transform(p)
    np.testing.assert_array_equal(result, p)
    result[0] = 1.0
    assert p[0] == 0.0


def test_temperature_improves_nll_and_preserves_order_and_auc():
    p = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95])
    y = np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 1])
    calibrator = fit_calibrator("temperature", y, p)
    transformed = calibrator.transform(p)
    assert calibrator.temperature > 1.0
    assert np.all(np.diff(transformed) > 0.0)
    assert roc_auc_score(y, transformed) == roc_auc_score(y, p)
    assert probability_metrics(y, transformed)["log_loss"] < probability_metrics(y, p)["log_loss"]
    np.testing.assert_allclose(transformed, expit(logit(p) / calibrator.temperature))
    np.testing.assert_array_equal(transformed >= 0.5, p >= 0.5)


def test_temperature_optimizer_uses_only_calibration_nll_in_log_temperature(monkeypatch):
    y_cal = np.array([0, 1, 0, 1])
    p_cal = np.array([0.0, 0.25, 0.75, 1.0])
    minimize = reliability.minimize_scalar
    calls = []

    def spy(objective, **kwargs):
        calls.append(kwargs)
        scaled = logit(np.clip(p_cal, 1e-12, 1 - 1e-12)) / 2.0
        manual = np.mean(np.logaddexp(0.0, (1 - 2 * y_cal) * scaled))
        assert objective(np.log(2.0)) == pytest.approx(manual)
        assert kwargs["method"] == "bounded"
        assert kwargs["bounds"][0] < 0 < kwargs["bounds"][1]
        return minimize(objective, **kwargs)

    monkeypatch.setattr(reliability, "minimize_scalar", spy)
    calibrator = fit_calibrator("temperature", y_cal, p_cal)
    calibrator.transform(np.array([0.1, 0.2, 0.9]))
    assert len(calls) == 1


def test_temperature_optimizer_failure_is_explicit(monkeypatch):
    monkeypatch.setattr(
        reliability,
        "minimize_scalar",
        lambda *args, **kwargs: SimpleNamespace(success=False, fun=np.nan, x=np.nan),
    )
    with pytest.raises(RuntimeError, match="optimization failed"):
        fit_calibrator("temperature", np.array([0, 1]), np.array([0.25, 0.75]))


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_sklearn_calibrator_fits_only_supplied_calibration_rows(method, monkeypatch):
    y_cal = np.array([0, 0, 1, 1])
    p_cal = np.array([0.0, 0.25, 0.75, 1.0])
    cls = reliability.LogisticRegression if method == "sigmoid" else reliability.IsotonicRegression
    original_fit = cls.fit
    calls = []

    def spy(self, x, y, *args, **kwargs):
        calls.append((np.array(x), np.array(y)))
        return original_fit(self, x, y, *args, **kwargs)

    monkeypatch.setattr(cls, "fit", spy)
    calibrator = fit_calibrator(method, y_cal, p_cal)
    calibrator.transform(np.linspace(0, 1, 17))
    calibrator.transform(np.array([0.4]))
    assert len(calls) == 1
    expected_x = logit(np.clip(p_cal, 1e-12, 1 - 1e-12))[:, None] if method == "sigmoid" else p_cal
    np.testing.assert_array_equal(calls[0][0], expected_x)
    np.testing.assert_array_equal(calls[0][1], y_cal)


def test_isotonic_clips_outside_fitted_domain():
    calibrator = fit_calibrator("isotonic", np.array([0, 1, 0, 1]), np.array([0.2, 0.4, 0.6, 0.8]))
    np.testing.assert_allclose(
        calibrator.transform(np.array([0.0, 0.2, 0.5, 0.8, 1.0])), [0, 0, 0.5, 1, 1]
    )


@pytest.mark.parametrize("method", CALIBRATORS)
def test_calibrator_state_is_frozen_after_fit(method):
    y_cal = np.array([0, 1, 0, 1])
    p_cal = np.array([0.1, 0.25, 0.75, 0.9])
    calibrator = fit_calibrator(method, y_cal, p_cal)
    p_eval = np.array([0.2, 0.6, 0.8])
    expected = calibrator.transform(p_eval)
    before_metadata = calibrator.metadata
    # Caller mutations and unrelated prediction batches cannot change fitted state.
    y_cal[:] = 1 - y_cal
    p_cal[:] = 0.5
    calibrator.transform(np.linspace(0, 1, 11))
    np.testing.assert_array_equal(calibrator.transform(p_eval), expected)
    assert calibrator.metadata == before_metadata


def test_sigmoid_requires_both_classes():
    with pytest.raises(ValueError, match="both classes"):
        fit_calibrator("sigmoid", np.array([0, 0]), np.array([0.1, 0.2]))


def test_unknown_calibrator_rejected():
    with pytest.raises(ValueError, match="method"):
        fit_calibrator("unknown", np.array([0, 1]), np.array([0.1, 0.9]))


def test_probability_metrics_hand_calculation_with_positive_label_one():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.0, 0.5, 0.75, 1.0])
    result = probability_metrics(y, p)
    assert set(result) == {
        "roc_auc",
        "average_precision",
        "log_loss",
        "brier",
        "ece_15",
        "accuracy_at_0_5",
    }
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    expected_nll = -np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))
    assert result["roc_auc"] == 0.5
    assert result["average_precision"] == pytest.approx(7 / 12)
    assert result["log_loss"] == pytest.approx(expected_nll)
    assert result["brier"] == pytest.approx(1.3125 / 4)
    assert result["ece_15"] == pytest.approx(1.75 / 4)
    assert result["accuracy_at_0_5"] == 0.75


def test_ece_uses_weighted_equal_width_bins_including_one():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.01, 0.02, 0.08, 1.0])
    # The first two share bin 0: weight 2/4 times |0.5 - 0.015|.
    expected = 0.5 * abs(0.5 - 0.015) + 0.25 * 0.08
    assert probability_metrics(y, p)["ece_15"] == pytest.approx(expected)


@pytest.mark.parametrize("label", [0, 1])
def test_single_class_metrics_are_explicit_and_finite(label):
    result = probability_metrics(np.array([label, label]), np.array([0.0, 1.0]))
    assert result["roc_auc"] is None
    assert result["average_precision"] == float(label)
    assert np.isfinite(result["log_loss"])


@pytest.mark.parametrize("method,expected", [("lac", 0.5), ("aps", 1.0)])
def test_finite_sample_quantile_is_hand_computed_order_statistic(method, expected):
    y_cal = np.array([0, 1, 1, 0])
    p_cal = np.array([0.125, 0.75, 0.5, 0.75])
    # LAC sorted scores: .125, .25, .5, .75; APS: .75, .875, 1, 1.
    # ceil((4+1)*(1-.4)) = 3, without interpolation.
    conformal = fit_conformal(y_cal, p_cal, alpha=0.4, method=method)
    assert conformal.quantile == expected
    assert conformal.rank == 3
    assert conformal.alpha == 0.4
    assert conformal.method == method
    assert conformal.metadata["n_calibration"] == 4
    assert conformal.metadata["quantile"] == expected


@pytest.mark.parametrize("method", ["lac", "aps"])
def test_finite_sample_rank_above_n_uses_infinity(method):
    conformal = fit_conformal(np.array([0, 1, 0]), np.array([0.125, 0.75, 0.5]), method=method)
    assert conformal.rank == 4
    assert np.isposinf(conformal.quantile)
    result = conformal.predict_sets(np.array([0.0, 0.5, 1.0]))
    assert result.shape == (3, 2)
    assert result.dtype == np.bool_
    assert result.all()


def test_rank_equal_n_uses_finite_maximum():
    conformal = fit_conformal(np.array([0, 1, 0]), np.array([0.125, 0.75, 0.5]), alpha=0.25)
    assert conformal.rank == 3
    assert conformal.quantile == 0.5


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 1.1, np.nan, np.inf, -np.inf, True, "0.1", None])
def test_invalid_conformal_alpha_rejected(alpha):
    with pytest.raises(ValueError, match="alpha"):
        fit_conformal(np.array([0, 1]), np.array([0.25, 0.75]), alpha=alpha)


def test_unknown_conformal_method_rejected():
    with pytest.raises(ValueError, match="method"):
        fit_conformal(np.array([0, 1]), np.array([0.25, 0.75]), method="randomized")


def test_lac_empty_singleton_doubleton_and_boundary_ties():
    narrow = fit_conformal(np.array([0, 1, 0]), np.array([0.25, 0.75, 0.25]), alpha=0.5)
    assert narrow.quantile == 0.25
    np.testing.assert_array_equal(
        narrow.predict_sets(np.array([0.0, 0.25, 0.5, 0.75, 1.0])),
        [[True, False], [True, False], [False, False], [False, True], [False, True]],
    )
    tied = fit_conformal(np.array([0, 1, 0]), np.array([0.5, 0.5, 0.5]), alpha=0.5)
    np.testing.assert_array_equal(tied.predict_sets(np.array([0.5])), [[True, True]])


def test_aps_inclusive_sorted_probability_scores_and_cutoff_ties():
    conformal = fit_conformal(
        np.array([0, 1, 0]), np.array([0.25, 0.75, 0.25]), alpha=0.5, method="aps"
    )
    assert conformal.quantile == 0.75
    # Score is inclusive through the candidate class, not exclusive-before it.
    np.testing.assert_array_equal(
        conformal.predict_sets(np.array([0.25, 0.75, 0.5, 0.0, 1.0])),
        [[True, False], [False, True], [False, False], [False, False], [False, False]],
    )


def test_aps_probability_ties_treat_both_labels_identically_and_deterministically():
    conformal = fit_conformal(
        np.array([0, 1, 0]), np.array([0.5, 0.5, 0.5]), alpha=0.5, method="aps"
    )
    assert conformal.quantile == 1.0
    probabilities = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_array_equal(
        conformal.predict_sets(probabilities), np.ones((5, 2), dtype=bool)
    )
    np.testing.assert_array_equal(
        conformal.predict_sets(probabilities), conformal.predict_sets(probabilities)
    )


@pytest.mark.parametrize("method", ["lac", "aps"])
def test_conformal_fit_uses_only_calibration_and_does_not_recompute_at_prediction(method):
    y_cal = np.array([0, 1, 0, 1])
    p_cal = np.array([0.125, 0.75, 0.25, 0.875])
    conformal = fit_conformal(y_cal, p_cal, alpha=0.4, method=method)
    metadata = conformal.metadata
    expected = conformal.predict_sets(np.array([0.25, 0.5, 0.75]))
    y_cal[:] = 1 - y_cal
    p_cal[:] = 0.5
    conformal.predict_sets(np.linspace(0, 1, 21))
    assert conformal.metadata == metadata
    np.testing.assert_array_equal(conformal.predict_sets(np.array([0.25, 0.5, 0.75])), expected)
    assert conformal.predict_sets(np.array([])).shape == (0, 2)


def test_conformal_metrics_hand_computed():
    y = np.array([0, 1, 0, 1])
    sets = np.array([[True, False], [True, False], [True, True], [False, False]])
    before = sets.copy()
    result = conformal_metrics(y, sets)
    assert result == {
        "n": 4,
        "coverage": 0.5,
        "mean_set_size": 1.0,
        "empty_rate": 0.25,
        "singleton_rate": 0.5,
        "doubleton_rate": 0.25,
        "n_singletons": 2,
        "singleton_error": 0.5,
    }
    np.testing.assert_array_equal(sets, before)


@pytest.mark.parametrize("value", [False, True])
def test_conformal_metrics_no_singletons_returns_none(value):
    result = conformal_metrics(np.array([0, 1]), np.full((2, 2), value))
    assert result["singleton_error"] is None
    assert result["n_singletons"] == 0
    assert result["empty_rate"] == float(not value)
    assert result["doubleton_rate"] == float(value)
    assert result["coverage"] == float(value)


def test_risk_coverage_sorts_by_max_probability_with_stable_ties():
    y = np.array([0, 0, 1, 1, 0])
    p = np.array([0.125, 0.875, 0.625, 0.375, 0.5])
    # Confidence ties retain row order, so first row is accepted before second.
    rows = risk_coverage(y, p, coverages=(1.0, 0.4, 0.2, 0.3, 0.0))
    assert [row["n_accepted"] for row in rows] == [5, 2, 1, 2, 0]
    assert [row["accepted_fraction"] for row in rows] == [1.0, 0.4, 0.2, 0.4, 0.0]
    assert [row["error_rate"] for row in rows] == [0.6, 0.5, 0.0, 0.5, None]
    assert rows[3]["requested_coverage"] == 0.3


def test_default_risk_coverage_fractions():
    rows = risk_coverage(np.array([0, 1]), np.array([0.25, 0.75]))
    assert [row["requested_coverage"] for row in rows] == [1.0, 0.9, 0.75, 0.5]


@pytest.mark.parametrize("coverage", [-0.1, 1.01, np.nan, np.inf, True, "0.5"])
def test_invalid_risk_coverage_fraction_rejected(coverage):
    with pytest.raises(ValueError, match="coverage"):
        risk_coverage(np.array([0, 1]), np.array([0.25, 0.75]), coverages=(coverage,))


def test_class_and_group_diagnostics_use_positions_include_missing_and_filter_small():
    y = np.array([0, 1, 0, 1, 0, 1])
    sets = np.array([[1, 0], [1, 0], [1, 1], [0, 0], [0, 1], [0, 1]], dtype=bool)
    groups = pd.Series(["a", "a", "small", None, None, "other"], index=[6, 5, 4, 3, 2, 1])
    rows = class_and_group_coverage(y, sets, groups, min_count=2)
    assert [(row["scope"], row["label"]) for row in rows] == [
        ("class", 0),
        ("class", 1),
        ("group", "a"),
        ("group", None),
    ]
    assert [row["n"] for row in rows] == [3, 3, 2, 2]
    assert [row["coverage"] for row in rows] == [2 / 3, 1 / 3, 0.5, 0.0]
    assert class_and_group_coverage(y, sets, groups) == []


@pytest.mark.parametrize("min_count", [0, -1, 0.5, True])
def test_invalid_group_min_count_rejected(min_count):
    with pytest.raises(ValueError, match="min_count"):
        class_and_group_coverage(np.array([0]), np.array([[1, 0]]), pd.Series(["a"]), min_count)


@pytest.mark.parametrize("groups", [["a"], pd.Series(["a", "b"])])
def test_invalid_groups_rejected(groups):
    with pytest.raises(ValueError, match="groups"):
        class_and_group_coverage(np.array([0]), np.array([[1, 0]]), groups)


@pytest.mark.parametrize(
    "y,p",
    [
        ([], []),
        ([0, 1], []),
        ([0], [0.1, 0.9]),
        ([[0, 1]], [0.1, 0.9]),
        ([0, 1], [[0.1], [0.9]]),
        ([0, 2], [0.1, 0.9]),
        ([0, 0.5], [0.1, 0.9]),
        ([0, np.nan], [0.1, 0.9]),
        ([0, 1], [np.nan, 0.9]),
        ([0, 1], [0.1, np.inf]),
        ([0, 1], [-0.01, 0.9]),
        ([0, 1], [0.1, 1.01]),
        ([0, 1], [0.1 + 1j, 0.9]),
    ],
)
def test_invalid_probability_data_rejected_consistently(y, p):
    y, p = np.asarray(y), np.asarray(p)
    for method in CALIBRATORS:
        with pytest.raises(ValueError):
            fit_calibrator(method, y, p)
    for method in ("lac", "aps"):
        with pytest.raises(ValueError):
            fit_conformal(y, p, method=method)
    with pytest.raises(ValueError):
        probability_metrics(y, p)
    with pytest.raises(ValueError):
        risk_coverage(y, p)


@pytest.mark.parametrize("sets", [[True, False], [[0, 1, 0]], [[0, 2]], [[0, np.nan]]])
def test_invalid_prediction_sets_rejected(sets):
    with pytest.raises(ValueError, match="sets"):
        conformal_metrics(np.array([0]), np.asarray(sets))


def test_empty_evaluation_set_is_rejected_not_silently_reported_as_covered():
    with pytest.raises(ValueError, match="nonempty"):
        conformal_metrics(np.array([]), np.empty((0, 2), dtype=bool))
