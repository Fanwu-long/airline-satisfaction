from __future__ import annotations

import numpy as np

from airline_satisfaction.metrics import (
    bootstrap_auc_ci,
    expected_calibration_error,
    ks_statistic,
    lift_at_fraction,
    summary,
)


def test_perfect_predictions():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.01, 0.02, 0.98, 0.99])
    report = summary(y, p, n_boot=5)
    assert report["auc"] == 1.0
    assert report["log_loss"] < 0.05
    assert ks_statistic(y, p) == 1.0


def test_calibration_error_small_for_calibrated():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20_000)
    y = rng.binomial(1, p)
    assert expected_calibration_error(y, p, n_bins=10) < 0.02


def test_lift_and_bootstrap():
    y = np.array([0] * 90 + [1] * 10)
    p = np.linspace(0, 1, 100)
    assert lift_at_fraction(y, p, 0.1) > 1
    lo, hi = bootstrap_auc_ci(y, p, n_boot=10)
    assert lo <= hi
