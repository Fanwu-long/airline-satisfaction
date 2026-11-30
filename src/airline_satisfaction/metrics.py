"""Evaluation metrics used in reports and model selection."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(roc_auc_score(y, p))
    except ValueError:
        return float("nan")


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Quantile-binned ECE (lower is better)."""

    order = np.argsort(p)
    y_sorted = y[order]
    p_sorted = p[order]
    bins = np.array_split(np.arange(len(p)), n_bins)
    ece = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        confidence = float(p_sorted[idx].mean())
        accuracy = float(y_sorted[idx].mean())
        ece += (len(idx) / len(p)) * abs(confidence - accuracy)
    return float(ece)


def ks_statistic(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def bootstrap_auc_ci(
    y: np.ndarray,
    p: np.ndarray,
    n_boot: int = 100,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    if n_boot <= 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot, dtype=float)
    n = len(y)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        scores[i] = safe_auc(y[idx], p[idx])
    lo, hi = np.nanpercentile(scores, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def lift_at_fraction(y: np.ndarray, p: np.ndarray, fraction: float = 0.1) -> float:
    """Lift of the top `fraction` scored passengers versus the base rate."""

    n = max(1, int(round(len(p) * fraction)))
    order = np.argsort(p)[::-1][:n]
    base = float(np.mean(y))
    if base == 0:
        return float("nan")
    return float(np.mean(y[order]) / base)


def summary(
    y: np.ndarray,
    p: np.ndarray,
    n_boot: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Return a serialisable metric dictionary."""

    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    lo, hi = bootstrap_auc_ci(y, p, n_boot=n_boot, seed=seed)
    precision, recall, _ = precision_recall_curve(y, p)
    return {
        "auc": safe_auc(y, p),
        "auc_ci95": [lo, hi],
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "ks": ks_statistic(y, p),
        "lift_top10pct": lift_at_fraction(y, p, 0.10),
        "precision_at_recall_80": float(np.interp(0.80, recall[::-1], precision[::-1])),
        "mean_prediction": float(p.mean()),
        "positive_rate": float(y.mean()),
        "n": int(len(y)),
    }
