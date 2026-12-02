"""Binary probability calibration and split-conformal reliability diagnostics.

Throughout this module ``p`` means P(y=1), where 1 denotes *not satisfied*
(neutral or dissatisfied) and 0 denotes satisfied. Prediction-set columns are
ordered [0, 1]. Fit the predictor on training data, probability calibration on
a separate probability-calibration split, and conformal scores on another
held-out split. These array-only APIs cannot verify split provenance.

Split-conformal coverage is marginal under exchangeability of the conformal
calibration and evaluation examples, with the predictor/calibrator held fixed.
Class/group coverage and confidence-based risk/coverage are diagnostics, not
conditional-coverage or selective-risk guarantees.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from numbers import Integral, Real

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

__all__ = [
    "ConformalPredictor",
    "ProbabilityCalibrator",
    "class_and_group_coverage",
    "conformal_metrics",
    "fit_calibrator",
    "fit_conformal",
    "probability_metrics",
    "risk_coverage",
]

_PROBABILITY_EPS = 1e-12
_LOG_TEMPERATURE_BOUNDS = (-5.0, 5.0)


def _probabilities(p: np.ndarray, *, allow_empty: bool = False) -> np.ndarray:
    if np.iscomplexobj(p):
        raise ValueError("p must contain real probabilities in [0, 1]")
    values = np.asarray(p, dtype=float)
    if values.ndim != 1:
        raise ValueError("p must be a one-dimensional array of P(y=1)")
    if not allow_empty and values.size == 0:
        raise ValueError("p must not be empty")
    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("p must contain finite probabilities in [0, 1]")
    return values.copy()


def _labels(y: np.ndarray) -> np.ndarray:
    values = np.asarray(y)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("y must be a nonempty one-dimensional array")
    if np.iscomplexobj(values) or not np.all(np.isin(values, [0, 1])):
        raise ValueError("y must contain only binary labels 0 and 1")
    return values.astype(np.int64, copy=True)


def _label_probabilities(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels, probabilities = _labels(y), _probabilities(p)
    if len(labels) != len(probabilities):
        raise ValueError("y and p must have the same length")
    return labels, probabilities


def _clipped(p: np.ndarray) -> np.ndarray:
    return np.clip(p, _PROBABILITY_EPS, 1.0 - _PROBABILITY_EPS)


def _unit_interval(value: float, name: str, *, open_interval: bool) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    valid = 0 < value < 1 if open_interval else 0 <= value <= 1
    if not np.isfinite(value) or not valid:
        bounds = "(0, 1)" if open_interval else "[0, 1]"
        raise ValueError(f"{name} must be in {bounds}")
    return value


@dataclass(frozen=True)
class ProbabilityCalibrator:
    """A fitted, label-free transform; ``temperature`` is set only for that method."""

    method: str
    n_calibration: int
    temperature: float | None = None
    _estimator: LogisticRegression | IsotonicRegression | None = field(default=None, repr=False)

    @property
    def metadata(self) -> dict[str, object]:
        result: dict[str, object] = {
            "method": self.method,
            "n_calibration": self.n_calibration,
            "positive_label": 1,
            "logit_clip_epsilon": _PROBABILITY_EPS,
        }
        if self.temperature is not None:
            result["temperature"] = self.temperature
            result["log_temperature_bounds"] = list(_LOG_TEMPERATURE_BOUNDS)
        return result

    def transform(self, p: np.ndarray) -> np.ndarray:
        """Transform probabilities without fitting or accessing evaluation labels.

        Identity preserves endpoints; logit methods clip inputs to [1e-12,
        1-1e-12]. All methods accept an empty prediction batch.
        """
        probabilities = _probabilities(p, allow_empty=True)
        if probabilities.size == 0 or self.method == "identity":
            return probabilities
        if self.method == "temperature":
            return expit(logit(_clipped(probabilities)) / self.temperature)
        if self.method == "sigmoid":
            return self._estimator.predict_proba(logit(_clipped(probabilities))[:, None])[:, 1]
        return np.asarray(self._estimator.predict(probabilities), dtype=float)


def fit_calibrator(method: str, y: np.ndarray, p: np.ndarray) -> ProbabilityCalibrator:
    """Fit exclusively on the supplied probability-calibration labels/probabilities.

    Methods: ``identity``, ``temperature``, ``sigmoid``, ``isotonic``. Temperature
    minimizes binary NLL over log(T) in [-5, 5] with scipy.minimize_scalar;
    T > 0 preserves ordering apart from clipping/floating-point saturation.
    Sigmoid uses LogisticRegression (L2, C=1) on clipped probability logits and
    requires both classes. Isotonic uses out_of_bounds="clip" on raw p.
    Invalid/out-of-range probabilities are rejected, not silently repaired.
    """
    if method not in ("identity", "temperature", "sigmoid", "isotonic"):
        raise ValueError("method must be identity, temperature, sigmoid, or isotonic")
    labels, probabilities = _label_probabilities(y, p)
    n = len(labels)
    if method == "identity":
        return ProbabilityCalibrator(method, n)
    if method == "temperature":
        logits = logit(_clipped(probabilities))

        def objective(log_temperature: float) -> float:
            signed_logits = (1 - 2 * labels) * logits / np.exp(log_temperature)
            return float(np.mean(np.logaddexp(0.0, signed_logits)))

        result = minimize_scalar(
            objective,
            bounds=_LOG_TEMPERATURE_BOUNDS,
            method="bounded",
            options={"xatol": 1e-8},
        )
        if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x):
            raise RuntimeError("temperature optimization failed")
        # Retain T=1 if numerical optimizer error would worsen the calibration NLL.
        log_temperature = float(result.x) if result.fun <= objective(0.0) else 0.0
        return ProbabilityCalibrator(method, n, temperature=float(np.exp(log_temperature)))
    if method == "sigmoid":
        if np.unique(labels).size != 2:
            raise ValueError("sigmoid calibration requires both classes in y")
        estimator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=0)
        estimator.fit(logit(_clipped(probabilities))[:, None], labels)
    else:
        estimator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        estimator.fit(probabilities, labels)
    return ProbabilityCalibrator(method, n, _estimator=estimator)


def probability_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | None]:
    """Report metrics for positive label 1 (not satisfied).

    ECE uses 15 equal-width bins of P(y=1), left-inclusive and right-exclusive
    except the last bin includes 1. Accuracy predicts 1 at p >= 0.5. Only log
    loss clips endpoints; AUC, AP, Brier and ECE use the original probabilities.
    ROC AUC is None for a single-class y; AP is 0 if there are no positives.
    Empty evaluation arrays are rejected.
    """
    labels, probabilities = _label_probabilities(y, p)
    bin_ids = np.minimum((probabilities * 15).astype(int), 14)
    predicted_sum = np.bincount(bin_ids, weights=probabilities, minlength=15)
    observed_sum = np.bincount(bin_ids, weights=labels, minlength=15)
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities))
        if np.unique(labels).size == 2
        else None,
        "average_precision": (
            float(average_precision_score(labels, probabilities)) if np.any(labels) else 0.0
        ),
        "log_loss": float(log_loss(labels, _clipped(probabilities), labels=[0, 1])),
        "brier": float(brier_score_loss(labels, probabilities)),
        "ece_15": float(np.abs(predicted_sum - observed_sum).sum() / len(labels)),
        "accuracy_at_0_5": float(np.mean((probabilities >= 0.5) == labels)),
    }


def _candidate_scores(p: np.ndarray, method: str) -> np.ndarray:
    probabilities = np.column_stack((1.0 - p, p))
    if method == "lac":
        return 1.0 - probabilities
    # Inclusive cumulative probability in decreasing order, through the entire
    # tied block. Equivalently, sum all masses >= the candidate class mass.
    # In particular p=0.5 gives score 1 for BOTH labels, never an arbitrary order.
    candidate = probabilities[:, :, None]
    other = probabilities[:, None, :]
    return np.where(other >= candidate, other, 0.0).sum(axis=2)


@dataclass(frozen=True)
class ConformalPredictor:
    """Frozen split-conformal score threshold; columns of sets are [0, 1]."""

    method: str
    alpha: float
    quantile: float
    n_calibration: int
    rank: int

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "method": self.method,
            "alpha": self.alpha,
            "quantile": self.quantile,
            "n_calibration": self.n_calibration,
            "rank": self.rank,
            "positive_label": 1,
            "tie_rule": "inclusive score <= quantile; APS includes the entire tied block",
        }

    def predict_sets(self, p: np.ndarray) -> np.ndarray:
        """Return a boolean (n, 2) array, including all scores equal to the cutoff.

        Empty and doubleton sets are valid outputs. Nonrandom inclusive APS can
        be quite conservative in binary problems, often yielding q=1. No
        label or randomization is used at prediction time.
        """
        return _candidate_scores(_probabilities(p, allow_empty=True), self.method) <= self.quantile


def fit_conformal(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    *,
    alpha: float = 0.1,
    method: str = "lac",
) -> ConformalPredictor:
    """Fit a split-conformal threshold on held-out conformal calibration data.

    LAC score = 1-P(true class). APS score = inclusive sorted cumulative
    probability, treating a tied probability block together, without randomness.
    The threshold is the ceil((n+1)*(1-alpha))-th smallest calibration score;
    if that 1-based rank exceeds n, q=inf and every label is included. This is
    an order statistic, not an interpolated numpy.quantile.
    """
    alpha = _unit_interval(alpha, "alpha", open_interval=True)
    if method not in ("lac", "aps"):
        raise ValueError("method must be lac or aps")
    labels, probabilities = _label_probabilities(y_cal, p_cal)
    n = len(labels)
    rank = ceil((n + 1) * (1.0 - alpha))
    scores = _candidate_scores(probabilities, method)[np.arange(n), labels]
    quantile = float(np.partition(scores, rank - 1)[rank - 1]) if rank <= n else float("inf")
    return ConformalPredictor(method, alpha, quantile, n, rank)


def _label_sets(y: np.ndarray, sets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = _labels(y)
    values = np.asarray(sets)
    if values.shape != (len(labels), 2):
        raise ValueError("sets must have shape (len(y), 2), with columns [0, 1]")
    if not np.all(np.isin(values, [0, 1])):
        raise ValueError("sets must contain only boolean or 0/1 membership values")
    return labels, values.astype(bool, copy=True)


def conformal_metrics(y: np.ndarray, sets: np.ndarray) -> dict[str, float | int | None]:
    """Evaluate set coverage and size; singleton_error is None without singletons."""
    labels, memberships = _label_sets(y, sets)
    covered = memberships[np.arange(len(labels)), labels]
    sizes = memberships.sum(axis=1)
    singletons = sizes == 1
    return {
        "n": len(labels),
        "coverage": float(np.mean(covered)),
        "mean_set_size": float(np.mean(sizes)),
        "empty_rate": float(np.mean(sizes == 0)),
        "singleton_rate": float(np.mean(singletons)),
        "doubleton_rate": float(np.mean(sizes == 2)),
        "n_singletons": int(np.sum(singletons)),
        "singleton_error": float(np.mean(~covered[singletons])) if np.any(singletons) else None,
    }


def risk_coverage(
    y: np.ndarray,
    p: np.ndarray,
    coverages: tuple[float, ...] = (1.0, 0.9, 0.75, 0.5),
) -> list[dict[str, float | int | None]]:
    """Empirical error after retaining the most confident examples; diagnostic only.

    Confidence is max(p,1-p). For requested fraction c, accept ceil(c*n)
    examples, using original input order to break exact confidence ties.
    Predicted labels are p >= 0.5. A zero requested fraction gives zero accepted
    and error_rate=None. This is NOT a conditional or selective-risk guarantee.
    """
    labels, probabilities = _label_probabilities(y, p)
    order = np.argsort(-np.maximum(probabilities, 1.0 - probabilities), kind="stable")
    errors = (probabilities >= 0.5) != labels
    rows: list[dict[str, float | int | None]] = []
    for coverage in coverages:
        coverage = _unit_interval(coverage, "coverage", open_interval=False)
        n_accepted = ceil(coverage * len(labels))
        rows.append(
            {
                "requested_coverage": coverage,
                "accepted_fraction": n_accepted / len(labels),
                "n_accepted": n_accepted,
                "error_rate": float(errors[order[:n_accepted]].mean()) if n_accepted else None,
            }
        )
    return rows


def class_and_group_coverage(
    y: np.ndarray, sets: np.ndarray, groups: pd.Series, min_count: int = 30
) -> list[dict[str, object]]:
    """Return diagnostic rows for classes and observed groups with n >= min_count.

    Each row has scope ("class" or "group"), label, and all conformal_metrics
    fields. Small strata are omitted, not interpreted as attaining coverage.
    Missing group values form one group with label=None. Groups align with y
    by row position (the pandas index is ignored). No conditional guarantee or
    class-by-group intersection guarantee is asserted.
    """
    labels, memberships = _label_sets(y, sets)
    if (
        isinstance(min_count, (bool, np.bool_))
        or not isinstance(min_count, Integral)
        or min_count < 1
    ):
        raise ValueError("min_count must be a positive integer")
    if not isinstance(groups, pd.Series) or len(groups) != len(labels):
        raise ValueError("groups must be a pandas Series with the same length as y")
    rows: list[dict[str, object]] = []

    def append(scope: str, label: object, mask: np.ndarray) -> None:
        if int(mask.sum()) >= min_count:
            rows.append(
                {
                    "scope": scope,
                    "label": label,
                    **conformal_metrics(labels[mask], memberships[mask]),
                }
            )

    for label in (0, 1):
        append("class", label, labels == label)
    codes, values = pd.factorize(groups, sort=False, use_na_sentinel=False)
    for code, value in enumerate(values):
        label = None if pd.isna(value) else value.item() if isinstance(value, np.generic) else value
        append("group", label, codes == code)
    return rows
