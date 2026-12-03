"""Train-only shared inputs and auditable selective-prediction diagnostics.

Probabilities are P(y=1), where 1 means neutral or dissatisfied; predictions
use p >= 0.5. All arrays align by row position, not by pandas index. Quality
gates use raw, pre-imputation ratings. These rules and synthetic MCAR masks
are not an out-of-distribution detector or a selective-risk guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd

from airline_satisfaction.research.data import CATEGORICAL, FEATURES, RATINGS

__all__ = [
    "SharedPreprocessor",
    "decision_masks",
    "fit_confidence_threshold",
    "matched_confidence_diagnostic",
    "policy_metrics",
    "quality_mask",
    "training_views",
]

_NUMERIC = tuple(column for column in FEATURES if column not in CATEGORICAL)
_DIGITAL_RATINGS = ("Inflight wifi service", "Ease of Online booking", "Online boarding")
_REVIEW_COSTS = (0.01, 0.05, 0.20, 0.50)


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("frame column names must be unique")
    # A fixed allowlist prevents ids, labels, hashes, and other extras entering models.
    return frame.reindex(columns=FEATURES).copy()


def _numeric(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    result = {}
    for column in columns:
        series = pd.to_numeric(frame[column], errors="coerce")
        if np.iscomplexobj(series):
            raise ValueError(f"{column} must contain real numeric values")
        values = series.to_numpy(dtype=np.float64, na_value=np.nan)
        result[column] = np.where(np.isfinite(values), values, np.nan)
    return pd.DataFrame(result, index=frame.index)


def _rating_missing(frame: pd.DataFrame) -> pd.DataFrame:
    return _numeric(frame, tuple(RATINGS)).isna()


def _probabilities(p: np.ndarray, *, allow_empty: bool = False) -> np.ndarray:
    if np.iscomplexobj(p):
        raise ValueError("p must contain real probabilities in [0, 1]")
    try:
        values = np.asarray(p, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("p must contain finite probabilities in [0, 1]") from exc
    if values.ndim != 1:
        raise ValueError("p must be a one-dimensional array of P(y=1)")
    if not allow_empty and values.size == 0:
        raise ValueError("p must not be empty")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("p must contain finite probabilities in [0, 1]")
    return values.copy()


def _labels(y: np.ndarray) -> np.ndarray:
    values = np.asarray(y)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("y must be a nonempty one-dimensional array")
    try:
        valid = not np.iscomplexobj(values) and np.isin(values, [0, 1]).all()
    except (TypeError, ValueError) as exc:
        raise ValueError("y must contain only binary labels 0 and 1") from exc
    if not valid:
        raise ValueError("y must contain only binary labels 0 and 1")
    return values.astype(np.int64, copy=True)


def _unit_interval(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number in [0, 1]")
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def _nonnegative_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


@dataclass
class SharedPreprocessor:
    """Training medians shared across models; no category vocabulary is learned.

    Numeric NaN, infinity, and unparseable values are treated as missing; zero
    remains observed. Missing/absent numeric columns use the training median,
    or 0 for a wholly missing training column. Missing categories become
    '<missing>'; all categories remain object strings, including unseen ones.
    """

    numeric_medians: dict[str, float]

    @classmethod
    def fit(cls, train: pd.DataFrame) -> SharedPreprocessor:
        """Fit exclusively on the supplied nonempty training rows, before augmentation."""
        aligned = _features(train)
        if len(aligned) == 0:
            raise ValueError("train must contain at least one row")
        numeric = _numeric(aligned, _NUMERIC)
        medians = {}
        for column in _NUMERIC:
            observed = numeric[column].dropna()
            medians[column] = float(observed.median()) if len(observed) else 0.0
        return cls(numeric_medians=medians)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return FEATURES then 14 float missing indicators; never refit or mutate input.

        Missing indicators describe the raw input, before median imputation;
        absent rating columns and non-finite ratings also have indicator 1.
        Extra columns, including target/id and supplied indicators, are ignored.
        An empty transform is allowed, and the input index is preserved.
        """
        aligned = _features(frame)
        numeric = _numeric(aligned, _NUMERIC)
        result = {}
        for column in FEATURES:
            if column in CATEGORICAL:
                result[column] = aligned[column].astype("string").fillna("<missing>").astype(object)
            else:
                result[column] = numeric[column].fillna(self.numeric_medians[column])
        for column in RATINGS:
            result[f"missing__{column}"] = numeric[column].isna().astype(np.float64)
        return pd.DataFrame(result, index=frame.index)


def training_views(
    train: pd.DataFrame,
    y: np.ndarray,
    *,
    augmented: bool,
    mask_rate: float = 0.15,
    seed: int = 20261204,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, object]]:
    """Return a raw 2*n-row feature frame, duplicated labels, and mask metadata.

    Rows are [clean, clean] for plain training, or [clean, masked] for augmented
    training. No imputation/encoding occurs. Only rating cells in the second
    view can change. MCAR draws are Bernoulli(mask_rate), not an exact quota.
    The independent mask seed must be kept identical for both models and all
    model seeds; the default never uses the global/model RNG. Row order matters.

    actual_added_missing_fraction is newly missing cells / (base_rows * 14)
    in the second view, excluding cells already missing/non-finite/unparseable.
    Both variants have view_count=2. Labels and rows align by position; inputs
    are unchanged, extra columns are dropped, absent features stay missing.
    """
    clean = _features(train)
    labels = _labels(y)
    if len(labels) != len(clean):
        raise ValueError("train and y must have the same length")
    if not isinstance(augmented, (bool, np.bool_)):
        raise ValueError("augmented must be boolean")
    rate = _unit_interval(mask_rate, "mask_rate")
    mask_seed = _nonnegative_integer(seed, "seed")
    second = clean.copy()
    added_count = 0
    if augmented:
        mask = np.random.default_rng(mask_seed).random((len(clean), len(RATINGS))) < rate
        added_count = int(np.count_nonzero(mask & ~_rating_missing(clean).to_numpy()))
        second[RATINGS] = second[RATINGS].mask(mask)
    meta = {
        "augmented": bool(augmented),
        "mask_rate": rate,
        "mask_seed": mask_seed,
        "view_count": 2,
        "base_rows": len(clean),
        "added_missing_count": added_count,
        "actual_added_missing_fraction": added_count / (len(clean) * len(RATINGS)),
    }
    return (
        pd.concat([clean, second], ignore_index=True),
        np.concatenate([labels, labels]),
        meta,
    )


def quality_mask(frame: pd.DataFrame, *, max_missing_ratings: int = 2) -> np.ndarray:
    """Accept raw rows with <= the missing-rating limit and some digital rating.

    Absent columns, NaN, non-finite and unparseable ratings count as missing;
    zero does not. Digital ratings are wifi, ease of online booking, and online
    boarding. Their all-missing veto is redundant at the default limit of 2,
    but explicit for auditability and remains active if the limit is raised.
    This questionnaire-completeness rule makes no general OOD-detection claim.
    """
    limit = _nonnegative_integer(max_missing_ratings, "max_missing_ratings")
    missing = _rating_missing(_features(frame))
    enough_ratings = missing.sum(axis=1).to_numpy() <= limit
    digital_outage = missing[list(_DIGITAL_RATINGS)].all(axis=1).to_numpy()
    return np.asarray(enough_ratings & ~digital_outage, dtype=np.bool_)


def fit_confidence_threshold(p_tune: np.ndarray, nominal_coverage: float = 0.9) -> float:
    """Fit a label-free threshold on tune probabilities, never on test rows.

    Return quantile(max(p, 1-p), 1-coverage, method='lower'). Accept equality
    at application time. Ties and shift mean coverage is not guaranteed; even
    nominal_coverage=0 yields the maximum confidence, not a reject-all policy.
    Tune probabilities must be nonempty; coverage endpoints 0 and 1 are valid.
    """
    probabilities = _probabilities(p_tune)
    coverage = _unit_interval(nominal_coverage, "nominal_coverage")
    confidence = np.maximum(probabilities, 1 - probabilities)
    return float(np.quantile(confidence, 1 - coverage, method="lower"))


def decision_masks(
    frame: pd.DataFrame,
    p: np.ndarray,
    threshold: float,
    max_missing_ratings: int = 2,
) -> dict[str, np.ndarray]:
    """Apply a frozen threshold and raw-data quality gate without labels or refitting.

    p must be a finite 1-D vector in [0, 1], with one probability per row.
    Threshold is in [0, 1]; confidence equality is accepted. Empty batches
    return four empty boolean vectors. Pass raw, not imputed, features.
    """
    probabilities = _probabilities(p, allow_empty=True)
    cutoff = _unit_interval(threshold, "threshold")
    quality = quality_mask(frame, max_missing_ratings=max_missing_ratings)
    if len(probabilities) != len(quality):
        raise ValueError("frame and p must have the same length")
    confident = np.maximum(probabilities, 1 - probabilities) >= cutoff
    return {
        "force_all": np.ones(len(probabilities), dtype=np.bool_),
        "confidence_only": confident,
        "quality_only": quality,
        "quality_and_confidence": quality & confident,
    }


def policy_metrics(
    y: np.ndarray,
    p: np.ndarray,
    accepted: np.ndarray,
    review_costs: tuple[float, ...] = _REVIEW_COSTS,
) -> dict[str, object]:
    """Score an accept/review policy, assuming perfect review of every rejected row.

    Accepted classification errors cost 1; review costs are finite nonnegative
    amounts in the same units. cost_per_record = accepted_errors / n +
    review_cost * review_fraction. This optimistic perfect-review assumption
    excludes reviewer mistakes, delays, and capacity constraints.

    accepted_error is conditional on acceptance (None if none accepted);
    accepted_errors_per_all and missed_non_satisfied_fraction_all divide by n.
    The latter counts accepted false negatives only (y=1, prediction=0).
    A uniform random subset of the same size has expected accepted error rate
    full_error and expected cost coverage*full_error + cost*review_fraction.
    The full_error reference is reported even for zero acceptance, without
    asserting a defined conditional error for that empty subset.

    Nonempty binary y, finite 1-D p in [0, 1], and a boolean acceptance vector
    must have identical lengths; alignment is positional. Cost keys use str(cost).
    """
    labels, probabilities = _labels(y), _probabilities(p)
    membership = np.asarray(accepted)
    if membership.ndim != 1 or membership.dtype.kind != "b":
        raise ValueError("accepted must be a one-dimensional boolean array")
    if len(labels) != len(probabilities) or len(labels) != len(membership):
        raise ValueError("y, p, and accepted must have the same length")
    costs = {}
    for cost in review_costs:
        if isinstance(cost, (bool, np.bool_)) or not isinstance(cost, Real):
            raise ValueError("review_costs must contain finite nonnegative real numbers")
        amount = float(cost)
        if not np.isfinite(amount) or amount < 0:
            raise ValueError("review_costs must contain finite nonnegative real numbers")
        costs[str(cost)] = amount
    n = len(labels)
    prediction = probabilities >= 0.5
    errors = prediction != labels
    accepted_count = int(membership.sum())
    accepted_errors = int(np.count_nonzero(membership & errors))
    coverage = accepted_count / n
    review_fraction = 1 - coverage
    accepted_errors_per_all = accepted_errors / n
    full_error = float(errors.mean())
    return {
        "n": n,
        "accepted_count": accepted_count,
        "coverage": coverage,
        "review_fraction": review_fraction,
        "accepted_error": accepted_errors / accepted_count if accepted_count else None,
        "accepted_errors_per_all": accepted_errors_per_all,
        "missed_non_satisfied_accepted_count": int(
            np.count_nonzero(membership & (labels == 1) & ~prediction)
        ),
        "false_positive_accepted_count": int(
            np.count_nonzero(membership & (labels == 0) & prediction)
        ),
        "missed_non_satisfied_fraction_all": float(
            np.count_nonzero(membership & (labels == 1) & ~prediction) / n
        ),
        "cost_per_record": {
            key: accepted_errors_per_all + cost * review_fraction for key, cost in costs.items()
        },
        "random_at_matched_coverage_expected_error": full_error,
        "random_at_matched_coverage_expected_cost": {
            key: coverage * full_error + cost * review_fraction for key, cost in costs.items()
        },
    }


def matched_confidence_diagnostic(
    y: np.ndarray,
    p: np.ndarray,
    accepted_count: int,
    *,
    review_costs: tuple[float, ...] = _REVIEW_COSTS,
) -> dict[str, object]:
    """Test-only top-confidence comparison at exactly k accepted rows.

    Return policy_metrics fields plus diagnostic_only=True. This uses the
    evaluation/test confidence ranking and MUST NOT be used as a production
    threshold or a tune-fit policy. Confidence ties break by original row
    position (stable sorting), never by labels. k=0 and k=n are valid; the
    evaluation sample itself must be nonempty. No threshold is returned.
    """
    probabilities = _probabilities(p)
    count = _nonnegative_integer(accepted_count, "accepted_count")
    if count > len(probabilities):
        raise ValueError("accepted_count must not exceed the number of rows")
    confidence = np.maximum(probabilities, 1 - probabilities)
    order = np.argsort(-confidence, kind="stable")
    accepted = np.zeros(len(probabilities), dtype=np.bool_)
    accepted[order[:count]] = True
    return {
        **policy_metrics(y, probabilities, accepted, review_costs=review_costs),
        "diagnostic_only": True,
    }
