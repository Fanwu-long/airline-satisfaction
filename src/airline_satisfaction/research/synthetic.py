"""Known-mechanism, fictional survey experiments; never real respondent data.

No source data, fitted model, LLM labels, or network access is used. All numeric
choices below are hand-specified assumptions, not estimates about passengers.
Only data.FEATURES may be used as model inputs; true_probability is a simulation
oracle for audits, conditional on the sampled satisfaction noise.

Generation order is covariates -> complete ordinal ratings -> noisy latent
satisfaction -> Bernoulli target -> rating-only missingness. Independent RNG
streams keep the complete data and labels identical across missingness settings.
"""

from __future__ import annotations

import argparse
import copy
import json
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CATEGORICAL, FEATURES, RATINGS

GENERATOR_VERSION = "synthetic-mechanistic-v1"
TARGET = "target_non_satisfied"
AUDIT_COLUMNS = ["true_probability", "synthetic_id", "origin", "is_synthetic"]
ORDINAL_THRESHOLDS = [-1.0, -0.3, 0.35, 1.1]
NOT_APPLICABLE_PROBABILITIES = [
    0.06,
    0.02,
    0.04,
    0.02,
    0.08,
    0.03,
    0.02,
    0.07,
    0.02,
    0.02,
    0.01,
    0.01,
    0.02,
    0.01,
]
DIGITAL_RATINGS = ["Inflight wifi service", "Ease of Online booking", "Online boarding"]
MAR_PREDICTORS = [
    "Age",
    "Customer Type",
    "Type of Travel",
    "Flight Distance",
    "Departure Delay in Minutes",
    "Arrival Delay in Minutes",
]
REGIMES = {
    "reference": {
        "female_probability": 0.50,
        "loyal_probability": 0.72,
        "business_travel_probability": 0.62,
        "class_probabilities": [0.50, 0.13, 0.37],  # Eco, Eco Plus, Business
        "departure_delay_probability": 0.28,
        "departure_delay_scale_minutes": 28.0,
        "service_offsets": [
            0.0,
            0.1,
            0.15,
            0.0,
            -0.05,
            0.15,
            0.0,
            0.05,
            0.15,
            0.0,
            0.1,
            0.0,
            0.15,
            0.1,
        ],
        "service_loadings": [
            0.75,
            0.55,
            0.75,
            0.45,
            0.8,
            0.85,
            0.9,
            0.9,
            0.85,
            0.85,
            0.7,
            0.65,
            0.9,
            0.85,
        ],
        "digital_loading": 0.45,
        "label_weights": [1.2, 0.6, 0.8, 0.5, 0.8, 1.4, 1.3, 1.1, 1.1, 1.1, 0.7, 0.8, 1.0, 1.0],
        "label_intercept": 0.25,
        "label_service_coefficient": 2.6,
        "label_loyal_coefficient": 0.25,
        "label_premium_coefficient": 0.15,
        "label_delay_coefficient": 0.4,
        "label_distance_coefficient": 0.1,
        "label_noise_sd": 0.45,
        "label_temperature": 0.85,
    },
    "shifted": {
        "female_probability": 0.55,
        "loyal_probability": 0.45,
        "business_travel_probability": 0.35,
        "class_probabilities": [0.70, 0.17, 0.13],
        "departure_delay_probability": 0.42,
        "departure_delay_scale_minutes": 42.0,
        "service_offsets": [
            0.3,
            -0.15,
            0.4,
            0.0,
            -0.25,
            0.45,
            -0.3,
            -0.15,
            -0.2,
            -0.25,
            0.05,
            0.05,
            -0.15,
            -0.15,
        ],
        "service_loadings": [
            0.35,
            0.55,
            0.4,
            0.45,
            0.9,
            0.4,
            1.05,
            0.75,
            1.0,
            0.95,
            0.8,
            0.75,
            1.0,
            0.9,
        ],
        "digital_loading": 0.75,
        "label_weights": [0.5, 0.9, 0.5, 0.5, 1.0, 0.7, 1.8, 1.0, 1.5, 1.5, 1.0, 0.8, 1.3, 1.2],
        "label_intercept": -0.2,
        "label_service_coefficient": 2.4,
        "label_loyal_coefficient": 0.15,
        "label_premium_coefficient": 0.1,
        "label_delay_coefficient": 0.7,
        "label_distance_coefficient": 0.18,
        "label_noise_sd": 0.45,
        "label_temperature": 1.0,
    },
}
LABEL_FORMULA = (
    "A_j = 1[rating_j > 0]; centered_j = (rating_j - 3)/2 for applicable ratings; "
    "service = sum_j(w_j * A_j * centered_j)/sum_j(w_j * A_j), or 0 if none applicable. "
    "L = 1[Customer Type = Loyal Customer]; B = 1[Class = Business]; "
    "D = min(Arrival Delay in Minutes/60, 5); F = max(log(Flight Distance/1500), 0). "
    "epsilon ~ Normal(0, label_noise_sd^2), independently of feature generation. "
    "latent_satisfaction = label_intercept + label_service_coefficient*service "
    "+ label_loyal_coefficient*L + label_premium_coefficient*B "
    "- label_delay_coefficient*D - label_distance_coefficient*F + epsilon. "
    "true_probability = sigmoid(-latent_satisfaction/label_temperature); "
    "target_non_satisfied ~ Bernoulli(true_probability), using an independent uniform draw."
)
MAR_FORMULA = (
    "score_i = 0.45*(Age-45)/20 + 0.45*1[Type of Travel = Personal Travel] "
    "+ 0.35*1[Customer Type = disloyal Customer] + 0.30*log(Flight Distance/1000) "
    "+ 0.40*min(Arrival Delay in Minutes/60, 5) "
    "+ 0.20*min(Departure Delay in Minutes/60, 5); identical score for each rating in row i"
)
MNAR_FORMULA = (
    "score_ij = 1.6*(3-complete_rating_ij)/2 for complete_rating_ij in 1..5; "
    "score_ij = 0 for not-applicable value 0. Lower applicable scores are more likely missing."
)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -values))


def _complete_features(n: int, rng: np.random.Generator, parameters: dict) -> pd.DataFrame:
    female = rng.random(n) < parameters["female_probability"]
    loyal = rng.random(n) < parameters["loyal_probability"]
    business = rng.random(n) < parameters["business_travel_probability"]
    travel_class = rng.choice(
        ["Eco", "Eco Plus", "Business"], size=n, p=parameters["class_probabilities"]
    )
    premium = travel_class == "Business"
    age = np.clip(np.rint(rng.normal(42 + 6 * business - 3 * ~loyal, 16, n)), 18, 85).astype(int)
    distance = np.clip(
        np.rint(rng.lognormal(np.log(850) + 0.3 * business, 0.65, n)), 80, 6500
    ).astype(int)
    delayed = rng.random(n) < parameters["departure_delay_probability"]
    departure = np.clip(
        np.rint(delayed * rng.exponential(parameters["departure_delay_scale_minutes"], n)), 0, 360
    ).astype(int)
    arrival = np.clip(
        np.rint(departure + rng.normal(-3, 9, n) + (rng.random(n) < 0.05) * rng.exponential(18, n)),
        0,
        420,
    ).astype(int)
    delay_hours = np.minimum(arrival / 60, 5)
    quality = rng.normal(0, 1, n) + 0.25 * loyal + 0.2 * premium - 0.18 * delay_hours
    digital = rng.normal(0, 1, n) - 0.12 * (age - 45) / 20
    digital_loadings = parameters["digital_loading"] * np.isin(RATINGS, DIGITAL_RATINGS)
    latent_services = (
        np.asarray(parameters["service_offsets"])[None, :]
        + quality[:, None] * np.asarray(parameters["service_loadings"])[None, :]
        + digital[:, None] * digital_loadings[None, :]
        + rng.normal(0, 0.85, (n, len(RATINGS)))
    )
    ratings = (np.searchsorted(ORDINAL_THRESHOLDS, latent_services, side="right") + 1).astype(float)
    not_applicable = rng.random(ratings.shape) < np.asarray(NOT_APPLICABLE_PROBABILITIES)
    ratings[not_applicable] = 0.0
    values = {
        "Age": age,
        "Flight Distance": distance,
        **{name: ratings[:, index] for index, name in enumerate(RATINGS)},
        "Departure Delay in Minutes": departure,
        "Arrival Delay in Minutes": arrival,
        "Gender": np.where(female, "Female", "Male"),
        "Customer Type": np.where(loyal, "Loyal Customer", "disloyal Customer"),
        "Type of Travel": np.where(business, "Business travel", "Personal Travel"),
        "Class": travel_class,
    }
    return pd.DataFrame(values, columns=FEATURES)


def _draw_labels(
    complete: pd.DataFrame, rng: np.random.Generator, parameters: dict
) -> tuple[np.ndarray, np.ndarray]:
    ratings = complete[RATINGS].to_numpy(dtype=float)
    applicable = ratings > 0
    weights = applicable * np.asarray(parameters["label_weights"])[None, :]
    weight_sum = weights.sum(axis=1)
    service = np.divide(
        (weights * (ratings - 3) / 2).sum(axis=1),
        weight_sum,
        out=np.zeros(len(complete)),
        where=weight_sum > 0,
    )
    loyal = (complete["Customer Type"] == "Loyal Customer").to_numpy()
    premium = (complete["Class"] == "Business").to_numpy()
    delay_hours = np.minimum(complete["Arrival Delay in Minutes"].to_numpy() / 60, 5)
    long_flight = np.maximum(np.log(complete["Flight Distance"].to_numpy() / 1500), 0)
    satisfaction = (
        parameters["label_intercept"]
        + parameters["label_service_coefficient"] * service
        + parameters["label_loyal_coefficient"] * loyal
        + parameters["label_premium_coefficient"] * premium
        - parameters["label_delay_coefficient"] * delay_hours
        - parameters["label_distance_coefficient"] * long_flight
        + rng.normal(0, parameters["label_noise_sd"], len(complete))
    )
    probability = _sigmoid(-satisfaction / parameters["label_temperature"])
    target = (rng.random(len(complete)) < probability).astype(np.int8)
    return target, probability


def _mask_ratings(
    complete_features: pd.DataFrame,
    rng: np.random.Generator,
    missingness: str,
    rate: float,
) -> tuple[np.ndarray, dict]:
    """Mask using only allowed pre-label fields, never targets or oracle probabilities."""
    shape = (len(complete_features), len(RATINGS))
    details = {
        "predictors": MAR_PREDICTORS.copy() if missingness == "MAR" else [],
        "score_formula": {"MAR": MAR_FORMULA, "MNAR": MNAR_FORMULA}.get(missingness),
        "uses_target": False,
        "uses_true_probability": False,
        "stage": "after complete features and labels",
        "denominator": "all n * 14 rating cells, including valid not-applicable zeros",
        "intercept": None,
        "expected_rate": 0.0,
        "sampling": "independent Bernoulli mask per cell; calibrated expectation, not fixed count",
    }
    if missingness == "MNAR":
        details["predictors"] = RATINGS.copy()
    if missingness == "none" or rate == 0 or not len(complete_features):
        return np.zeros(shape, dtype=bool), details
    details["expected_rate"] = rate
    if rate == 1:
        return np.ones(shape, dtype=bool), details
    if missingness == "MCAR":
        probability = rate
    else:
        if missingness == "MAR":
            frame = complete_features
            scores = (
                0.45 * (frame["Age"].to_numpy() - 45) / 20
                + 0.45 * (frame["Type of Travel"] == "Personal Travel").to_numpy()
                + 0.35 * (frame["Customer Type"] == "disloyal Customer").to_numpy()
                + 0.30 * np.log(frame["Flight Distance"].to_numpy() / 1000)
                + 0.40 * np.minimum(frame["Arrival Delay in Minutes"].to_numpy() / 60, 5)
                + 0.20 * np.minimum(frame["Departure Delay in Minutes"].to_numpy() / 60, 5)
            )[:, None]
        else:
            ratings = complete_features[RATINGS].to_numpy(dtype=float)
            scores = np.where(ratings > 0, 1.6 * (3 - ratings) / 2, 0.0)
        # A common intercept preserves the mechanism while matching the requested
        # expected rate on this complete simulated cohort (not on its labels).
        lower, upper = -80.0, 80.0
        for _ in range(80):
            intercept = (lower + upper) / 2
            if float(_sigmoid(scores + intercept).mean()) < rate:
                lower = intercept
            else:
                upper = intercept
        details["intercept"] = (lower + upper) / 2
        probability = _sigmoid(scores + details["intercept"])
        details["expected_rate"] = float(probability.mean())
    return rng.random(shape) < probability, details


def generate_survey(
    n: int = 5000,
    seed: int = 42,
    regime: str = "reference",
    missingness: str = "none",
    rate: float = 0.2,
) -> tuple[pd.DataFrame, dict]:
    """Return fictional complete-then-masked data and a JSON-serializable mechanism.

    n may be zero. none ignores the valid requested rate; otherwise rate is the
    expected fraction of all 14 rating cells masked. Endpoints zero and one are
    exact; for empty cohorts the actual rate is defined as zero. Zero ratings
    mean not applicable, not missing. Missing cells alone use NaN. The oracle
    probability and provenance fields must never be training inputs.
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(regime, str) or regime not in REGIMES:
        raise ValueError("regime must be reference or shifted")
    if not isinstance(missingness, str) or missingness.lower() not in {
        "none",
        "mcar",
        "mar",
        "mnar",
    }:
        raise ValueError("missingness must be none, MCAR, MAR, or MNAR")
    if (
        isinstance(rate, bool)
        or not isinstance(rate, Real)
        or not np.isfinite(rate)
        or not 0 <= rate <= 1
    ):
        raise ValueError("rate must be a finite number in [0, 1]")
    n, seed, rate = int(n), int(seed), float(rate)
    missingness = "none" if missingness.lower() == "none" else missingness.upper()
    parameters = copy.deepcopy(REGIMES[regime])
    feature_seed, label_seed, mask_seed = np.random.SeedSequence(seed).spawn(3)
    frame = _complete_features(n, np.random.default_rng(feature_seed), parameters)
    target, probability = _draw_labels(frame, np.random.default_rng(label_seed), parameters)
    frame[TARGET] = target
    frame["true_probability"] = probability
    frame["synthetic_id"] = pd.Series(
        [f"{GENERATOR_VERSION}:{seed}:{regime}:{index:08d}" for index in range(n)], dtype="string"
    )
    frame["origin"] = GENERATOR_VERSION
    frame["is_synthetic"] = True
    # Deliberately hand only the feature allowlist to the missingness mechanism.
    mask, mask_details = _mask_ratings(
        frame[FEATURES], np.random.default_rng(mask_seed), missingness, rate
    )
    frame[RATINGS] = frame[RATINGS].mask(mask)
    masked_cells = int(mask.sum())
    metadata = {
        "generator_version": GENERATOR_VERSION,
        "origin": GENERATOR_VERSION,
        "is_synthetic": True,
        "seed": seed,
        "n": n,
        "regime": regime,
        "missingness": missingness,
        "requested_rate": rate,
        "actual_rate": masked_cells / mask.size if mask.size else 0.0,
        "masked_rating_cells": masked_cells,
        "rating_cells": int(mask.size),
        "feature_columns": FEATURES.copy(),
        "categorical_columns": CATEGORICAL.copy(),
        "rating_columns": RATINGS.copy(),
        "target_column": TARGET,
        "audit_only_columns": AUDIT_COLUMNS.copy(),
        "positive_class": "simulated non-satisfied outcome (1)",
        "label_formula": LABEL_FORMULA,
        "label_parameters": {
            key: value for key, value in parameters.items() if key.startswith("label_")
        },
        "label_threshold": {
            "latent_satisfaction": 0.0,
            "non_satisfied_probability": 0.5,
            "meaning": "S=0 gives p=0.5; S<0 gives p>0.5. Targets are sampled, not thresholded.",
        },
        "true_probability_semantics": (
            "P(target_non_satisfied=1 | complete features, realized Gaussian satisfaction noise); "
            "not marginal over that noise, not conditional on the subsequently masked features. "
            "Audit-only simulation oracle; never a predictor or a replacement training label."
        ),
        "rating_mechanism": {
            "order": RATINGS.copy(),
            "formula": (
                "Q = Normal(0,1) + 0.25*loyal + 0.2*business_class - 0.18*min(arrival/60,5); "
                "G = Normal(0,1) - 0.12*(age-45)/20; "
                "Z_j = service_offsets[j] + service_loadings[j]*Q "
                "+ digital_loading*1[j in digital_ratings]*G + Normal(0,0.85^2). "
                "All Gaussian innovations are independent. Ordinal rating = 1 + count(Z_j >= threshold). "
                "An independent not-applicable draw may then replace that ordinal rating by 0."
            ),
            "thresholds": ORDINAL_THRESHOLDS.copy(),
            "intervals": ["[-inf,-1)", "[-1,-0.3)", "[-0.3,0.35)", "[0.35,1.1)", "[1.1,inf)"],
            "digital_ratings": DIGITAL_RATINGS.copy(),
            "not_applicable_probabilities": NOT_APPLICABLE_PROBABILITIES.copy(),
            "zero_meaning": "valid not applicable; excluded from label service average; never a missing sentinel",
        },
        "covariate_mechanism": {
            "categorical_draws": "independent Bernoulli gender/loyalty/travel and categorical Class",
            "class_order": ["Eco", "Eco Plus", "Business"],
            "age": "clip(round(Normal(42+6*business_travel-3*disloyal,16^2)),18,85)",
            "flight_distance": "clip(round(LogNormal(log(850)+0.3*business_travel,0.65^2)),80,6500); simulated miles",
            "departure_delay": "clip(round(Bernoulli(departure_delay_probability)*Exponential(scale=departure_delay_scale_minutes)),0,360)",
            "arrival_delay": "clip(round(departure+Normal(-3,9^2)+Bernoulli(0.05)*Exponential(scale=18)),0,420)",
        },
        "regime_parameters": parameters,
        "regime_changes_from_reference": (
            {
                key: {"reference": REGIMES["reference"][key], "shifted": value}
                for key, value in parameters.items()
                if value != REGIMES["reference"][key]
            }
            if regime == "shifted"
            else {}
        ),
        "missingness_mechanism": mask_details,
        "generation_order": [
            "covariates",
            "complete ratings",
            "latent satisfaction and Bernoulli label",
            "rating mask",
        ],
        "rng": {
            "algorithm": "numpy.default_rng / PCG64",
            "streams": "SeedSequence(seed).spawn(3): features, labels, missingness",
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "assumptions": [
            "All rows describe fictional, mechanistically generated survey observations, not real users.",
            "Parameters are hand-specified, not learned, calibrated, or matched to any source dataset.",
            "No Kaggle respondent simulation, source-data training, LLM labels, or model predictions.",
            "Shared canonical column/category vocabulary is an interface, not evidence of real-world fidelity.",
            "Four categorical fields are simplified synthetic factors, not demographic claims.",
            "Rating 0 is valid not applicable; only NaN marks imposed missingness.",
            "Complete features and labels precede masking; no label or probability enters any feature or mask.",
            "MAR uses only retained visible covariates; MNAR uses each cell's pre-mask rating, not labels.",
            "none ignores requested_rate; nonzero masks may independently hide valid not-applicable zeros.",
            "Shifted changes population mix, delay distribution, service relationships, and the label mechanism.",
            "Use only feature_columns for training; exclude the target, oracle probability, and provenance.",
            "Simulation evaluates known mechanisms only; it cannot establish real passenger or external validity.",
        ],
        "not_external_validation": True,
        "source_data_used": False,
        "llm_labels_used": False,
    }
    return frame, metadata


def main(argv: list[str] | None = None) -> int:
    """Write explicitly synthetic artifacts only when invoked as a CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/synthetic_survey"))
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regime", choices=tuple(REGIMES), default="reference")
    parser.add_argument("--missingness", choices=("none", "MCAR", "MAR", "MNAR"), default="none")
    parser.add_argument("--rate", type=float, default=0.2)
    args = parser.parse_args(argv)
    output = args.out.resolve()
    if output.exists():
        parser.error(
            f"Refusing to overwrite existing output directory: {output}; choose a new --out"
        )
    try:
        frame, metadata = generate_survey(
            args.rows, args.seed, args.regime, args.missingness, args.rate
        )
    except ValueError as error:
        parser.error(str(error))
    # The repository's artifacts/* rule ignores the default output location.
    # A new directory plus exclusive file modes refuses accidental overwrites.
    output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(output / "write.csv", index=False, mode="x")
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Wrote {len(frame)} fictional synthetic rows to {output}; not external validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
