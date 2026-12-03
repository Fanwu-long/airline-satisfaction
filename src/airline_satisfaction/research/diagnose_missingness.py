"""Post-hoc CatBoost train-median sensitivity check; no test-driven tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import RATINGS, load_partitions
from .pilot import evaluate, fit_catboost, write_json


class RatingMedianPredictor:
    def __init__(self, base, training):
        self.base = base
        self.medians = training[RATINGS].median()

    def predict_proba(self, frame):
        filled = frame.copy()
        filled[RATINGS] = filled[RATINGS].fillna(self.medians)
        return self.base.predict_proba(filled)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("artifacts/reliability_pilot_v1"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/reliability_posthoc_median"))
    args = parser.parse_args()
    if (args.out / "diagnostic.json").exists():
        raise FileExistsError("Diagnostic exists; choose a new output directory")
    primary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    config = primary["config"]
    data = load_partitions(
        config["source_dir"],
        **{
            key: config[key]
            for key in [
                "train_rows",
                "tune_rows",
                "probability_rows",
                "conformal_rows",
                "test_rows",
                "split_seed",
            ]
        },
    )
    train, y_train = data.xy("train")
    valid, y_valid = data.xy("tune")
    base, fit = fit_catboost(train, y_train, valid, y_valid, seed=42, settings=config["catboost"])
    replicate = base.predict_proba(data.xy("test")[0])
    with np.load(args.run / "catboost_42" / "predictions.npz") as saved:
        error = float(np.max(np.abs(saved["clean_raw"] - replicate)))
    if error > 1e-12:
        raise AssertionError(f"Could not reproduce primary seed 42 clean predictions: {error}")
    wrapped = RatingMedianPredictor(base, train)
    evaluation = evaluate(wrapped, data, config, args.out / "catboost_42_median")
    original = next(r for r in primary["runs"] if r["model"] == "catboost" and r["seed"] == 42)
    if (
        evaluation["selected_probability_calibrator"]
        != original["evaluation"]["selected_probability_calibrator"]
    ):
        raise AssertionError("Calibration choice changed")
    if evaluation["confidence_cutoffs"] != original["evaluation"]["confidence_cutoffs"]:
        raise AssertionError("Confidence cutoffs changed")
    if evaluation["conformal_quantiles"] != original["evaluation"]["conformal_quantiles"]:
        raise AssertionError("Conformal quantiles changed")
    payload = {
        "status": "posthoc diagnostic, not primary confirmatory evidence",
        "seed": 42,
        "replication_max_absolute_difference": error,
        "train_only_rating_medians": wrapped.medians.to_dict(),
        "fit": fit,
        "comparison": {},
    }
    for name, metrics in evaluation["scenarios"].items():
        old = original["evaluation"]["scenarios"][name]
        payload["comparison"][name] = {
            "native": old["selected_metrics"],
            "median": metrics["selected_metrics"],
            "native_threshold90": old["frozen_thresholds"]["0.9"],
            "median_threshold90": metrics["frozen_thresholds"]["0.9"],
            "native_lac90": old["conformal"]["lac_alpha0.1"]["coverage"],
            "median_lac90": metrics["conformal"]["lac_alpha0.1"]["coverage"],
        }
    write_json(args.out / "diagnostic.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
