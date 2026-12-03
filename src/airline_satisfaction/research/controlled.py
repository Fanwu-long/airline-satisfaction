"""Controlled v2: common preprocessing, missingness augmentation, and review decisions."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import (
    FEATURES,
    SurveyPartitions,
    _take,
    file_sha256,
    prepare_frame,
    stress_frames,
    validate_disjoint,
)
from .pilot import evaluate, fit_catboost, write_json
from .quality import (
    SharedPreprocessor,
    decision_masks,
    matched_confidence_diagnostic,
    policy_metrics,
    training_views,
)


def load_controlled_partitions(config: dict, pilot_config: dict) -> SurveyPartitions:
    """Recreate pilot development sets; draw the holdout from its unused train pool."""
    path = Path(config["source_dir"]) / "train.csv"
    digest = file_sha256(path)
    expected = config.get("source_train_hash_expected")
    if expected and digest != expected:
        raise ValueError("Source hash changed; do not silently evaluate a different version")
    source, duplicates = prepare_frame(pd.read_csv(path))
    remaining = source
    frames = {}
    fields = {
        "train": "train_rows",
        "tune": "tune_rows",
        "probability_calibration": "probability_rows",
        "conformal_calibration": "conformal_rows",
    }
    for index, (split, size_field) in enumerate(fields.items()):
        frames[split], remaining = _take(
            remaining, pilot_config[size_field], pilot_config["split_seed"] + index
        )
    pool_count = len(remaining)
    frames["test"], remaining = _take(remaining, config["holdout_rows"], config["holdout_seed"])
    validate_disjoint(frames)
    manifest = {
        "source_train_sha256": digest,
        "source_rows_after_dedup": len(source),
        "dropped_exact_duplicates": duplicates,
        "pilot_unused_pool_rows": pool_count,
        "unused_after_holdout": len(remaining),
        "development_split_seed": pilot_config["split_seed"],
        "holdout_seed": config["holdout_seed"],
        "feature_columns": FEATURES,
        "positive_class": "neutral or dissatisfied",
        "negative_class": "satisfied",
        "partitions": {
            name: {
                "n": len(frame),
                "positive_rate": float(frame["target_non_satisfied"].mean()),
                "record_hash_sha256": hashlib.sha256(
                    frame["record_hash"].to_numpy().tobytes()
                ).hexdigest(),
            }
            for name, frame in frames.items()
        },
        "limitations": [
            "New to pilot, but same source and historical legacy-teacher label exposure.",
            "No external/time/cross-airline validation; no new deployment claim.",
            "Exact duplicates audited; hidden dependencies/near duplicates remain possible.",
            "No synthetic competition rows, old predictions, or target-encoded features used.",
        ],
    }
    return SurveyPartitions(frames, manifest)


class RawPredictor:
    """Single raw-input transform shared across clean and missingness conditions."""

    def __init__(self, model, preprocessor):
        self.model = model
        self.preprocessor = preprocessor

    def predict_proba(self, frame):
        return self.model.predict_proba(self.preprocessor.transform(frame))


def evaluate_decisions(evaluation, directory: Path, partitions, config: dict) -> dict:
    raw, y = partitions.xy("test")
    frames = stress_frames(raw, seed=config["stress_seed"])
    cover = str(config["gate"]["nominal_confidence_coverage"])
    threshold = evaluation["confidence_cutoffs"][cover]
    costs = tuple(config["gate"]["review_costs"])
    result = {
        "threshold": threshold,
        "nominal_tune_acceptance": float(cover),
        "max_missing_ratings": config["gate"]["max_missing_ratings"],
        "scenarios": {},
    }
    saved_masks = {"y": y}
    with np.load(directory / "predictions.npz") as arrays:
        np.testing.assert_array_equal(y, arrays["y_test"])
        for name, frame in frames.items():
            p = arrays[name + "_selected"]
            masks = decision_masks(
                frame, p, threshold, max_missing_ratings=config["gate"]["max_missing_ratings"]
            )
            masks["review_all"] = np.zeros(len(y), dtype=bool)
            item = {"policies": {}, "matched_confidence_diagnostic": None, "group_decisions": {}}
            for policy, mask in masks.items():
                item["policies"][policy] = policy_metrics(y, p, mask, review_costs=costs)
                saved_masks[name + "__" + policy] = mask
            joint = masks["quality_and_confidence"]
            matched = matched_confidence_diagnostic(y, p, int(joint.sum()), review_costs=costs)
            item["matched_confidence_diagnostic"] = matched
            for col in ["Class", "Type of Travel", "Customer Type", "Gender"]:
                groups = {}
                for value in sorted(raw[col].dropna().unique().tolist()):
                    mask = (raw[col] == value).to_numpy()
                    groups[str(value)] = policy_metrics(
                        y[mask], p[mask], joint[mask], review_costs=costs
                    )
                item["group_decisions"][col] = groups
            result["scenarios"][name] = item
    np.savez_compressed(directory / "decisions.npz", **saved_masks)
    return result


def run(config_path: Path, output: Path, smoke: bool = False, device: str | None = None) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    pilot = json.loads(Path(config["pilot_config"]).read_text(encoding="utf-8"))
    if smoke:
        config = copy.deepcopy(config)
        pilot.update(train_rows=512, tune_rows=128, probability_rows=128, conformal_rows=128)
        config.update(holdout_rows=256, training_seeds=[42])
        config["catboost"].update(iterations=25, depth=4, early_stopping_rounds=10)
        config["tabm"].update(epochs=2, patience=2, k=4, d_block=32)
        config["device"] = "cpu"
    if device is not None:
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        config["device"] = device
    if (output / "summary.json").exists():
        raise FileExistsError("Run exists. Choose a new output directory; no silent overwrite.")
    output.mkdir(parents=True, exist_ok=True)
    partitions = load_controlled_partitions(config, pilot)
    partitions.save_private_manifest(output / "private_split_manifest.npz")
    write_json(output / "data_manifest.json", partitions.manifest)
    write_json(output / "effective_config.json", config)
    x_train, y_train = partitions.xy("train")
    x_tune, y_tune = partitions.xy("tune")
    common = SharedPreprocessor.fit(x_train)
    versions = {
        name: importlib.metadata.version(name)
        for name in [
            "numpy",
            "pandas",
            "scikit-learn",
            "catboost",
            "torch",
            "tabm",
            "rtdl-num-embeddings",
        ]
    }
    result = {
        "protocol": config["protocol_version"],
        "config_sha256": file_sha256(config_path),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "data_manifest": partitions.manifest,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": versions,
        },
        "runs": [],
    }
    print("Partitions:", partitions.manifest["partitions"], flush=True)
    for arm in config["arms"]:
        family, mode = arm.split("_", 1)
        augmented = mode == "augmented"
        views, labels, view_meta = training_views(
            x_train,
            y_train,
            augmented=augmented,
            mask_rate=config["augmentation"]["mask_rate"],
            seed=config["augmentation"]["seed"],
        )
        features = common.transform(views)
        tune = common.transform(x_tune)
        for seed in config["training_seeds"]:
            print(f"Starting {arm}, seed={seed}", flush=True)
            if family == "catboost":
                fitted, fit = fit_catboost(
                    features, labels, tune, y_tune, seed=seed, settings=config["catboost"]
                )
            elif family == "tabm":
                from .models import fit_tabm

                fitted, fit = fit_tabm(
                    features,
                    labels,
                    tune,
                    y_tune,
                    seed=seed,
                    device=config["device"],
                    **config["tabm"],
                )
            else:
                raise ValueError(f"Unknown family: {family}")
            directory = output / f"{arm}_{seed}"
            predictor = RawPredictor(fitted, common)
            evaluation = evaluate(predictor, partitions, config, directory)
            decisions = evaluate_decisions(evaluation, directory, partitions, config)
            entry = {
                "arm": arm,
                "model": family,
                "augmented": augmented,
                "seed": seed,
                "training_views": view_meta,
                "fit": fit,
                "evaluation": evaluation,
                "decisions": decisions,
            }
            result["runs"].append(entry)
            write_json(directory / "result.json", entry)
            write_json(output / "progress.json", result)
            print(
                f"Done {arm}, seed={seed}: {evaluation['scenarios']['clean']['selected_metrics']}",
                flush=True,
            )
            del predictor, fitted
    result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "summary.json", result)
    print("Finished:", output / "summary.json", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("research/experience_reliability/controlled_v2.json")
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/reliability_controlled_v2"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        help="Override and record the protocol device; smoke defaults to CPU",
    )
    args = parser.parse_args()
    run(args.config, args.out, args.smoke, args.device)


if __name__ == "__main__":
    main()
