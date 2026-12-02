"""Run the predeclared survey-reliability pilot (no competition dependencies).

python -m airline_satisfaction.research.pilot --config research/experience_reliability/pilot.json
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss

from .data import CATEGORICAL, file_sha256, load_partitions, stress_frames
from .reliability import (
    conformal_metrics,
    fit_calibrator,
    fit_conformal,
    probability_metrics,
    risk_coverage,
)


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_value(value), indent=2, allow_nan=False), encoding="utf-8")


def _cat_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for col in CATEGORICAL:
        result[col] = result[col].astype("string").fillna("<missing>").astype(object)
    return result


class CatPredictor:
    def __init__(self, model):
        self.model = model

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(_cat_frame(frame))[:, 1]


def fit_catboost(train, y_train, valid, y_valid, *, seed, settings):
    settings = dict(settings)
    early_stop = settings.pop("early_stopping_rounds")
    start = time.perf_counter()
    model = CatBoostClassifier(
        **settings,
        random_seed=seed,
        loss_function="Logloss",
        eval_metric="Logloss",
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(
        _cat_frame(train),
        y_train,
        cat_features=CATEGORICAL,
        eval_set=(_cat_frame(valid), y_valid),
        early_stopping_rounds=early_stop,
        use_best_model=True,
    )
    predictor = CatPredictor(model)
    return predictor, {
        "seed": seed,
        "settings": settings,
        "early_stopping_rounds": early_stop,
        "best_iteration": model.get_best_iteration(),
        "trees": model.tree_count_,
        "fit_seconds": time.perf_counter() - start,
        "best_validation_log_loss": float(log_loss(y_valid, predictor.predict_proba(valid))),
        "device": "cpu",
        "peak_allocated_vram_mb": None,
    }


def fixed_coverage_cutoffs(p_tune: np.ndarray, coverages: list[float]) -> dict[str, float]:
    confidence = np.maximum(p_tune, 1 - p_tune)
    return {
        str(c): float(np.quantile(confidence, 1 - c, method="lower")) if c < 1 else 0.5
        for c in coverages
    }


def selective_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    accepted = np.maximum(p, 1 - p) >= threshold
    wrong = (p >= 0.5).astype(int) != y
    misses = accepted & (p < 0.5) & (y == 1)
    n_accept = int(accepted.sum())
    return {
        "confidence_threshold": threshold,
        "n_accepted": n_accept,
        "accepted_fraction": float(accepted.mean()),
        "review_fraction": float((~accepted).mean()),
        "accepted_error": float(wrong[accepted].mean()) if n_accept else None,
        "missed_non_satisfied_fraction_all": float(misses.mean()),
        "missed_fraction_of_all_non_satisfied": float(misses.sum() / max(1, (y == 1).sum())),
        "note": "Tune-fitted threshold; empirical test diagnostics, no conditional risk guarantee.",
    }


def group_conformal(y, sets, frame: pd.DataFrame) -> dict:
    results = {}
    for col in ["Class", "Type of Travel", "Customer Type", "Gender"]:
        groups = {}
        for value in sorted(frame[col].dropna().unique().tolist()):
            mask = (frame[col] == value).to_numpy()
            if mask.sum() >= 30:
                groups[str(value)] = {
                    "n": int(mask.sum()),
                    **conformal_metrics(y[mask], sets[mask]),
                }
        results[col] = groups
    results["true_class"] = {
        str(value): {
            "n": int((y == value).sum()),
            **conformal_metrics(y[y == value], sets[y == value]),
        }
        for value in (0, 1)
    }
    return results


def evaluate(predictor, partitions, config: dict, out_dir: Path) -> dict:
    """Calibration fit and method selection complete before any test predictions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    x_tune, y_tune = partitions.xy("tune")
    x_prob, y_prob = partitions.xy("probability_calibration")
    x_conf, y_conf = partitions.xy("conformal_calibration")
    p_tune = np.asarray(predictor.predict_proba(x_tune), dtype=float)
    p_prob = np.asarray(predictor.predict_proba(x_prob), dtype=float)
    p_conf = np.asarray(predictor.predict_proba(x_conf), dtype=float)
    calibrators = {name: fit_calibrator(name, y_prob, p_prob) for name in config["calibrators"]}
    tune_scores = {
        name: float(log_loss(y_tune, obj.transform(p_tune))) for name, obj in calibrators.items()
    }
    selected = min(tune_scores, key=tune_scores.get)
    calibrator = calibrators[selected]
    calibrated_tune = calibrator.transform(p_tune)
    cutoffs = fixed_coverage_cutoffs(calibrated_tune, config["nominal_automatic_coverages"])
    conformal_models = {}
    for method in config["conformal_methods"]:
        for alpha in config["alphas"]:
            key = f"{method}_alpha{alpha}"
            conformal_models[key] = fit_conformal(
                y_conf,
                calibrator.transform(p_conf),
                method=method,
                alpha=alpha,
            )
    frozen = {
        "selected_probability_calibrator": selected,
        "calibrator_tune_log_loss": tune_scores,
        "calibrator_metadata": {name: obj.metadata for name, obj in calibrators.items()},
        "selection_rule": config["calibration_selection"],
        "confidence_cutoffs": cutoffs,
        "conformal_quantiles": {
            k: {"method": obj.method, "alpha": obj.alpha, "quantile": obj.quantile}
            for k, obj in conformal_models.items()
        },
    }
    # Persist selection evidence before test evaluation, not selected retrospectively on test.
    write_json(out_dir / "frozen_selection.json", frozen)
    x_test, y_test = partitions.xy("test")
    scenarios = stress_frames(x_test, seed=config["stress_seed"])
    result = {**frozen, "scenarios": {}}
    prediction_arrays = {
        "y_test": y_test,
        "y_tune": y_tune,
        "y_probability_calibration": y_prob,
        "y_conformal_calibration": y_conf,
        "raw_tune": p_tune,
        "raw_probability_calibration": p_prob,
        "raw_conformal_calibration": p_conf,
        "selected_conformal_calibration": calibrator.transform(p_conf),
    }
    for name, frame in scenarios.items():
        start = time.perf_counter()
        raw = np.asarray(predictor.predict_proba(frame), dtype=float)
        elapsed = time.perf_counter() - start
        probability = calibrator.transform(raw)
        item = {
            "raw_metrics": probability_metrics(y_test, raw),
            "selected_metrics": probability_metrics(y_test, probability),
            "prediction_seconds": elapsed,
            "prediction_ms_per_row": 1000 * elapsed / len(frame),
            "frozen_thresholds": {
                k: selective_metrics(y_test, probability, v) for k, v in cutoffs.items()
            },
            "risk_coverage_diagnostic": risk_coverage(y_test, probability),
            "conformal": {},
        }
        if name == "clean":
            item["all_calibrator_test_metrics"] = {
                key: probability_metrics(y_test, obj.transform(raw))
                for key, obj in calibrators.items()
            }
        for key, conf in conformal_models.items():
            sets = conf.predict_sets(probability)
            item["conformal"][key] = {
                **conformal_metrics(y_test, sets),
                "group_diagnostics": group_conformal(y_test, sets, x_test),
                "exchangeability_status": "Not empirically established; theoretical assumption only"
                if name == "clean"
                else "Broken by deliberate missingness shift; empirical coverage only",
            }
        result["scenarios"][name] = item
        prediction_arrays[name + "_raw"] = raw
        prediction_arrays[name + "_selected"] = probability
    np.savez_compressed(out_dir / "predictions.npz", **prediction_arrays)
    return result


def aggregate(runs: list[dict]) -> list[dict]:
    records = []
    for model in sorted({r["model"] for r in runs}):
        selected_runs = [r for r in runs if r["model"] == model]
        for scenario in selected_runs[0]["evaluation"]["scenarios"]:
            values = [r["evaluation"]["scenarios"][scenario] for r in selected_runs]
            record = {"model": model, "scenario": scenario, "n_seeds": len(values)}
            for metric in [
                "roc_auc",
                "average_precision",
                "log_loss",
                "brier",
                "ece_15",
                "accuracy_at_0_5",
            ]:
                items = np.asarray([v["selected_metrics"][metric] for v in values], dtype=float)
                record[metric + "_mean"] = float(items.mean())
                record[metric + "_std"] = float(items.std(ddof=1)) if len(items) > 1 else 0.0
            for method in ("lac", "aps"):
                summaries = [v["conformal"][f"{method}_alpha0.1"] for v in values]
                for key in ("coverage", "mean_set_size", "singleton_rate"):
                    record[f"{method}_{key}_mean"] = float(np.mean([s[key] for s in summaries]))
            records.append(record)
    return records


def run(config_path: Path, output: Path, *, smoke: bool = False, device: str | None = None) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config = copy.deepcopy(config)
    if smoke:
        config.update(
            train_rows=512,
            tune_rows=128,
            probability_rows=128,
            conformal_rows=128,
            test_rows=256,
            training_seeds=[42],
        )
        config["catboost"].update(iterations=25, depth=4, early_stopping_rounds=10)
        config["tabm"].update(epochs=2, patience=2, k=4, d_block=32)
    if device:
        config["device"] = device
    if (output / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {output}. Choose a new --out.")
    output.mkdir(parents=True, exist_ok=True)
    partitions = load_partitions(
        config["source_dir"],
        **{
            k: config[k]
            for k in [
                "train_rows",
                "tune_rows",
                "probability_rows",
                "conformal_rows",
                "test_rows",
                "split_seed",
            ]
        },
    )
    partitions.save_private_manifest(output / "private_split_manifest.npz")
    write_json(output / "data_manifest.json", partitions.manifest)
    write_json(output / "effective_config.json", config)
    x_train, y_train = partitions.xy("train")
    x_valid, y_valid = partitions.xy("tune")
    package_names = ["numpy", "pandas", "scipy", "scikit-learn", "catboost", "torch", "tabm"]
    versions = {}
    for name in package_names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    results = {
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
    for model_name in config["models"]:
        for seed in config["training_seeds"]:
            print(f"Starting {model_name} seed={seed}", flush=True)
            if model_name == "catboost":
                predictor, metadata = fit_catboost(
                    x_train, y_train, x_valid, y_valid, seed=seed, settings=config["catboost"]
                )
            elif model_name == "tabm":
                from .models import fit_tabm

                predictor, metadata = fit_tabm(
                    x_train,
                    y_train,
                    x_valid,
                    y_valid,
                    seed=seed,
                    device=config["device"],
                    **config["tabm"],
                )
            else:
                raise ValueError(f"Unknown model: {model_name}")
            result = {
                "model": model_name,
                "seed": seed,
                "fit": metadata,
                "evaluation": evaluate(
                    predictor, partitions, config, output / f"{model_name}_{seed}"
                ),
            }
            write_json(output / f"{model_name}_{seed}" / "result.json", result)
            results["runs"].append(result)
            clean = result["evaluation"]["scenarios"]["clean"]
            print(f"Done {model_name} seed={seed}: {clean['selected_metrics']}", flush=True)
            write_json(output / "progress.json", results)
            del predictor
    results["aggregate"] = aggregate(results["runs"])
    results["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "summary.json", results)
    print("Finished:", output / "summary.json", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("research/experience_reliability/pilot.json")
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/reliability_pilot_v1"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    run(args.config, args.out, smoke=args.smoke, device=args.device)


if __name__ == "__main__":
    main()
