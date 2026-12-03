"""Fixed 2016-to-2017 SFO annual survey transfer, not an airline-label transfer."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .pilot import write_json
from .quality import fit_confidence_threshold, policy_metrics
from .reliability import conformal_metrics, fit_calibrator, fit_conformal, probability_metrics
from .sfo import SFOPreprocessor, audit_dataset
from .sfo_sources import sha256


def weighted_metrics(y, p, weights) -> dict:
    y, p, w = np.asarray(y), np.asarray(p, dtype=float), np.asarray(weights, dtype=float)
    if p.shape != y.shape or w.shape != y.shape or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Positive finite survey weights and matching arrays required")
    bins = np.minimum((p * 15).astype(int), 14)
    residual = np.bincount(bins, weights=w * (p - y), minlength=15)
    return {
        "roc_auc": float(roc_auc_score(y, p, sample_weight=w)),
        "average_precision": float(average_precision_score(y, p, sample_weight=w)),
        "log_loss": float(
            log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), sample_weight=w, labels=[0, 1])
        ),
        "brier": float(brier_score_loss(y, p, sample_weight=w)),
        "ece_15": float(np.abs(residual).sum() / w.sum()),
        "accuracy_at_0_5": float(np.average((p >= 0.5) == y, weights=w)),
        "positive_rate": float(np.average(y, weights=w)),
    }


def cluster_loss_intervals(y, probabilities, groups, weights, iterations=500, seed=20261207):
    """Bootstrap RUNID clusters, averaging per-seed losses first, not predictions."""
    y = np.asarray(y)
    predictions = np.asarray(probabilities)
    if predictions.ndim != 2 or predictions.shape[1] != len(y):
        raise ValueError("Expected seed-by-row probabilities")
    p = np.clip(predictions, 1e-12, 1 - 1e-12)
    losses = {
        "log_loss": np.mean(-(y * np.log(p) + (1 - y) * np.log1p(-p)), axis=0),
        "brier": np.mean((p - y) ** 2, axis=0),
    }
    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), (iterations, len(unique)))
    output = {}
    for name, loss in losses.items():
        for weighted in [False, True]:
            w = np.asarray(weights, dtype=float) if weighted else np.ones(len(y))
            sums = np.bincount(inverse, weights=loss * w, minlength=len(unique))
            denominators = np.bincount(inverse, weights=w, minlength=len(unique))
            replicates = sums[draws].sum(1) / denominators[draws].sum(1)
            output[name + ("_weighted" if weighted else "")] = {
                "mean": float(np.average(loss, weights=w)),
                "ci95": np.quantile(replicates, [0.025, 0.975]).tolist(),
                "resamples": iterations,
                "clusters": len(unique),
                "scope": "RUNID cluster bootstrap conditional on fitted models/observed year; not official survey-design inference.",
            }
    return output


class OneDimensional:
    def __init__(self, model):
        self.model = model

    def predict_proba(self, x):
        return self.model.predict_proba(x)[:, 1]


def fit_model(name, train, y, valid, y_valid, seed, config):
    started = time.perf_counter()
    if name == "logistic":
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=1, max_iter=2000, random_state=seed)
        )
        model.fit(train, y)
        predictor = OneDimensional(model)
        meta = {"algorithm": "StandardScaler + LogisticRegression", "C": 1, "device": "cpu"}
    elif name == "catboost":
        settings = dict(config["catboost"])
        stop = settings.pop("early_stopping_rounds")
        model = CatBoostClassifier(
            **settings,
            random_seed=seed,
            loss_function="Logloss",
            eval_metric="Logloss",
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(
            train, y, eval_set=(valid, y_valid), early_stopping_rounds=stop, use_best_model=True
        )
        predictor = OneDimensional(model)
        meta = {
            "algorithm": "CatBoost numeric42",
            "config": settings,
            "best_iteration": model.get_best_iteration(),
            "device": "cpu",
        }
    elif name == "tabm":
        from .models import fit_tabm

        predictor, meta = fit_tabm(
            train, y, valid, y_valid, seed=seed, device=config["device"], **config["tabm"]
        )
        # The generic TabM code's original label description is airline-specific; override for this task.
        meta["positive_class"] = "low overall airport rating Q7ALL1..3"
    else:
        raise ValueError(name)
    meta.update(
        seed=seed,
        fit_seconds=time.perf_counter() - started,
        tune_raw_log_loss=float(log_loss(y_valid, predictor.predict_proba(valid))),
    )
    return predictor, meta


def evaluate_model(predictor, train_year, test_year, splits, preprocessor, config, directory):
    directory.mkdir(parents=True, exist_ok=True)
    pred = {
        name: np.asarray(
            predictor.predict_proba(preprocessor.transform(train_year.x.iloc[ix])), dtype=float
        )
        for name, ix in splits.items()
        if name != "train"
    }
    yy = {name: train_year.y[ix] for name, ix in splits.items()}
    calibrated = {
        method: fit_calibrator(
            method, yy["probability_calibration"], pred["probability_calibration"]
        )
        for method in config["calibrators"]
    }
    scores = {
        method: float(log_loss(yy["tune"], cal.transform(pred["tune"]), labels=[0, 1]))
        for method, cal in calibrated.items()
    }
    selected = min(scores, key=scores.get)
    cal = calibrated[selected]
    threshold = fit_confidence_threshold(
        cal.transform(pred["tune"]), config["decision_nominal_coverage"]
    )
    conformal = {
        method: fit_conformal(
            yy["conformal_calibration"],
            cal.transform(pred["conformal_calibration"]),
            alpha=0.1,
            method=method,
        )
        for method in config["conformal_methods"]
    }
    frozen = {
        "selected_calibrator": selected,
        "tune_calibrator_nll": scores,
        "calibrator_metadata": {k: v.metadata for k, v in calibrated.items()},
        "confidence_threshold": threshold,
        "conformal": {k: v.metadata for k, v in conformal.items()},
        "preprocessing_fit_scope": "2016 model-fit records only; 2017 excluded",
    }
    write_json(directory / "frozen_selection.json", frozen)
    start = time.perf_counter()
    raw = np.asarray(predictor.predict_proba(preprocessor.transform(test_year.x)), dtype=float)
    elapsed = time.perf_counter() - start
    p = cal.transform(raw)
    y, w = test_year.y, test_year.weights
    accepted = np.maximum(p, 1 - p) >= threshold
    decisions = policy_metrics(y, p, accepted)
    wrong = (p >= 0.5) != y
    decisions["weighted_coverage"] = float(np.average(accepted, weights=w))
    decisions["weighted_accepted_error"] = (
        float(np.average(wrong[accepted], weights=w[accepted])) if accepted.any() else None
    )
    sets = {k: v.predict_sets(p) for k, v in conformal.items()}
    conformal_results = {}
    for method, mask in sets.items():
        covered = mask[np.arange(len(y)), y]
        conformal_results[method] = {
            **conformal_metrics(y, mask),
            "weighted_coverage": float(np.average(covered, weights=w)),
            "per_class": {str(c): conformal_metrics(y[y == c], mask[y == c]) for c in [0, 1]},
            "guarantee": "None claimed for 2016-to-2017 shift or RUNID-clustered observations.",
        }
    result = {
        "frozen": frozen,
        "raw_metrics": probability_metrics(y, raw),
        "selected_metrics": probability_metrics(y, p),
        "weighted_selected_metrics": weighted_metrics(y, p, w),
        "all_calibrator_test_metrics": {
            k: probability_metrics(y, v.transform(raw)) for k, v in calibrated.items()
        },
        "conformal": conformal_results,
        "decision": decisions,
        "predict_seconds": elapsed,
    }
    np.savez_compressed(
        directory / "predictions.npz",
        y=y,
        raw=raw,
        selected=p,
        weights=w,
        groups=test_year.groups,
        respondent_ids=test_year.raw.RESPNUM.to_numpy(),
        accepted=accepted,
        y_conformal=yy["conformal_calibration"],
        p_conformal=cal.transform(pred["conformal_calibration"]),
        **{"sets_" + k: v for k, v in sets.items()},
    )
    return result


def run(config_path: Path, out: Path, device: str | None = None):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if device is not None:
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        config["device"] = device
    if (out / "summary.json").exists():
        raise FileExistsError("Completed run exists; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    train, test, splits, audit = audit_dataset(Path(config["data_dir"]), config)
    pre = SFOPreprocessor.fit(train.x.iloc[splits["train"]])
    x_train = pre.transform(train.x.iloc[splits["train"]])
    y_train = train.y[splits["train"]]
    x_tune = pre.transform(train.x.iloc[splits["tune"]])
    y_tune = train.y[splits["tune"]]
    write_json(out / "data_audit.json", audit)
    write_json(out / "effective_config.json", config)
    np.savez_compressed(
        out / "private_split_manifest.npz",
        **{name: train.raw.iloc[ix].RESPNUM.to_numpy() for name, ix in splits.items()},
        test_2017_ids=test.raw.RESPNUM.to_numpy(),
    )
    baseline = np.full(len(test.y), y_train.mean())
    packages = ["numpy", "pandas", "scikit-learn", "catboost"]
    if "tabm" in config["models"]:
        packages.extend(["torch", "tabm"])
    result = {
        "protocol": config["protocol"],
        "config": config,
        "config_sha256": sha256(config_path),
        "data_audit": audit,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "packages": {name: importlib.metadata.version(name) for name in packages},
        },
        "training_prevalence_baseline": {
            "probability": float(y_train.mean()),
            "metrics": probability_metrics(test.y, baseline),
            "weighted_metrics": weighted_metrics(test.y, baseline, test.weights),
        },
        "runs": [],
    }
    for name in config["models"]:
        for seed in config["training_seeds"]:
            print("Starting", name, seed, flush=True)
            predictor, fit = fit_model(name, x_train, y_train, x_tune, y_tune, seed, config)
            evaluation = evaluate_model(
                predictor, train, test, splits, pre, config, out / f"{name}_{seed}"
            )
            row = {"model": name, "seed": seed, "fit": fit, "evaluation": evaluation}
            result["runs"].append(row)
            write_json(out / f"{name}_{seed}" / "result.json", row)
            write_json(out / "progress.json", result)
            print(
                "Done",
                name,
                seed,
                evaluation["selected_metrics"],
                "cal",
                evaluation["frozen"]["selected_calibrator"],
                flush=True,
            )
            del predictor
    result["aggregate"] = []
    for name in config["models"]:
        rr = [r for r in result["runs"] if r["model"] == name]
        entry = {"model": name, "n_seeds": len(rr)}
        for key in [
            "roc_auc",
            "average_precision",
            "log_loss",
            "brier",
            "ece_15",
            "accuracy_at_0_5",
        ]:
            vals = [r["evaluation"]["selected_metrics"][key] for r in rr]
            entry[key + "_mean"] = float(np.mean(vals))
            entry[key + "_seed_std"] = float(np.std(vals, ddof=1))
        for key in ["roc_auc", "log_loss", "brier"]:
            entry["weighted_" + key + "_mean"] = float(
                np.mean([r["evaluation"]["weighted_selected_metrics"][key] for r in rr])
            )
        entry["coverage_mean"] = float(
            np.mean([r["evaluation"]["decision"]["coverage"] for r in rr])
        )
        entry["accepted_error_mean"] = float(
            np.mean([r["evaluation"]["decision"]["accepted_error"] for r in rr])
        )
        entry["lac_coverage_mean"] = float(
            np.mean([r["evaluation"]["conformal"]["lac"]["coverage"] for r in rr])
        )
        probs = np.stack(
            [
                np.load(out / f"{name}_{seed}" / "predictions.npz")["selected"]
                for seed in config["training_seeds"]
            ]
        )
        entry["cluster_intervals"] = cluster_loss_intervals(
            test.y,
            probs,
            test.groups,
            test.weights,
            iterations=config["cluster_bootstrap_resamples"],
        )
        result["aggregate"].append(entry)
    result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(out / "summary.json", result)
    print("Finished:", out / "summary.json", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("research/sfo_transfer/protocol.json"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/sfo_transfer_v1"))
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], help="Override and record the protocol device"
    )
    args = parser.parse_args()
    run(args.config, args.out, args.device)


if __name__ == "__main__":
    main()
