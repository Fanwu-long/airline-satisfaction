"""Offline BANKING77 benchmark for the ReviewFlow routing evidence.

Protocol: docs/reviewflow/BENCHMARK_PROTOCOL.md. Everything the official test split
reports is frozen before the first evaluation: partitions, seeds, pipeline, temperature
rule, threshold rule and queue strategies. Aggregates only; raw texts never leave the
ignored data directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from .text_model import TextModel, decision_logits, temperature_probabilities

SCHEMA = "reviewflow.benchmark.v1"
DEFAULT_DATA = Path("data/external/banking77")
DEFAULT_MANIFEST = Path("research/reviewflow/banking77_sources.json")
DEFAULT_OUT = Path("artifacts/reviewflow/benchmark")

SPLIT_SEED = 20260214
MODEL_SEED = 20260214
FIT_SHARE = 0.70
CAL_SHARE = 0.15
POLICY_SHARE = 0.15
ACCEPTED_ERROR_TARGET = 0.05
SENSITIVITY_TARGET = 0.10
TAU_STEP = 0.005
BUDGETS = (0.05, 0.10, 0.20, 0.30)
RANDOM_DRAWS = 3
ECE_BINS = 10
CURVE_POINTS = 200
TEMPERATURE_BOUNDS = (0.05, 20.0)
EXPECTED_ROWS = {"train.csv": 10003, "test.csv": 3080}
DATASET_LABELS = 77


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        **{
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "scikit-learn", "joblib")
        },
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("dataset") != "BANKING77":
        raise ValueError("Manifest does not describe BANKING77")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != {"categories.json", "train.csv", "test.csv"}:
        raise ValueError("Manifest must pin categories.json, train.csv and test.csv")
    return manifest


def load_dataset(
    data_dir: Path, manifest: dict
) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    """Verify pinned files, then return train/test texts and labels plus the vocabulary."""
    data_dir = Path(data_dir)
    for name, entry in manifest["files"].items():
        path = data_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run python scripts/fetch_banking77.py")
        if path.stat().st_size != entry["size_bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Pinned dataset file changed: {name}")
    vocabulary = json.loads((data_dir / "categories.json").read_text(encoding="utf-8"))
    labels = sorted(vocabulary)
    if len(labels) != DATASET_LABELS or labels != sorted(set(labels)):
        raise ValueError("Unexpected BANKING77 label vocabulary")
    train_texts, train_labels = _read_split(data_dir / "train.csv", labels)
    test_texts, test_labels = _read_split(data_dir / "test.csv", labels)
    if (
        len(train_texts) != EXPECTED_ROWS["train.csv"]
        or len(test_texts) != EXPECTED_ROWS["test.csv"]
    ):
        raise ValueError("Unexpected BANKING77 row count")
    return train_texts, train_labels, labels, test_texts, test_labels


def _read_split(path: Path, vocabulary: list[str]) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            text = (row.get("text") or "").strip()
            label = (row.get("category") or "").strip()
            if not text or len(text) > 20_000 or label not in vocabulary:
                raise ValueError(f"Invalid row in {path.name}")
            texts.append(text)
            labels.append(label)
    return texts, labels


def split_partitions(labels: list[str], seed: int = SPLIT_SEED) -> dict[str, np.ndarray]:
    """Deterministic stratified fit/calibration/policy split of the official train rows.

    The default seed is the v1 value; passing another seed only changes the train partitions.
    """
    indices = np.arange(len(labels))
    fit_idx, rest = train_test_split(
        indices, train_size=FIT_SHARE, stratify=np.asarray(labels), random_state=seed
    )
    calibration_idx, policy_idx = train_test_split(
        rest, test_size=0.5, stratify=np.asarray(labels)[rest], random_state=seed
    )
    return {
        "fit": np.sort(fit_idx),
        "calibration": np.sort(calibration_idx),
        "policy": np.sort(policy_idx),
    }


def build_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                    strip_accents=None,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            (
                "classifier",
                LogisticRegression(C=4.0, max_iter=2000, random_state=MODEL_SEED),
            ),
        ]
    )


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    rows = np.arange(len(y))
    clipped = np.clip(logits, -60.0, 60.0)

    def objective(log_temperature: float) -> float:
        temperature = math.exp(float(log_temperature))
        probabilities = softmax(clipped / temperature, axis=1)
        return float(-np.mean(np.log(np.clip(probabilities[rows, y], 1e-12, 1.0))))

    result = minimize_scalar(
        objective,
        bounds=(math.log(TEMPERATURE_BOUNDS[0]), math.log(TEMPERATURE_BOUNDS[1])),
        method="bounded",
        options={"xatol": 1e-6},
    )
    if not result.success or not math.isfinite(result.x):
        raise RuntimeError("Temperature optimisation failed")
    return math.exp(float(result.x))


def wilson_interval(errors: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    if total <= 0:
        return None
    proportion = errors / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
    half /= denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def _rate(value: float, digits: int = 4) -> float:
    return float(round(float(value), digits))


def calibration_metrics(probabilities: np.ndarray, y: np.ndarray) -> dict:
    rows = np.arange(len(y))
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = predicted == y
    nll = float(-np.mean(np.log(np.clip(probabilities[rows, y], 1e-12, 1.0))))
    brier = float(np.mean(np.sum((probabilities - np.eye(probabilities.shape[1])[y]) ** 2, axis=1)))
    edges = np.linspace(0.0, 1.0, ECE_BINS + 1)
    ece = 0.0
    bins = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        if high == 1.0:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence >= low) & (confidence < high)
        count = int(mask.sum())
        if count == 0:
            bins.append({"low": _rate(low), "high": _rate(high), "count": 0})
            continue
        accuracy = float(correct[mask].mean())
        mean_confidence = float(confidence[mask].mean())
        ece += count / len(y) * abs(accuracy - mean_confidence)
        bins.append(
            {
                "low": _rate(low),
                "high": _rate(high),
                "count": count,
                "accuracy": _rate(accuracy),
                "mean_confidence": _rate(mean_confidence),
            }
        )
    errors = int((~correct).sum())
    return {
        "records": int(len(y)),
        "accuracy": _rate(correct.mean()),
        "error_rate": _rate(1.0 - correct.mean()),
        "nll": _rate(nll),
        "brier": _rate(brier),
        "ece": _rate(ece),
        "mean_confidence": _rate(confidence.mean()),
        "error_count": errors,
        "error_wilson95": [_rate(v) for v in wilson_interval(errors, len(y)) or ()],
        "bins": bins,
    }


def select_threshold(confidences: np.ndarray, y: np.ndarray, target: float) -> dict:
    """Largest coverage whose accepted error is at most the pre-registered target."""
    candidates = np.round(np.arange(0.0, 1.0 + TAU_STEP / 2, TAU_STEP), 4)
    best = None
    for tau in candidates:
        accepted = confidences >= tau
        coverage = float(accepted.mean())
        if coverage == 0.0:
            continue
        error = float(1.0 - y[accepted].mean())
        if error <= target + 1e-12:
            more_coverage = best is None or coverage > best["coverage"] + 1e-12
            same_coverage_higher_tau = (
                best is not None and abs(coverage - best["coverage"]) <= 1e-12 and tau > best["tau"]
            )
            if more_coverage or same_coverage_higher_tau:
                best = {"tau": float(tau), "coverage": coverage, "accepted_error": error}
    if best is None:
        return {
            "target": target,
            "tau": 1.0,
            "feasible": False,
            "coverage": 0.0,
            "accepted_error": None,
            "review_volume": 1.0,
            "rule": "no candidate met the target; fallback tau=1.0 (review everything)",
        }
    return {
        "target": target,
        "tau": best["tau"],
        "feasible": True,
        "coverage": _rate(best["coverage"]),
        "accepted_error": _rate(best["accepted_error"]),
        "review_volume": _rate(1.0 - best["coverage"]),
        "rule": "max coverage with accepted error <= target; tie -> higher tau",
    }


def select_threshold_crc(
    confidences: np.ndarray, y: np.ndarray, target: float = 0.05, z: float = 1.96
) -> dict:
    """Largest coverage whose accepted-error Wilson upper bound is at most the target.

    v1 `select_threshold` keeps the point estimate under the target; this variant keeps the
    interval bound under it, so the published v1 path is unchanged.
    """
    candidates = np.round(np.arange(0.0, 1.0 + TAU_STEP / 2, TAU_STEP), 4)
    best = None
    for tau in candidates:
        accepted = confidences >= tau
        count = int(accepted.sum())
        if count == 0:
            continue
        errors = int((~y[accepted]).sum())
        interval = wilson_interval(errors, count, z=z)
        upper = interval[1] if interval else 1.0
        if upper <= target + 1e-12:
            coverage = count / len(confidences)
            more_coverage = best is None or coverage > best["coverage"] + 1e-12
            same_coverage_higher_tau = (
                best is not None and abs(coverage - best["coverage"]) <= 1e-12 and tau > best["tau"]
            )
            if more_coverage or same_coverage_higher_tau:
                best = {"tau": float(tau), "coverage": coverage, "upper": upper, "errors": errors}
    if best is None:
        return {
            "target": target,
            "tau": 1.0,
            "feasible": False,
            "coverage": 0.0,
            "accepted_error": None,
            "wilson_upper": None,
            "review_volume": 1.0,
            "rule": "no candidate kept the Wilson upper bound under the target; fallback tau=1.0",
        }
    return {
        "target": target,
        "tau": best["tau"],
        "feasible": True,
        "coverage": _rate(best["coverage"]),
        "accepted_error": _rate(
            best["errors"] / max(1, round(best["coverage"] * len(confidences)))
        ),
        "wilson_upper": _rate(best["upper"]),
        "review_volume": _rate(1.0 - best["coverage"]),
        "rule": "max coverage with Wilson upper bound <= target; tie -> higher tau",
    }


def routing_metrics(probabilities: np.ndarray, y: np.ndarray, tau: float) -> dict:
    confidence = probabilities.max(axis=1)
    accepted = confidence >= tau
    coverage = float(accepted.mean())
    if not accepted.any():
        return {
            "tau": _rate(tau),
            "coverage": 0.0,
            "accepted_error": None,
            "accepted_error_exact": None,
            "review_volume": 1.0,
            "accepted_records": 0,
            "accepted_error_count": 0,
            "error_wilson95": None,
            "error_wilson95_exact": None,
        }
    correct = probabilities.argmax(axis=1) == y
    errors = int((~correct[accepted]).sum())
    exact_error = errors / int(accepted.sum())
    exact_interval = wilson_interval(errors, int(accepted.sum()))
    return {
        "tau": _rate(tau),
        "coverage": _rate(coverage),
        "accepted_error": _rate(exact_error),
        "accepted_error_exact": exact_error,
        "review_volume": _rate(1.0 - coverage),
        "accepted_records": int(accepted.sum()),
        "accepted_error_count": errors,
        "error_wilson95": [_rate(value) for value in exact_interval or ()],
        "error_wilson95_exact": list(exact_interval or ()),
    }


QUEUE_STRATEGIES = ("confidence", "random", "confidence_desc")


def _queue(values: np.ndarray, ids: list[str], strategy: str, size: int, seed: int) -> np.ndarray:
    if strategy == "random":
        rng = np.random.default_rng(seed)
        return rng.choice(len(values), size=size, replace=False)
    if strategy == "confidence_desc":
        order = np.lexsort((np.asarray(ids), -values))
        return order[:size]
    order = np.lexsort((np.asarray(ids), values))
    return order[:size]


def held_back_review(confidences: np.ndarray, correct: np.ndarray, tau: float) -> dict:
    """Staffing choices inside the records rejected by one frozen threshold."""
    held = np.flatnonzero(confidences < tau)
    order = np.lexsort((held, confidences[held]))
    ordered = held[order]
    held_errors = int((~correct[ordered]).sum())
    total_errors = int((~correct).sum())
    total = len(confidences)
    sizes = [0, *sorted({size for size in (100, 200, len(ordered)) if 0 < size <= len(ordered)})]

    def row(size: int) -> dict:
        captured = int((~correct[ordered[:size]]).sum()) if size else 0
        residual = total_errors - captured
        return {
            "review_size": size,
            "held_back_errors_captured": captured,
            "residual_error_count": residual,
            "residual_error_rate": _rate(residual / total),
            "assumption": "hypothetical perfect correction of opened records; not a measured reviewer",
        }

    return {
        "held_back_count": int(len(ordered)),
        "held_back_error_count": held_errors,
        "accepted_error_count": total_errors - held_errors,
        "rows": [row(size) for size in sizes],
    }


def review_budget_metrics(
    confidences: np.ndarray,
    correct: np.ndarray,
    ids: list[str],
    budgets=BUDGETS,
    seed: int = SPLIT_SEED,
    strategies: tuple[str, ...] = QUEUE_STRATEGIES,
    strategy_values: dict[str, np.ndarray] | None = None,
) -> list[dict]:
    total = len(confidences)
    total_errors = int((~correct).sum())
    if total_errors == 0:
        raise ValueError("Review-budget diagnostics need at least one model error")
    results = []
    for position, budget in enumerate(budgets):
        size = max(1, int(round(budget * total)))
        entry = {"budget": _rate(budget), "queue_size": size, "total_errors": total_errors}
        for strategy in strategies:
            if strategy == "random":
                captured = [
                    float(
                        (
                            ~correct[
                                _queue(
                                    confidences,
                                    ids,
                                    "random",
                                    size,
                                    seed + 7919 * (position + 1) + draw,
                                )
                            ]
                        ).sum()
                    )
                    / total_errors
                    for draw in range(RANDOM_DRAWS)
                ]
                capture = float(np.mean(captured))
                entry["random_draws"] = [_rate(value) for value in captured]
                entry["random_expected"] = _rate(size / total)
            else:
                index = _queue(confidences, ids, strategy, size, seed)
                capture = float((~correct[index]).sum()) / total_errors
                entry[f"{strategy}_queue_error_rate"] = _rate(1.0 - float(correct[index].mean()))
            captured_errors = capture * total_errors
            entry[f"{strategy}_capture"] = _rate(capture)
            entry[f"{strategy}_lift_vs_random"] = _rate(capture / (size / total))
            entry[f"{strategy}_oracle_residual_error_rate"] = _rate(
                (total_errors - captured_errors) / total
            )
        results.append(entry)
    return results


def risk_coverage_curve(
    probabilities: np.ndarray, y: np.ndarray, points: int = CURVE_POINTS
) -> dict:
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y
    order = np.lexsort((np.arange(len(confidence)), -confidence))
    ordered_correct = correct[order]
    cumulative_errors = np.cumsum(~ordered_correct)
    sizes = np.unique(np.linspace(1, len(confidence), points).astype(int))
    coverage = sizes / len(confidence)
    risk = cumulative_errors[sizes - 1] / sizes
    return {
        "coverage": [_rate(value) for value in coverage],
        "risk": [_rate(value) for value in risk],
        "always_auto_error": _rate(1.0 - correct.mean()),
    }


def _logits_and_labels(
    pipeline: Pipeline, texts: list[str], labels: list[str], vocabulary: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    logits = decision_logits(pipeline, texts, labels)
    index = {label: position for position, label in enumerate(labels)}
    return logits, np.asarray([index[label] for label in vocabulary], dtype=int)


def evaluate(
    data_dir: Path,
    manifest_path: Path,
    *,
    verbose: bool = True,
    split_seed: int = SPLIT_SEED,
    rules: tuple[str, ...] = ("point",),
) -> tuple[dict, Pipeline, list[str], float]:
    manifest = load_manifest(manifest_path)
    train_texts, train_labels, vocabulary, test_texts, test_labels = load_dataset(
        data_dir, manifest
    )
    split = split_partitions(train_labels, split_seed)
    fit_texts = [train_texts[i] for i in split["fit"]]
    fit_labels = [train_labels[i] for i in split["fit"]]
    pipeline = build_pipeline()
    started = time.perf_counter()
    pipeline.fit(fit_texts, fit_labels)
    labels = [str(label) for label in pipeline.classes_]
    if labels != vocabulary:
        raise ValueError("Classifier classes do not match the sorted BANKING77 vocabulary")

    def partition(texts: list[str], raw_labels: list[str]) -> tuple[np.ndarray, np.ndarray]:
        return _logits_and_labels(pipeline, texts, labels, raw_labels)

    calibration_logits, calibration_y = partition(
        [train_texts[i] for i in split["calibration"]],
        [train_labels[i] for i in split["calibration"]],
    )
    policy_logits, policy_y = partition(
        [train_texts[i] for i in split["policy"]],
        [train_labels[i] for i in split["policy"]],
    )
    test_logits, test_y = partition(test_texts, test_labels)

    temperature = fit_temperature(calibration_logits, calibration_y)
    if verbose:
        print(f"fitted temperature: {temperature:.4f}")

    def block(logits: np.ndarray, y: np.ndarray) -> dict:
        return {
            "raw": calibration_metrics(softmax(np.clip(logits, -60.0, 60.0), axis=1), y),
            "temperature": calibration_metrics(temperature_probabilities(logits, temperature), y),
        }

    policy_probabilities = temperature_probabilities(policy_logits, temperature)
    test_probabilities = temperature_probabilities(test_logits, temperature)
    policy_confidence = policy_probabilities.max(axis=1)
    test_confidence = test_probabilities.max(axis=1)
    policy_correct = policy_probabilities.argmax(axis=1) == policy_y
    test_correct = test_probabilities.argmax(axis=1) == test_y

    primary = select_threshold(policy_confidence, policy_correct, ACCEPTED_ERROR_TARGET)
    sensitivity = select_threshold(policy_confidence, policy_correct, SENSITIVITY_TARGET)
    crc_rule = select_threshold_crc(policy_confidence, policy_correct, ACCEPTED_ERROR_TARGET)

    test_ids = [f"test-{index:05d}" for index in range(len(test_confidence))]
    result = {
        "schema": SCHEMA,
        "protocol": {
            "document": "docs/reviewflow/BENCHMARK_PROTOCOL.md",
            "protocol_commit": "6dfde08e0c8481ae9994a10323c6a5574fc8b654",
            "protocol_sha256": protocol_body_digest(PROTOCOL_PATH.read_text(encoding="utf-8")),
            "protocol_digest_rule": "sha256 of body excluding Status: lines",
            "model_seed": MODEL_SEED,
            "fit_share": FIT_SHARE,
            "calibration_share": CAL_SHARE,
            "policy_share": POLICY_SHARE,
            "split_seed": split_seed,
            **({} if rules == ("point",) else {"rules": list(rules)}),
            "accepted_error_target": ACCEPTED_ERROR_TARGET,
            "sensitivity_target": SENSITIVITY_TARGET,
            "budgets": list(BUDGETS),
        },
        "dataset": manifest,
        "partitions": {
            "fit": int(len(split["fit"])),
            "calibration": int(len(split["calibration"])),
            "policy": int(len(split["policy"])),
            "test": int(len(test_y)),
        },
        "model": {
            "id": "banking77-tfidf-logreg",
            "version": "0.1.0",
            "pipeline": "tfidf(word 1-2, sublinear, min_df=2) + tfidf(char_wb 3-5, sublinear, min_df=2) + logistic_regression(C=4, max_iter=2000)",
            "labels": len(labels),
            "temperature": _rate(temperature, 6),
            "fit_seconds": _rate(time.perf_counter() - started, 3),
        },
        "always_auto": {
            "calibration": block(calibration_logits, calibration_y),
            "policy": block(policy_logits, policy_y),
            "test": block(test_logits, test_y),
        },
        "threshold": {
            "selected_on": "policy",
            "primary": {
                **primary,
                "policy": routing_metrics(policy_probabilities, policy_y, primary["tau"]),
                "test": routing_metrics(test_probabilities, test_y, primary["tau"]),
                "held_back_review": held_back_review(test_confidence, test_correct, primary["tau"]),
            },
            "sensitivity": {
                **sensitivity,
                "policy": routing_metrics(policy_probabilities, policy_y, sensitivity["tau"]),
                "test": routing_metrics(test_probabilities, test_y, sensitivity["tau"]),
            },
            **(
                {
                    "crc_rule": {
                        **crc_rule,
                        "policy": routing_metrics(policy_probabilities, policy_y, crc_rule["tau"]),
                        "test": routing_metrics(test_probabilities, test_y, crc_rule["tau"]),
                        "held_back_review": held_back_review(
                            test_confidence, test_correct, crc_rule["tau"]
                        ),
                    }
                }
                if "crc" in rules
                else {}
            ),
        },
        "review_budget": {
            "oracle_note": (
                "The oracle residual error rate assumes a hypothetical perfect reviewer who "
                "corrects every queued record. It is an upper bound, not a measured human result."
            ),
            "test": review_budget_metrics(test_confidence, test_correct, test_ids),
        },
        "risk_coverage": risk_coverage_curve(test_probabilities, test_y),
        "runtime": library_versions(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return result, pipeline, labels, temperature


def build_model_metadata(result: dict, labels: list[str], temperature: float) -> dict:
    test = result["always_auto"]["test"]["temperature"]
    primary = result["threshold"]["primary"]
    return {
        "id": "banking77-tfidf-logreg",
        "version": "0.1.0",
        "temperature": temperature,
        "labels": labels,
        "dataset": {
            "name": result["dataset"]["dataset"],
            "license": result["dataset"]["license"],
            "commit": result["dataset"]["commit"],
            "files": {
                name: {"sha256": entry["sha256"], "rows": entry.get("rows")}
                for name, entry in result["dataset"]["files"].items()
            },
            "split_seed": result["protocol"]["split_seed"],
            "partitions": result["partitions"],
        },
        "training_scope": (
            "BANKING77 official train only: vectorizer and classifier on the fit partition, "
            "temperature on the calibration partition, threshold on the policy partition. "
            "The official test split was evaluated once after those choices were frozen."
        ),
        "evaluation": {
            "test_accuracy": test["accuracy"],
            "test_error_rate": test["error_rate"],
            "test_ece": test["ece"],
            "test_nll": test["nll"],
            "accepted_error_target": primary["target"],
            "tau": primary["tau"],
            "coverage_at_tau": primary["coverage"],
            "accepted_error_at_tau": primary["accepted_error"],
        },
        "limitations": [
            "77 in-domain banking intents; not urgency, department truth or a banking decision.",
            "Small TF-IDF baseline, not a state-of-the-art claim.",
            "No human review traces, timestamps or costs: no deferral or human-performance claim.",
            "Scores are temperature-scalibrated on a held-out split, not guaranteed for new domains.",
        ],
    }


def save_outputs(
    out_dir: Path, result: dict, pipeline: Pipeline, labels: list[str], temperature: float
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    evaluation_bytes = _json_bytes(result)
    (out_dir / "evaluation.json").write_bytes(evaluation_bytes)
    model = TextModel(pipeline, labels, build_model_metadata(result, labels, temperature))
    model_path = out_dir / "model"
    if model_path.exists():
        shutil.rmtree(model_path)
    model_path = model.save(model_path, attachments={"evaluation.json": evaluation_bytes})
    manifest = {
        "evaluation": {
            "path": "artifacts/reviewflow/benchmark/evaluation.json",
            "sha256": sha256_file(out_dir / "evaluation.json"),
        },
        "model_manifest": {
            "path": "artifacts/reviewflow/benchmark/model/manifest.json",
            "sha256": sha256_file(model_path / "manifest.json"),
        },
    }
    (out_dir / "artifacts.json").write_bytes(_json_bytes(manifest))
    return manifest


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")


def summary_lines(result: dict) -> list[str]:
    auto = result["always_auto"]["test"]
    raw, calibrated = auto["raw"], auto["temperature"]
    primary = result["threshold"]["primary"]
    sensitivity = result["threshold"]["sensitivity"]
    lines = [
        "BANKING77 / ReviewFlow frozen evaluation",
        f"  partitions: {result['partitions']}",
        f"  temperature: {result['model']['temperature']}",
        f"  test always-auto: error {calibrated['error_rate']:.2%}, "
        f"ECE {raw['ece']:.4f} -> {calibrated['ece']:.4f}, "
        f"NLL {raw['nll']:.4f} -> {calibrated['nll']:.4f}",
        f"  primary target {primary['target']:.0%}: tau {primary['tau']}, "
        f"coverage {primary['test']['coverage']:.2%}, "
        f"accepted error {primary['test']['accepted_error']:.2%}",
        f"  sensitivity target {sensitivity['target']:.0%}: tau {sensitivity['tau']}, "
        f"coverage {sensitivity['test']['coverage']:.2%}, "
        f"accepted error {sensitivity['test']['accepted_error']:.2%}",
    ]
    for entry in result["review_budget"]["test"]:
        lines.append(
            f"  budget {entry['budget']:.0%}: confidence queue captures "
            f"{entry['confidence_capture']:.2%} of model errors (random {entry['random_expected']:.2%}, "
            f"lift {entry['confidence_lift_vs_random']:.2f}x), "
            f"queue error rate {entry['confidence_queue_error_rate']:.2%}"
        )
    return lines


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "docs/reviewflow/BENCHMARK_PROTOCOL.md"


def protocol_body_digest(text: str) -> str:
    """Hash the protocol body while allowing its status line to name a later tag."""
    body = "".join(
        line for line in text.splitlines(keepends=True) if not line.startswith("Status:")
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def verify_results(path: Path) -> dict:
    """Check internal consistency. This does not re-download data or retrain the model."""
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    test = result["threshold"]["primary"]["test"]
    review = result["threshold"]["primary"]["held_back_review"]
    # The TF-IDF result stores raw/temperature siblings; the transformer stores one block.
    block = result["always_auto"]["test"]
    block = block.get("temperature", block)
    interval = test["error_wilson95_exact"]
    if (
        abs(test["accepted_error_count"] / test["accepted_records"] - test["accepted_error_exact"])
        > 1e-12
    ):
        raise ValueError("Accepted error does not match its count")
    recomputed = wilson_interval(test["accepted_error_count"], test["accepted_records"])
    if recomputed is None or any(
        abs(left - right) > 1e-12 for left, right in zip(interval, recomputed, strict=True)
    ):
        raise ValueError("Stored Wilson interval does not match the accepted-error count")
    if review["held_back_count"] + test["accepted_records"] != block["records"]:
        raise ValueError("Held-back and accepted counts do not cover the test split")
    if review["held_back_error_count"] + review["accepted_error_count"] != block["error_count"]:
        raise ValueError("Held-back and accepted errors do not cover all model errors")
    return {
        "path": str(path),
        "tau": test["tau"],
        "accepted_records": test["accepted_records"],
        "accepted_error_count": test["accepted_error_count"],
        "wilson_upper_exact": interval[1],
        "held_back_count": review["held_back_count"],
        "held_back_error_count": review["held_back_error_count"],
        "consistent": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--summary", type=Path, help="Optional path for a text summary")
    args = parser.parse_args(argv)
    result, pipeline, labels, temperature = evaluate(args.data, args.manifest)
    outputs = save_outputs(args.out, result, pipeline, labels, temperature)
    lines = summary_lines(result)
    for line in lines:
        print(line)
    print(f"  evaluation: {args.out / 'evaluation.json'}")
    print(f"  hashes: {json.dumps(outputs['evaluation']['sha256'])}")
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
