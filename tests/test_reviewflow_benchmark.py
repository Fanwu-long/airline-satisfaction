from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from reviewflow import benchmark


def two_class_rows(confidence: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Top class is always index 0; true class is 0 when correct, 1 when wrong."""
    return np.column_stack((confidence, 1.0 - confidence)), (~correct).astype(int)


def test_calibration_metrics_on_perfect_probabilities_are_zero():
    y = np.array([0, 1, 0, 1])
    probabilities = np.array(
        [[0.999999, 1e-6], [1e-6, 0.999999], [0.999999, 1e-6], [1e-6, 0.999999]]
    )
    metrics = benchmark.calibration_metrics(probabilities, y)
    assert metrics["accuracy"] == 1.0
    assert metrics["error_rate"] == 0.0
    assert metrics["nll"] < 1e-3
    assert metrics["ece"] < 1e-3
    assert metrics["error_count"] == 0
    assert sum(bin_["count"] for bin_ in metrics["bins"]) == len(y)


def test_calibration_metrics_detects_overconfidence():
    y = np.array([0, 1, 0, 1])
    # Always 0.95 confident, only half correct -> ECE about 0.45.
    probabilities = np.array([[0.95, 0.05], [0.05, 0.95], [0.95, 0.05], [0.05, 0.95]])
    overconfident = probabilities.copy()
    overconfident[1] = overconfident[0]
    overconfident[3] = overconfident[2]
    metrics = benchmark.calibration_metrics(overconfident, y)
    assert metrics["accuracy"] == 0.5
    assert metrics["ece"] == pytest.approx(0.45, abs=0.01)
    assert metrics["mean_confidence"] == pytest.approx(0.95, abs=1e-6)


def test_select_threshold_finds_largest_coverage_under_target():
    # Confidences 0..0.99, error concentrated in the low-confidence rows.
    confidence = np.linspace(0.0, 0.99, 100)
    correct = confidence >= 0.30  # rows below 0.30 are errors
    selection = benchmark.select_threshold(confidence, correct, target=0.10)
    assert selection["feasible"] is True
    accepted = confidence >= selection["tau"]
    assert 1.0 - correct[accepted].mean() <= 0.10 + 1e-12
    assert selection["tau"] == pytest.approx(0.23)
    assert selection["coverage"] == pytest.approx(0.77)
    assert accepted.mean() == pytest.approx(0.77)


def test_select_threshold_falls_back_when_target_infeasible():
    confidence = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([False, False, True, False])
    selection = benchmark.select_threshold(confidence, correct, target=0.01)
    assert selection["feasible"] is False
    assert selection["tau"] == 1.0
    assert selection["coverage"] == 0.0
    assert selection["accepted_error"] is None


def test_routing_metrics_reports_coverage_error_and_interval():
    confidence = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    correct = np.array([True, True, False, True, True])
    probabilities, y = two_class_rows(confidence, correct)
    metrics = benchmark.routing_metrics(probabilities, y, tau=0.7)
    assert metrics["accepted_records"] == 3
    assert metrics["coverage"] == pytest.approx(0.6)
    assert metrics["accepted_error"] == pytest.approx(1 / 3, abs=1e-4)
    assert metrics["review_volume"] == pytest.approx(0.4)
    low, high = metrics["error_wilson95"]
    assert low <= metrics["accepted_error"] <= high
    empty = benchmark.routing_metrics(probabilities, y, tau=1.0)
    assert empty["accepted_records"] == 0 and empty["accepted_error"] is None


def test_review_budget_diagnostics_favour_confidence_queue():
    confidence = np.concatenate([np.linspace(0.05, 0.19, 20), np.linspace(0.5, 0.95, 80)])
    correct = np.ones(100, dtype=bool)
    correct[:20] = False  # every error sits in the 20 least confident records
    ids = [f"r-{index:03d}" for index in range(100)]
    results = benchmark.review_budget_metrics(confidence, correct, ids, budgets=(0.10,))
    entry = results[0]
    assert entry["queue_size"] == 10
    assert entry["total_errors"] == 20
    assert entry["confidence_capture"] == pytest.approx(0.5)
    assert entry["confidence_lift_vs_random"] == pytest.approx(5.0)
    assert entry["confidence_queue_error_rate"] == pytest.approx(1.0)
    assert entry["random_expected"] == pytest.approx(0.10)
    assert entry["confidence_desc_capture"] == pytest.approx(0.0)
    # Perfect review of the queue removes half of all errors (hypothetical oracle line).
    assert entry["confidence_oracle_residual_error_rate"] == pytest.approx(0.10)


def test_review_budget_requires_at_least_one_error():
    with pytest.raises(ValueError, match="at least one model error"):
        benchmark.review_budget_metrics(
            np.array([0.9, 0.8]), np.array([True, True]), ["a", "b"], budgets=(0.5,)
        )


def test_risk_coverage_curve_is_monotone_by_construction():
    confidence = np.linspace(0.5, 0.999, 200)
    correct = confidence > 0.75
    probabilities, y = two_class_rows(confidence, correct)
    curve = benchmark.risk_coverage_curve(probabilities, y, points=40)
    assert len(curve["coverage"]) == len(curve["risk"]) == 40
    assert curve["coverage"][-1] == pytest.approx(1.0)
    assert curve["risk"][-1] == pytest.approx(curve["always_auto_error"])
    assert curve["always_auto_error"] == pytest.approx(1.0 - correct.mean())


def test_wilson_interval_bounds_and_contains_estimate():
    assert benchmark.wilson_interval(0, 10)[0] == 0.0
    assert benchmark.wilson_interval(10, 10)[1] == 1.0
    low, high = benchmark.wilson_interval(3, 10)
    assert low < 0.3 < high
    assert benchmark.wilson_interval(1, 0) is None


def test_split_partitions_are_deterministic_and_disjoint():
    labels = [f"label-{index % 7}" for index in range(700)]
    first = benchmark.split_partitions(labels)
    second = benchmark.split_partitions(labels)
    for name in ("fit", "calibration", "policy"):
        np.testing.assert_array_equal(first[name], second[name])
    combined = np.concatenate([first["fit"], first["calibration"], first["policy"]])
    assert len(combined) == len(labels)
    assert len(set(combined.tolist())) == len(labels)
    assert len(first["fit"]) == pytest.approx(len(labels) * benchmark.FIT_SHARE, rel=0.02)


def _write_dataset(root: Path, labels: list[str], rows: int, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    vocabulary = [f"word{index}" for index in range(40)]
    root.mkdir(parents=True, exist_ok=True)
    (root / "categories.json").write_text(json.dumps(labels), encoding="utf-8")
    files = {}
    for name, count in (("train.csv", rows), ("test.csv", max(30, rows // 3))):
        path = root / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["text", "category"])
            for index in range(count):
                # Text is uninformative: guarantees model errors for the diagnostics path.
                words = " ".join(rng.choice(vocabulary, size=6))
                writer.writerow([f"{words} {index}", labels[index % len(labels)]])
        files[name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
            "rows": count,
        }
    files["categories.json"] = {
        "sha256": hashlib.sha256((root / "categories.json").read_bytes()).hexdigest(),
        "size_bytes": (root / "categories.json").stat().st_size,
    }
    manifest = {
        "dataset": "BANKING77",
        "license": "CC-BY-4.0",
        "commit": "0" * 40,
        "files": files,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_end_to_end_evaluation_on_synthetic_pinned_dataset(tmp_path, monkeypatch):
    labels = ["intent_a", "intent_b", "intent_c", "intent_d"]
    rows = 200
    monkeypatch.setattr(benchmark, "DATASET_LABELS", len(labels))
    monkeypatch.setattr(benchmark, "EXPECTED_ROWS", {"train.csv": rows, "test.csv": rows // 3})
    data_dir = tmp_path / "data"
    manifest = _write_dataset(data_dir, labels, rows)
    manifest_path = tmp_path / "sources.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result, pipeline, fitted_labels, temperature = benchmark.evaluate(
        data_dir, manifest_path, verbose=False
    )
    assert fitted_labels == labels
    assert temperature > 0
    assert (
        result["partitions"]["fit"]
        + result["partitions"]["calibration"]
        + result["partitions"]["policy"]
        == rows
    )
    assert result["partitions"]["test"] == rows // 3
    assert result["always_auto"]["test"]["temperature"]["records"] == rows // 3
    assert 0.0 <= result["always_auto"]["test"]["temperature"]["error_rate"] <= 1.0
    assert result["threshold"]["selected_on"] == "policy"
    assert result["risk_coverage"]["coverage"][-1] == pytest.approx(1.0)
    assert len(result["review_budget"]["test"]) == len(benchmark.BUDGETS)
    json.dumps(result, allow_nan=False)

    outputs = benchmark.save_outputs(tmp_path / "out", result, pipeline, labels, temperature)
    assert Path(tmp_path / "out" / "evaluation.json").is_file()
    assert (tmp_path / "out" / "model" / "manifest.json").is_file()
    assert len(outputs["evaluation"]["sha256"]) == 64


def test_load_dataset_rejects_tampered_file(tmp_path):
    labels = ["intent_a", "intent_b"]
    manifest = _write_dataset(tmp_path, labels, 40)
    (tmp_path / "train.csv").write_text("text,category\nx,intent_a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Pinned dataset file changed"):
        benchmark.load_dataset(tmp_path, manifest)
