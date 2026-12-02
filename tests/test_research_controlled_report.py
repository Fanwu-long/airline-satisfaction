from __future__ import annotations

import copy
import csv
import json
import re
from html.parser import HTMLParser

import numpy as np
import pytest

from airline_satisfaction.research.controlled_report import (
    ARMS,
    POLICIES,
    REVIEW_COSTS,
    SCENARIOS,
    _aggregate,
    _html_table,
    _json_script,
    _recompute_policy,
    _validate_pair,
    _validate_runs,
    build_report,
    paired_loss_intervals,
)
from airline_satisfaction.research.quality import matched_confidence_diagnostic, policy_metrics
from airline_satisfaction.research.reliability import (
    conformal_metrics,
    fit_conformal,
    probability_metrics,
)


@pytest.fixture
def synthetic_run(tmp_path):
    """Saved arrays and a tiny pilot-compatible schema, with no estimator training."""
    root = tmp_path / "run"
    root.mkdir()
    y = np.array([0, 1, 0, 1])
    p_cal = np.array([0.1, 0.3, 0.5, 0.9])
    config = {
        "arms": list(ARMS),
        "training_seeds": [42],
        "alphas": [0.25],
        "gate": {
            "nominal_confidence_coverage": 0.9,
            "max_missing_ratings": 2,
            "review_costs": list(REVIEW_COSTS),
        },
    }
    summary = {
        "protocol": "synthetic-controlled-test",
        "config": config,
        "config_sha256": "test-config-hash",
        "environment": {"python": "test"},
        "data_manifest": {"source_train_sha256": "test-source-hash", "limitations": []},
        "runs": [],
    }
    for i, arm in enumerate(ARMS):
        directory = root / f"{arm}_42"
        directory.mkdir()
        models = {
            method: fit_conformal(y, p_cal, method=method, alpha=0.25) for method in ("lac", "aps")
        }
        evaluation = {
            "selected_probability_calibrator": "identity",
            "calibrator_tune_log_loss": {"identity": 0.5},
            "confidence_cutoffs": {"0.9": 0.7},
            "conformal_quantiles": {
                method + "_alpha0.25": {"quantile": model.quantile}
                for method, model in models.items()
            },
            "scenarios": {},
        }
        decisions = {
            "threshold": 0.7,
            "nominal_tune_acceptance": 0.9,
            "max_missing_ratings": 2,
            "scenarios": {},
        }
        arrays = {
            "y_test": y,
            "y_conformal_calibration": y,
            "selected_conformal_calibration": p_cal,
        }
        saved_masks = {"y": y}
        for scenario in SCENARIOS:
            p = np.array([0.1, 0.2, 0.5, 0.8]) + 0.01 * i
            quality = {
                "clean": [True, True, True, True],
                "missing_10pct": [True, True, False, True],
                "missing_30pct": [False, True, False, False],
                "digital_ratings_outage": [False, False, False, False],
            }[scenario]
            masks = {
                "force_all": np.ones(4, dtype=bool),
                "confidence_only": np.maximum(p, 1 - p) >= 0.7,
                "quality_only": np.array(quality, dtype=bool),
                "review_all": np.zeros(4, dtype=bool),
            }
            masks["quality_and_confidence"] = masks["quality_only"] & masks["confidence_only"]
            evaluation["scenarios"][scenario] = {
                "selected_metrics": probability_metrics(y, p),
                "raw_metrics": probability_metrics(y, p),
                "prediction_ms_per_row": 0.01,
                "conformal": {
                    method + "_alpha0.25": conformal_metrics(y, model.predict_sets(p))
                    for method, model in models.items()
                },
            }
            decisions["scenarios"][scenario] = {
                "policies": {policy: policy_metrics(y, p, masks[policy]) for policy in POLICIES},
                "matched_confidence_diagnostic": matched_confidence_diagnostic(
                    y, p, int(masks["quality_and_confidence"].sum())
                ),
                "group_decisions": {
                    "Class": {"All": policy_metrics(y, p, masks["quality_and_confidence"])}
                },
            }
            arrays[scenario + "_selected"] = p
            arrays[scenario + "_raw"] = p
            saved_masks.update({scenario + "__" + policy: mask for policy, mask in masks.items()})
        np.savez_compressed(directory / "predictions.npz", **arrays)
        np.savez_compressed(directory / "decisions.npz", **saved_masks)
        summary["runs"].append(
            {
                "arm": arm,
                "model": arm.split("_")[0],
                "seed": 42,
                "fit": {"fit_seconds": 0.0},
                "evaluation": evaluation,
                "decisions": decisions,
            }
        )
    (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return root, summary


def test_independent_policy_counts_costs_and_empty_acceptance():
    y, p = np.array([0, 1, 0, 1]), np.array([0.8, 0.2, 0.1, 0.9])
    result = _recompute_policy(y, p, np.array([True, True, False, False]))
    assert result["accepted_errors"] == 2
    assert result["accepted_count"] == result["review_count"] == 2
    assert result["coverage"] == result["review_fraction"] == 0.5
    assert result["accepted_error"] == 1
    assert result["accepted_errors_per_1000"] == result["reviews_per_1000"] == 500
    assert result["cost_per_record"]["0.2"] == pytest.approx(0.6)
    assert result["missed_non_satisfied_accepted_count"] == 1
    empty = _recompute_policy(y, p, np.zeros(4, dtype=bool))
    assert empty["accepted_error"] is None
    assert empty["accepted_errors"] == 0
    assert empty["review_fraction"] == 1
    assert empty["cost_per_record"] == {str(c): c for c in REVIEW_COSTS}


@pytest.mark.parametrize(
    "y,p",
    [
        ([0, 1], [[0.1], [0.9]]),
        ([[0, 1]], [0.1, 0.9]),
        ([0, 2], [0.1, 0.9]),
        ([0, 1], [0.1]),
        ([0, 1], [0.1, np.nan]),
        ([0, 1], [-0.1, 0.9]),
        ([], []),
    ],
)
def test_probability_shape_and_values_are_not_silently_repaired(y, p):
    with pytest.raises(ValueError):
        _validate_pair(np.asarray(y), np.asarray(p))


@pytest.mark.parametrize("mask", [[1, 0], [[True], [False]], [True]])
def test_nonboolean_or_misaligned_masks_rejected(mask):
    with pytest.raises(ValueError, match="boolean vector"):
        _recompute_policy(np.array([0, 1]), np.array([0.2, 0.8]), np.asarray(mask))


def test_aggregation_keeps_undefined_sd_and_denominators():
    rows = [{"arm": "a", "seed": s, "risk": v} for s, v in enumerate((None, 0.2, 0.4))]
    row = _aggregate(rows, ("arm",))[0]
    assert row["risk_mean"] == pytest.approx(0.3)
    assert row["risk_std"] == pytest.approx(np.std([0.2, 0.4], ddof=1))
    assert row["risk_n_defined"] == 2
    assert row["n_seeds"] == 3
    empty = _aggregate([{"arm": "a", "seed": 42, "risk": None}], ("arm",))[0]
    assert empty["risk_mean"] is empty["risk_std"] is None
    assert empty["risk_n_defined"] == 0
    single = _aggregate([{"arm": "a", "seed": 42, "risk": 0.2}], ("arm",))[0]
    assert single["risk_std"] is None


def test_bootstrap_averages_losses_not_predictions_and_pairs_rows():
    arrays = {}
    y = np.array([0, 1])
    for arm in ARMS:
        for seed, plain in ((42, [0.1, 0.9]), (43, [0.9, 0.1])):
            p = np.array([0.4, 0.6] if arm.endswith("augmented") else plain)
            arrays[f"{arm}_{seed}"] = {"y_test": y, **{s + "_selected": p for s in SCENARIOS}}
    rows = paired_loss_intervals(arrays, [42, 43], iterations=20)
    assert len(rows) == 16
    brier = next(r for r in rows if r["metric"] == "brier")
    # Mean per-seed loss delta is .16 - .41 = -.25; an ensemble would give -.09.
    assert brier["augmented_minus_plain"] == pytest.approx(-0.25)
    assert brier["paired_row_bootstrap_95pct_low"] == pytest.approx(-0.25)
    assert rows == paired_loss_intervals(arrays, [42, 43], iterations=20)
    arrays["tabm_augmented_43"]["y_test"] = y[::-1]
    with pytest.raises(AssertionError, match="label/order mismatch"):
        paired_loss_intervals(arrays, [42, 43], iterations=2)


def test_html_text_and_script_data_escape_injection():
    malicious = '</script><script>alert("&")</script>\u2028'
    encoded = _json_script({"value": malicious})
    assert "<" not in encoded
    assert "&" not in encoded
    assert json.loads(encoded)["value"] == malicious
    table = _html_table([{"<field>": malicious, "risk": None}], "<title>")
    assert "<script>" not in table
    assert "&lt;script&gt;" in table
    assert "<td>NA</td>" in table


class _DocumentAudit(HTMLParser):
    def __init__(self):
        super().__init__()
        self.external = []
        self.images = 0
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids
            self.ids.add(attrs["id"])
        if tag == "img":
            self.images += 1
            assert attrs["src"].startswith("data:image/png;base64,")
        for key in ("href", "src"):
            if attrs.get(key, "").startswith(("http:", "https:", "//")):
                self.external.append(attrs[key])


def test_build_verifies_arrays_and_exports_complete_offline_report(synthetic_run, tmp_path):
    root, summary = synthetic_run
    before = copy.deepcopy(summary)
    output = tmp_path / "report"
    result = build_report(root, output)
    assert summary == before
    assert result["verification"]["metric_and_quantile_checks"] == 4 * 4 * (5 + 2 * 3)
    assert result["verification"]["decision_scalar_checks"] > 1000
    assert result["verification"]["passed"] is True
    assert len(result["source_hashes"]["artifacts_sha256"]) == 8
    assert len(result["tables"]["performance"]) == 16
    assert len(result["tables"]["policies"]) == 80
    assert len(result["tables"]["costs"]) == 320
    assert len(result["tables"]["matched"]) == 16
    assert len(result["tables"]["groups_source_reported"]) == 16
    assert {p.name for p in output.iterdir()} == set(result["files"])
    assert json.loads((output / "metrics.json").read_text()) == result
    for row in result["tables"]["matched"]:
        if row["scenario"] == "digital_ratings_outage":
            assert row["accepted_count_mean"] == 0
            assert row["joint_accepted_error_mean"] is None
            assert row["matched_accepted_error_mean"] is None
            assert row["random_expected_accepted_error_mean"] is None
            assert row["joint_minus_matched_accepted_error_mean"] is None
            assert row["review_fraction_mean"] == 1
    with (output / "policies.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 80
    assert all(r["accepted_error_mean"] == "NA" for r in rows if r["policy"] == "review_all")
    html = (output / "evidence.html").read_text(encoding="utf-8")
    audit = _DocumentAudit()
    audit.feed(html)
    assert audit.images == 2
    assert audit.external == []
    assert "Passenger Experience Reliability" in html
    assert "100% review" in html
    assert "@@" not in html
    assert "innerHTML" not in html
    data = re.search(
        r'<script type="application/json" id="evidence-data">(.*?)</script>', html, re.S
    )
    assert len(json.loads(data.group(1))["policies"]) == 80
    for image in ("controlled_performance.png", "decision_tradeoffs.png"):
        assert (output / image).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("target", ["cost", "null", "performance"])
def test_tampered_summary_fails_before_creating_outputs(synthetic_run, tmp_path, target):
    root, summary = synthetic_run
    if target == "performance":
        summary["runs"][0]["evaluation"]["scenarios"]["clean"]["selected_metrics"]["roc_auc"] = 0
    elif target == "null":
        summary["runs"][0]["decisions"]["scenarios"]["clean"]["policies"]["review_all"][
            "accepted_error"
        ] = 0
    else:
        summary["runs"][0]["decisions"]["scenarios"]["clean"]["policies"]["force_all"][
            "cost_per_record"
        ]["0.05"] = 99
    (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    output = tmp_path / "bad-report"
    with pytest.raises(AssertionError, match="mismatch"):
        build_report(root, output)
    assert not output.exists()


def test_partial_or_duplicate_runs_rejected(synthetic_run):
    _, summary = synthetic_run
    partial = copy.deepcopy(summary)
    partial["runs"].pop()
    with pytest.raises(ValueError, match="partial experiment"):
        _validate_runs(partial)
    summary["runs"].append(summary["runs"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        _validate_runs(summary)
