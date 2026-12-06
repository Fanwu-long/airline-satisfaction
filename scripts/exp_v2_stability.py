"""Separate finite-sample, split and training uncertainty for the v2 protocol.

Bootstrap resamples the fixed official test split; split seeds only reshuffle the train
partitions; training seeds only retrain the model. Writes research/reviewflow/exp_v2/.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from reviewflow.benchmark import (
    ACCEPTED_ERROR_TARGET,
    build_pipeline,
    decision_logits,
    fit_temperature,
    library_versions,
    load_dataset,
    load_manifest,
    protocol_body_digest,
    risk_coverage_curve,
    routing_metrics,
    select_threshold_crc,
    split_partitions,
    temperature_probabilities,
)


def v2_protocol_digest() -> str:
    """Hash the v2 protocol body; the two protocol files are deliberately separate."""
    path = Path(__file__).resolve().parents[1] / "docs/reviewflow/EXP_V2_PROTOCOL.md"
    return protocol_body_digest(path.read_text(encoding="utf-8"))


BASE_SEED = 20260214
OUT = Path("research/reviewflow/exp_v2/stability.json")


def metrics_at(probabilities: np.ndarray, y: np.ndarray, tau: float, budget: float = 0.2) -> dict:
    routed = routing_metrics(probabilities, y, tau)
    correct = probabilities.argmax(axis=1) == y
    order = np.lexsort((np.arange(len(correct)), probabilities.max(axis=1)))
    size = max(1, int(round(budget * len(correct))))
    captured = float((~correct[order[:size]]).sum()) / max(1, int((~correct).sum()))
    curve = risk_coverage_curve(probabilities, y)
    area = float(np.trapezoid(curve["risk"], curve["coverage"]))
    return {
        "tau": routed["tau"],
        "coverage": routed["coverage"],
        "accepted_error": routed["accepted_error"],
        "wilson_upper": routed["error_wilson95"][1] if routed["error_wilson95"] else None,
        "capture_at_20pct": round(captured, 4),
        "risk_coverage_auc": round(area, 4),
    }


def bootstrap(probabilities: np.ndarray, y: np.ndarray, tau: float, draws: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(draws):
        index = rng.integers(0, len(y), len(y))
        rows.append(metrics_at(probabilities[index], y[index], tau))
    output = {}
    for key in (
        "coverage",
        "accepted_error",
        "wilson_upper",
        "capture_at_20pct",
        "risk_coverage_auc",
    ):
        values = [row[key] for row in rows if row[key] is not None]
        output[key] = {
            "mean": round(float(np.mean(values)), 4),
            "ci95": [
                round(float(np.percentile(values, 2.5)), 4),
                round(float(np.percentile(values, 97.5)), 4),
            ],
        }
    return output


def tfidf_at_seed(data: Path, manifest: dict, seed: int) -> dict:
    train_texts, train_labels, vocabulary, test_texts, test_labels = load_dataset(data, manifest)
    split = split_partitions(train_labels, seed)
    index = {label: position for position, label in enumerate(vocabulary)}
    pipeline = build_pipeline()
    pipeline.fit([train_texts[i] for i in split["fit"]], [train_labels[i] for i in split["fit"]])
    cal_texts = [train_texts[i] for i in split["calibration"]]
    cal_y = np.array([index[train_labels[i]] for i in split["calibration"]])
    policy_texts = [train_texts[i] for i in split["policy"]]
    policy_y = np.array([index[train_labels[i]] for i in split["policy"]])
    policy_logits = decision_logits(pipeline, policy_texts, vocabulary)
    temperature = fit_temperature(decision_logits(pipeline, cal_texts, vocabulary), cal_y)
    policy_p = temperature_probabilities(policy_logits, temperature)
    test_p = temperature_probabilities(
        decision_logits(pipeline, test_texts, vocabulary), temperature
    )
    test_y = np.array([index[label] for label in test_labels])
    rule = select_threshold_crc(
        policy_p.max(axis=1), policy_p.argmax(axis=1) == policy_y, ACCEPTED_ERROR_TARGET
    )
    return {
        "seed": seed,
        **metrics_at(test_p, test_y, rule["tau"]),
        "feasible": rule["feasible"],
        "probabilities": test_p,
        "y": test_y,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/external/banking77"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("research/reviewflow/banking77_sources.json")
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)

    split_rows = []
    for offset in args.seeds:
        row = tfidf_at_seed(args.data, manifest, BASE_SEED + offset)
        split_rows.append(
            {key: value for key, value in row.items() if key not in ("probabilities", "y")}
        )
        if offset == args.seeds[0]:
            reference = row

    payload = {
        "schema": "reviewflow.exp_v2.stability.v1",
        "seeds": [BASE_SEED + offset for offset in args.seeds],
        "bootstrap_draws": args.bootstrap,
        "protocol_sha256": v2_protocol_digest(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime": library_versions(),
        "finite_sample": bootstrap(
            reference["probabilities"], reference["y"], reference["tau"], args.bootstrap, BASE_SEED
        ),
        "split_seeds": split_rows,
        "split_summary": {},
    }
    for key in ("tau", "coverage", "accepted_error", "capture_at_20pct", "risk_coverage_auc"):
        values = [row[key] for row in split_rows]
        payload["split_summary"][key] = {
            "mean": round(float(np.mean(values)), 4),
            "sd": round(float(np.std(values, ddof=1)), 4),
            "range": [round(float(np.min(values)), 4), round(float(np.max(values)), 4)],
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"finite_sample": payload["finite_sample"], "split_summary": payload["split_summary"]},
            indent=2,
        )
    )
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
