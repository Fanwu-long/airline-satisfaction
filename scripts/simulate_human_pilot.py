"""Simulate a review queue exercise. This never produces human data.

The simulation scores the pinned BANKING77 test split with the saved local model, takes the
messages held back by the published tau, and has three synthetic raters decide each message
with a seeded error process. Outputs live under human_pilot/simulated/ and are labelled as
simulation everywhere; they must not be described as reviewer measurements.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reviewflow.benchmark import (
    decision_logits,
    load_dataset,
    load_manifest,
    temperature_probabilities,
)
from reviewflow.simulation import fleiss_kappa, pairwise_agreement, summarize_decisions
from reviewflow.text_model import TextModel

RATERS = ("R1", "R2", "R3")
SEED = 20260214


def held_back(confidences: np.ndarray, tau: float) -> np.ndarray:
    order = np.lexsort((np.arange(len(confidences)), confidences))
    return np.array([index for index in order if confidences[index] < tau])


def simulate_raters(
    indices: np.ndarray, correct: np.ndarray, confidences: np.ndarray, rng: np.random.Generator
) -> tuple[list[list[str]], list[dict]]:
    """Raters tend to approve when the model is right and correct when it is wrong."""
    assignments: list[list[str]] = []
    rows: list[dict] = []
    for item in indices:
        actions = []
        for rater in RATERS:
            # Simulated competence rises with confidence and differs slightly per rater.
            competence = 0.45 + 0.5 * float(confidences[item]) - 0.03 * RATERS.index(rater)
            competence = min(max(competence, 0.2), 0.95)
            follows_truth = rng.random() < competence
            if not follows_truth:
                action = "unable" if rng.random() < 0.25 else "correct"
            else:
                action = "approve" if correct[item] else "correct"
            seconds = float(np.clip(rng.normal(24, 9), 5, 240))
            actions.append(action)
            rows.append(
                {
                    "item_id": f"test-{item:05d}",
                    "rater": rater,
                    "action": action,
                    "decision_seconds": round(seconds, 1),
                }
            )
        assignments.append(actions)
    return assignments, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/external/banking77"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("research/reviewflow/banking77_sources.json")
    )
    parser.add_argument("--model", type=Path, default=Path("artifacts/reviewflow/benchmark/model"))
    parser.add_argument(
        "--results", type=Path, default=Path("research/reviewflow/benchmark_results.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("research/reviewflow/human_pilot/simulated")
    )
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    _, _, labels, texts, raw = load_dataset(args.data, manifest)
    model = TextModel.load(args.model)
    index = {label: position for position, label in enumerate(model.labels)}
    truth = np.array([index[label] for label in raw])
    logits = decision_logits(model._pipeline, texts, model.labels)
    probabilities = temperature_probabilities(logits, model.metadata["temperature"])
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == truth
    tau = json.loads(args.results.read_text(encoding="utf-8"))["threshold"]["primary"]["tau"]
    selected = held_back(confidence, tau)

    rng = np.random.default_rng(SEED)
    assignments, rows = simulate_raters(selected, correct, confidence, rng)
    summary = summarize_decisions(rows)
    by_rater = {}
    for rater in RATERS:
        own = [row for row in rows if row["rater"] == rater]
        by_rater[rater] = summarize_decisions(own)
    payload = {
        "kind": "simulation",
        "notice": "Synthetic raters from a seeded process. Not human review data.",
        "seed": SEED,
        "items": int(len(selected)),
        "raters": list(RATERS),
        "tau": tau,
        "summary": summary,
        "by_rater": by_rater,
        "pairwise_agreement": round(pairwise_agreement(assignments) or 0.0, 4),
        "fleiss_kappa": round(fleiss_kappa(assignments) or 0.0, 4),
        "median_decision_seconds": summary["median_decision_seconds"],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = [
        "# Simulated review exercise",
        "",
        "This document describes a simulation, not human review. The raters are a seeded",
        "process over published model scores. No person read these messages.",
        "",
        f"- items: {payload['items']}",
        f"- raters: {', '.join(RATERS)} (synthetic)",
        f"- tau: {tau}",
        f"- correction rate: {payload['summary']['correction_rate']}",
        f"- unable rate: {payload['summary']['unable_rate']}",
        f"- queue agreement: {payload['summary']['queue_agreement']}",
        f"- median decision seconds: {payload['median_decision_seconds']}",
        f"- pairwise agreement: {payload['pairwise_agreement']}",
        f"- Fleiss kappa: {payload['fleiss_kappa']}",
        "",
        "What this checks: the metric code and the reporting path run end to end.",
        "What it cannot show: reviewer accuracy, time saved, staffing cost or any human result.",
    ]
    (args.out / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
