"""Second-dataset and perturbation checks for the v2 extension.

Uses the pinned CLINC150 in-scope intents with the same four-way split, and perturbs the
BANKING77 test split to measure threshold and calibration drift. Writes exp_v2/external.json.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from reviewflow.benchmark import (
    ACCEPTED_ERROR_TARGET,
    build_pipeline,
    calibration_metrics,
    decision_logits,
    fit_temperature,
    library_versions,
    load_dataset,
    load_manifest,
    protocol_body_digest,
    review_budget_metrics,
    routing_metrics,
    select_threshold_crc,
    split_partitions,
    temperature_probabilities,
)


def v2_protocol_digest() -> str:
    """Hash the v2 protocol body; the two protocol files are deliberately separate."""
    path = Path(__file__).resolve().parents[1] / "docs/reviewflow/EXP_V2_PROTOCOL.md"
    return protocol_body_digest(path.read_text(encoding="utf-8"))


SEED = 20260214
OUT = Path("research/reviewflow/exp_v2/external.json")
SYNONYMS = {
    "card": "plastic",
    "transfer": "payment",
    "balance": "amount",
    "account": "profile",
    "money": "funds",
}


def typo(text: str, rng: random.Random) -> str:
    words = text.split()
    if not words:
        return text
    index = rng.randrange(len(words))
    word = list(words[index])
    if len(word) > 3:
        left = rng.randrange(len(word) - 1)
        word[left], word[left + 1] = word[left + 1], word[left]
    words[index] = "".join(word)
    return " ".join(words)


def synonym(text: str) -> str:
    return " ".join(SYNONYMS.get(word.lower(), word) for word in text.split())


def truncate(text: str) -> str:
    words = text.split()
    return " ".join(words[: max(1, len(words) // 2)])


def fit_and_rule(texts, labels, test_texts, test_labels, seed: int = SEED) -> dict:
    vocabulary = sorted(set(labels))
    index = {label: position for position, label in enumerate(vocabulary)}
    split = split_partitions(labels, seed)
    pipeline = build_pipeline()
    pipeline.fit([texts[i] for i in split["fit"]], [labels[i] for i in split["fit"]])

    def block(rows):
        return decision_logits(pipeline, [texts[i] for i in rows], vocabulary), np.array(
            [index[labels[i]] for i in rows]
        )

    cal_logits, cal_y = block(split["calibration"])
    policy_logits, policy_y = block(split["policy"])
    temperature = fit_temperature(cal_logits, cal_y)
    policy_p = temperature_probabilities(policy_logits, temperature)
    rule = select_threshold_crc(
        policy_p.max(axis=1), policy_p.argmax(axis=1) == policy_y, ACCEPTED_ERROR_TARGET
    )

    def evaluate(text_rows, truth):
        logits = decision_logits(pipeline, text_rows, vocabulary)
        probabilities = temperature_probabilities(logits, temperature)
        metrics = routing_metrics(probabilities, truth, rule["tau"])
        calibration = calibration_metrics(probabilities, truth)
        budget = review_budget_metrics(
            probabilities.max(axis=1),
            probabilities.argmax(axis=1) == truth,
            [f"id-{i:05d}" for i in range(len(truth))],
            budgets=(0.2,),
        )[0]
        return metrics, calibration, budget

    test_index = np.array([index[label] for label in test_labels])
    routed, calibration, budget = evaluate(test_texts, test_index)
    return {
        "tau": rule["tau"],
        "temperature": round(temperature, 4),
        "coverage": routed["coverage"],
        "accepted_error": routed["accepted_error"],
        "wilson_upper": routed["error_wilson95"][1] if routed["error_wilson95"] else None,
        "ece": calibration["ece"],
        "capture_at_20pct": budget["confidence_capture"],
        "random_at_20pct": budget["random_expected"],
        "evaluate": evaluate,
        "test_truth": test_index,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/external/banking77"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("research/reviewflow/banking77_sources.json")
    )
    parser.add_argument("--clinc", type=Path, default=Path("data/external/clinc150/data_full.json"))
    args = parser.parse_args()

    payload = json.loads(args.clinc.read_text(encoding="utf-8"))
    clinc_train = [(text, label) for text, label in payload["train"]]
    clinc_test = [(text, label) for text, label in payload["test"]]
    clinc = fit_and_rule(
        [row[0] for row in clinc_train],
        [row[1] for row in clinc_train],
        [row[0] for row in clinc_test],
        [row[1] for row in clinc_test],
    )
    clinc_result = {
        key: value for key, value in clinc.items() if key not in ("evaluate", "test_truth")
    }

    bank_manifest = load_manifest(args.manifest)
    bank_texts, bank_labels, _, test_texts, test_labels = load_dataset(args.data, bank_manifest)
    bank = fit_and_rule(bank_texts, bank_labels, test_texts, test_labels)
    rng = random.Random(SEED)
    perturbations = {
        "typo": [typo(text, rng) for text in test_texts],
        "synonym": [synonym(text) for text in test_texts],
        "truncate_half": [truncate(text) for text in test_texts],
    }
    drift = {}
    for name, texts in perturbations.items():
        routed, calibration, budget = bank["evaluate"](texts, bank["test_truth"])
        drift[name] = {
            "coverage": routed["coverage"],
            "accepted_error": routed["accepted_error"],
            "ece": calibration["ece"],
            "capture_at_20pct": budget["confidence_capture"],
        }
    bank_result = {
        key: value for key, value in bank.items() if key not in ("evaluate", "test_truth")
    }
    reference_lift = bank_result["capture_at_20pct"] / max(1e-9, bank_result["random_at_20pct"])
    clinc_lift = clinc_result["capture_at_20pct"] / max(1e-9, clinc_result["random_at_20pct"])
    result = {
        "schema": "reviewflow.exp_v2.external.v1",
        "seed": SEED,
        "protocol_sha256": v2_protocol_digest(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime": library_versions(),
        "banking77": {**bank_result, "lift_at_20pct": round(reference_lift, 2)},
        "clinc150": {**clinc_result, "lift_at_20pct": round(clinc_lift, 2)},
        "lift_direction_agrees": (clinc_lift > 1.0) == (reference_lift > 1.0),
        "drift": drift,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: result[k] for k in ("banking77", "clinc150", "lift_direction_agrees", "drift")},
            indent=2,
        )
    )
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
