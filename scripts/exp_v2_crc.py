"""Compare the v1 point-estimate rule with the v2 Wilson-upper-bound rule.

Reads the published v1 results unchanged; writes only into research/reviewflow/exp_v2/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from reviewflow.benchmark import (
    build_pipeline,
    decision_logits,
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


V1_RESULTS = Path("research/reviewflow/benchmark_results.json")
TRANSFORMER_RESULTS = Path("research/reviewflow/benchmark_results_transformer.json")
TRANSFORMER_MODEL = Path("artifacts/reviewflow/transformer")
OUT = Path("research/reviewflow/exp_v2/crc_threshold.json")
SEED = 20260214


def tfidf_probabilities(data: Path, manifest: dict) -> dict:
    train_texts, train_labels, vocabulary, test_texts, test_labels = load_dataset(data, manifest)
    split = split_partitions(train_labels)
    index = {label: position for position, label in enumerate(vocabulary)}
    pipeline = build_pipeline()
    pipeline.fit([train_texts[i] for i in split["fit"]], [train_labels[i] for i in split["fit"]])

    def block(name: str):
        rows = split[name]
        texts = [train_texts[i] for i in rows]
        truth = np.array([index[train_labels[i]] for i in rows])
        logits = decision_logits(pipeline, texts, vocabulary)
        return logits, truth

    cal_logits, cal_y = block("calibration")
    policy_logits, policy_y = block("policy")
    test_logits = decision_logits(pipeline, test_texts, vocabulary)
    test_y = np.array([index[label] for label in test_labels])

    from reviewflow.benchmark import fit_temperature

    temperature = fit_temperature(cal_logits, cal_y)
    return {
        "policy": (temperature_probabilities(policy_logits, temperature), policy_y),
        "test": (temperature_probabilities(test_logits, temperature), test_y),
        "temperature": temperature,
    }


def transformer_probabilities(data: Path, manifest: dict) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from reviewflow.benchmark import fit_temperature

    train_texts, train_labels, vocabulary, test_texts, test_labels = load_dataset(data, manifest)
    split = split_partitions(train_labels)
    index = {label: position for position, label in enumerate(vocabulary)}
    tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER_MODEL)
    model.eval()

    def logits_for(texts: list[str]) -> np.ndarray:
        chunks = []
        with torch.no_grad():
            for start in range(0, len(texts), 64):
                batch = tokenizer(
                    texts[start : start + 64],
                    truncation=True,
                    padding=True,
                    max_length=64,
                    return_tensors="pt",
                )
                chunks.append(model(**batch).logits.float().cpu().numpy())
        return np.concatenate(chunks)

    def block(name: str):
        rows = split[name]
        texts = [train_texts[i] for i in rows]
        truth = np.array([index[train_labels[i]] for i in rows])
        return logits_for(texts), truth

    cal_logits, cal_y = block("calibration")
    policy_logits, policy_y = block("policy")
    test_logits = logits_for(test_texts)
    test_y = np.array([index[label] for label in test_labels])
    temperature = fit_temperature(cal_logits, cal_y)
    return {
        "policy": (temperature_probabilities(policy_logits, temperature), policy_y),
        "test": (temperature_probabilities(test_logits, temperature), test_y),
        "temperature": temperature,
    }


def evaluate_rules(probabilities: dict, published_tau: float) -> dict:
    policy_p, policy_y = probabilities["policy"]
    test_p, test_y = probabilities["test"]
    policy_correct = policy_p.argmax(axis=1) == policy_y
    rows = {}
    v1 = {
        "tau": published_tau,
        "policy": routing_metrics(policy_p, policy_y, published_tau),
        "test": routing_metrics(test_p, test_y, published_tau),
    }
    rows["point_estimate_rule"] = v1
    crc = select_threshold_crc(policy_p.max(axis=1), policy_correct, target=0.05)
    rows["wilson_upper_rule"] = {
        **crc,
        "policy": routing_metrics(policy_p, policy_y, crc["tau"]),
        "test": routing_metrics(test_p, test_y, crc["tau"]),
    }
    rows["risk_coverage"] = risk_coverage_curve(test_p, test_y)
    rows["coverage_cost"] = round(
        v1["test"]["coverage"] - rows["wilson_upper_rule"]["test"]["coverage"], 4
    )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/external/banking77"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("research/reviewflow/banking77_sources.json")
    )
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    payload = {
        "schema": "reviewflow.exp_v2.crc.v1",
        "seed": SEED,
        "protocol_sha256": v2_protocol_digest(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime": library_versions(),
        "target": 0.05,
        "models": {},
    }
    for name, path in (("tfidf", V1_RESULTS), ("distilbert", TRANSFORMER_RESULTS)):
        published = json.loads(path.read_text(encoding="utf-8"))
        payload["models"][name] = {
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "published_tau": published["threshold"]["primary"]["tau"],
        }
    tfidf = tfidf_probabilities(args.data, manifest)
    payload["models"]["tfidf"].update(
        evaluate_rules(tfidf, payload["models"]["tfidf"]["published_tau"])
    )
    payload["models"]["tfidf"]["temperature"] = round(tfidf["temperature"], 6)
    transformer = transformer_probabilities(args.data, manifest)
    payload["models"]["distilbert"].update(
        evaluate_rules(transformer, payload["models"]["distilbert"]["published_tau"])
    )
    payload["models"]["distilbert"]["temperature"] = round(transformer["temperature"], 6)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, row in payload["models"].items():
        print(
            name,
            "v1 test upper",
            row["point_estimate_rule"]["test"]["error_wilson95"][1],
            "| v2 tau",
            row["wilson_upper_rule"]["tau"],
            "coverage",
            row["wilson_upper_rule"]["test"]["coverage"],
            "upper",
            row["wilson_upper_rule"]["test"]["error_wilson95"][1],
            "| coverage cost",
            row["coverage_cost"],
        )
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
