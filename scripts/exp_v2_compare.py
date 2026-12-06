"""Compare queue orderings and encoders under the v2 rules.

Zero-training orderings reuse the published TF-IDF scores; encoders are fine-tuned under the
same four-way split. Every method selects its own threshold on the policy split.
"""

from __future__ import annotations

import argparse
import json
import tempfile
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
    review_budget_metrics,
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
OUT = Path("research/reviewflow/exp_v2/method_comparison.json")
SEED_OFFSETS = [0, 1, 2]
TARGETS = [0.03, 0.05, 0.10]


def orderings(probabilities: np.ndarray) -> dict[str, np.ndarray]:
    top2 = np.sort(probabilities, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    entropy = -np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1)
    return {"confidence": probabilities.max(axis=1), "margin": margin, "entropy": -entropy}


def summarise(probabilities, policy_p, policy_y, y, target: float, tag: str) -> dict:
    rule = select_threshold_crc(policy_p.max(axis=1), policy_p.argmax(axis=1) == policy_y, target)
    routed = routing_metrics(probabilities, y, rule["tau"])
    correct = probabilities.argmax(axis=1) == y
    budget = review_budget_metrics(
        probabilities.max(axis=1),
        correct,
        [f"id-{i:05d}" for i in range(len(y))],
        budgets=(0.2,),
        strategies=("confidence", "margin", "entropy", "random"),
        strategy_values=orderings(probabilities),
    )[0]
    curve = risk_coverage_curve(probabilities, y)
    return {
        "method": tag,
        "target": target,
        "tau": rule["tau"],
        "feasible": rule["feasible"],
        "coverage": routed["coverage"],
        "accepted_error": routed["accepted_error"],
        "wilson_upper": routed["error_wilson95"][1] if routed["error_wilson95"] else None,
        "capture_at_20pct": {
            name: budget[f"{name}_capture"]
            for name in ("confidence", "margin", "entropy", "random")
        },
        "risk_coverage_auc": round(float(np.trapezoid(curve["risk"], curve["coverage"])), 4),
        "risk_coverage": curve,
    }


def tfidf_blocks(data: Path, manifest: dict, seed: int, temperature_on: bool) -> dict:
    train_texts, train_labels, vocabulary, test_texts, test_labels = load_dataset(data, manifest)
    split = split_partitions(train_labels, seed)
    index = {label: position for position, label in enumerate(vocabulary)}
    pipeline = build_pipeline()
    pipeline.fit([train_texts[i] for i in split["fit"]], [train_labels[i] for i in split["fit"]])

    def block(name, texts):
        rows = split[name] if name else None
        source = [train_texts[i] for i in rows] if rows is not None else texts
        truth = np.array([index[train_labels[i]] for i in rows]) if rows is not None else None
        return decision_logits(pipeline, source, vocabulary), truth

    cal_logits, cal_y = block("calibration", None)
    policy_logits, policy_y = block("policy", None)
    test_logits, test_y = block(None, test_texts)
    test_y = np.array([index[label] for label in test_labels])
    temperature = fit_temperature(cal_logits, cal_y) if temperature_on else 1.0
    policy_p = temperature_probabilities(policy_logits, temperature)
    test_p = temperature_probabilities(test_logits, temperature)
    return {
        "policy": policy_p,
        "policy_y": policy_y,
        "test": test_p,
        "test_y": test_y,
        "temperature": temperature,
    }


def naive_bayes_blocks(data: Path, manifest: dict) -> dict:
    """Second non-neural baseline so the comparison does not rest on one family."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB

    train_texts, train_labels, vocabulary, test_texts, test_labels = load_dataset(data, manifest)
    split = split_partitions(train_labels)
    index = {label: position for position, label in enumerate(vocabulary)}
    vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    matrix = vectorizer.fit_transform([train_texts[i] for i in split["fit"]])
    model = MultinomialNB(alpha=0.3)
    model.fit(matrix, [train_labels[i] for i in split["fit"]])

    def block(rows=None, texts=None):
        source = [train_texts[i] for i in rows] if rows is not None else texts
        truth = np.array([index[train_labels[i]] for i in rows]) if rows is not None else None
        probabilities = model.predict_proba(vectorizer.transform(source))
        return np.log(np.clip(probabilities, 1e-12, 1.0)), truth

    cal_logits, cal_y = block(split["calibration"])
    policy_logits, policy_y = block(split["policy"])
    test_logits, _ = block(None, test_texts)
    test_y = np.array([index[label] for label in test_labels])
    temperature = fit_temperature(cal_logits, cal_y)
    return {
        "policy": temperature_probabilities(policy_logits, temperature),
        "policy_y": policy_y,
        "test": temperature_probabilities(test_logits, temperature),
        "test_y": test_y,
        "temperature": temperature,
    }


def encoder_blocks(data, manifest, model_name, seed, scratch: Path) -> dict:
    import subprocess
    import sys

    target = scratch / f"{model_name.replace('/', '_')}-{seed}.json"
    command = [
        sys.executable,
        "scripts/train_banking77_transformer.py",
        "--model",
        model_name,
        "--seed",
        str(seed),
        "--epochs",
        "6",
        "--batch-size",
        "32",
        "--learning-rate",
        "5e-5",
        "--results",
        str(target),
        "--out",
        str(scratch / f"model-{model_name.replace('/', '_')}-{seed}"),
    ]
    subprocess.run(command, check=True)
    payload = json.loads(target.read_text(encoding="utf-8"))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/external/banking77"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("research/reviewflow/banking77_sources.json")
    )
    parser.add_argument("--encoders", nargs="*", default=["bert-base-uncased", "roberta-base"])
    parser.add_argument("--encoder-seeds", type=int, nargs="*", default=SEED_OFFSETS)
    parser.add_argument("--skip-encoders", action="store_true")
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    rows: list[dict] = []

    reference = tfidf_blocks(args.data, manifest, BASE_SEED, temperature_on=True)
    for target in TARGETS:
        rows.append(
            summarise(
                reference["test"],
                reference["policy"],
                reference["policy_y"],
                reference["test_y"],
                target,
                "tfidf+crc",
            )
        )
    nb = naive_bayes_blocks(args.data, manifest)
    rows.append(
        summarise(nb["test"], nb["policy"], nb["policy_y"], nb["test_y"], 0.05, "naive_bayes+crc")
    )

    no_temp = tfidf_blocks(args.data, manifest, BASE_SEED, temperature_on=False)
    rows.append(
        summarise(
            no_temp["test"],
            no_temp["policy"],
            no_temp["policy_y"],
            no_temp["test_y"],
            0.05,
            "tfidf+crc+no_temperature",
        )
    )

    if not args.skip_encoders:
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            for model_name in args.encoders:
                for offset in args.encoder_seeds:
                    seed = BASE_SEED + offset
                    payload = encoder_blocks(args.data, manifest, model_name, seed, scratch)
                    rule = payload["threshold"].get("crc_rule", payload["threshold"]["primary"])
                    primary = rule["test"]
                    rows.append(
                        {
                            "method": f"{model_name}",
                            "seed": seed,
                            "target": ACCEPTED_ERROR_TARGET,
                            "tau": primary["tau"],
                            "feasible": True,
                            "coverage": primary["coverage"],
                            "accepted_error": primary["accepted_error"],
                            "wilson_upper": primary["error_wilson95"][1]
                            if primary["error_wilson95"]
                            else None,
                            "capture_at_20pct": {
                                "confidence": payload["review_budget"]["test"][2][
                                    "confidence_capture"
                                ],
                                "random": payload["review_budget"]["test"][2]["random_expected"],
                            },
                            "risk_coverage_auc": round(
                                float(
                                    np.trapezoid(
                                        payload["risk_coverage"]["risk"],
                                        payload["risk_coverage"]["coverage"],
                                    )
                                ),
                                4,
                            ),
                            "risk_coverage": payload["risk_coverage"],
                        }
                    )

    payload = {
        "schema": "reviewflow.exp_v2.compare.v1",
        "seeds": [BASE_SEED + offset for offset in [0, *args.encoder_seeds]],
        "protocol_sha256": v2_protocol_digest(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime": library_versions(),
        "selectivenet": {
            "status": "not_run",
            "reason": "joint rejection-head training is outside the local budget",
        },
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
