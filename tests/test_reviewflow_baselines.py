from __future__ import annotations

import json
from pathlib import Path

from reviewflow.benchmark import verify_results

ROOT = Path(__file__).resolve().parents[1]


def test_both_baselines_pass_internal_verification():
    for name in ("benchmark_results.json", "benchmark_results_transformer.json"):
        verified = verify_results(ROOT / "research/reviewflow" / name)
        assert verified["consistent"] is True, name


def test_baselines_share_partitions_and_do_not_overwrite_each_other():
    tfidf = json.loads(
        (ROOT / "research/reviewflow/benchmark_results.json").read_text(encoding="utf-8")
    )
    transformer = json.loads(
        (ROOT / "research/reviewflow/benchmark_results_transformer.json").read_text(
            encoding="utf-8"
        )
    )
    assert tfidf["partitions"] == transformer["partitions"]
    assert tfidf["threshold"]["selected_on"] == transformer["threshold"]["selected_on"] == "policy"
    assert tfidf["model"]["id"] != transformer["model"]["id"]
    assert (
        transformer["threshold"]["primary"]["test"]["accepted_records"]
        > tfidf["threshold"]["primary"]["test"]["accepted_records"]
    )
