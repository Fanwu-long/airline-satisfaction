"""The README's visual claims must come from committed results, not display-only numbers."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location(
        "readme_visuals", ROOT / "scripts/build_readme_visuals.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_visual_claims_match_current_aggregates_and_actual_input_checker():
    source = _builder().load_evidence()
    saved = json.loads((ROOT / "reports/figures/readme/claims.json").read_text(encoding="utf-8"))
    for field in [
        "source_sha256",
        "augmentation",
        "policies",
        "annual_coverage",
        "fictional_input_example",
        "scope",
    ]:
        assert saved[field] == source[field]
    assert len(source["fictional_input_example"]) == 6
    by_id = {row["id"]: row for row in source["fictional_input_example"]}
    assert by_id["digital-outage"]["action"] == "review_or_recollect"
    assert by_id["not-applicable-zero"]["missing_rating_count"] == 0
    assert by_id["answer-already-known"]["action"] == "use_observed_answer"
    assert not any("probability" in row for row in source["fictional_input_example"])


@pytest.mark.parametrize("model,expected", [("catboost", 32.6), ("tabm", 38.6)])
def test_mean_nll_relative_reduction_is_not_an_accuracy_claim(model, expected):
    row = _builder().load_evidence()["augmentation"][model]
    computed = 100 * (row["missing30_plain"] - row["missing30_augmented"]) / row["missing30_plain"]
    assert round(computed, 1) == expected
    assert row["clean_augmented"] > row["clean_plain"]
    for name in ["docs/RESEARCH.md", "docs/RESEARCH.zh-CN.md"]:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert f"{expected:.1f}%" in text
        assert "NLL" in text
        assert "reports/figures/readme/missingness_gain.png" in text


def test_visual_assets_are_small_pngs_not_embedded_data_or_models():
    from PIL import Image

    for name in [
        "missingness_gain.png",
        "review_tradeoff.png",
        "annual_coverage_gap.png",
        "input_output.png",
    ]:
        path = ROOT / "reports/figures/readme" / name
        assert 1000 < path.stat().st_size < 500_000
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert image.width >= 1000 and image.height >= 600
    for readme in ["docs/RESEARCH.md", "docs/RESEARCH.zh-CN.md"]:
        text = (ROOT / readme).read_text(encoding="utf-8")
        assert "docs/FEATURES.md" in text
        for name in [
            "input_output.png",
            "missingness_gain.png",
            "review_tradeoff.png",
            "annual_coverage_gap.png",
        ]:
            assert name in text


def test_reviewflow_readme_uses_frozen_benchmark_not_display_numbers():
    results = json.loads(
        (ROOT / "research/reviewflow/benchmark_results.json").read_text(encoding="utf-8")
    )
    primary = results["threshold"]["primary"]["test"]
    budget = results["review_budget"]["test"][2]
    coverage = f"{primary['coverage'] * 100:.2f}%"
    accepted = f"{primary['accepted_error'] * 100:.2f}%"
    captured = f"{budget['confidence_capture'] * 100:.2f}%"
    for name in ["README.md", "README.zh-CN.md", "docs/REVIEWFLOW.md", "docs/REVIEWFLOW.zh-CN.md"]:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert coverage in text, name
        assert accepted in text, name
        assert captured in text, name
        assert "reports/figures/reviewflow/risk_coverage.png" in text
        lowered = text.lower()
        assert "measured time savings" not in lowered
        assert (
            "research/reviewflow/human_pilot/" in text
            or "docs/reviewflow/BENCHMARK_PROTOCOL.md#9-known-limits" in text
        )
    assert results["protocol"]["accepted_error_target"] == 0.05
    assert results["partitions"]["test"] == 3080
