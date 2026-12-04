from __future__ import annotations

import pytest

from reviewflow.simulation import fleiss_kappa, pairwise_agreement, summarize_decisions


def test_perfect_agreement_scores_one():
    assignments = [["approve", "approve", "approve"], ["correct", "correct", "correct"]]
    assert pairwise_agreement(assignments) == 1.0
    assert fleiss_kappa(assignments) == pytest.approx(1.0)


def test_total_disagreement_is_not_positive():
    assignments = [["approve", "correct", "unable"]] * 6
    assert pairwise_agreement(assignments) == 0.0
    assert fleiss_kappa(assignments) < 0


def test_uneven_rater_counts_are_rejected():
    with pytest.raises(ValueError, match="same number of raters"):
        fleiss_kappa([["approve", "approve"], ["correct", "correct", "correct"]])


def test_unknown_actions_are_rejected():
    with pytest.raises(ValueError, match="Unknown action"):
        fleiss_kappa([["approve", "banana"], ["approve", "approve"]])


def test_denominators_exclude_unable_from_reviewed():
    rows = [
        {"action": "approve", "decision_seconds": 10},
        {"action": "correct", "decision_seconds": 20},
        {"action": "unable", "decision_seconds": 30},
    ]
    summary = summarize_decisions(rows)
    assert summary["reviewed"] == 2
    assert summary["unable"] == 1
    assert summary["correction_rate"] == 0.5
    assert summary["unable_rate"] == pytest.approx(1 / 3)
    assert summary["queue_agreement"] == 0.5
    assert summary["median_decision_seconds"] == 20


def test_long_gaps_are_counted_but_excluded_from_median():
    rows = [
        {"action": "approve", "decision_seconds": 12},
        {"action": "approve", "decision_seconds": 900},
    ]
    summary = summarize_decisions(rows)
    assert summary["long_gaps_excluded"] == 1
    assert summary["median_decision_seconds"] == 12


def test_empty_input_is_handled():
    assert pairwise_agreement([]) is None
    assert fleiss_kappa([]) is None
    summary = summarize_decisions([])
    assert summary["correction_rate"] is None
    assert summary["queue_agreement"] is None
