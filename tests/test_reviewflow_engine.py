"""Synthetic fixtures only: routing invariants do not require models or datasets."""

from __future__ import annotations

from copy import deepcopy

import pytest

from reviewflow.engine import Policy, plan_batch

LABELS = ["intent_a", "intent_b", "intent_c"]


def record(record_id="item", scores=None, **extra):
    return {
        "id": record_id,
        "text": "hand-written synthetic request",
        "scores": scores or {"intent_a": 0.9, "intent_b": 0.07, "intent_c": 0.03},
        **extra,
    }


def test_plan_copies_input_and_separates_final_decision():
    records = [record(), record("uncertain", {"intent_a": 0.6, "intent_b": 0.3, "intent_c": 0.1})]
    before = deepcopy(records)
    rows = plan_batch(LABELS, records, Policy(review_capacity=1))
    assert records == before
    assert rows[0]["status"] == "auto_routed"
    assert rows[0]["final_label"] == "intent_a"
    assert rows[0]["decision_source"] == "model"
    assert rows[0]["margin"] == pytest.approx(0.83)
    assert rows[0]["review_rank"] is None
    assert rows[1]["status"] == "review_queued"
    assert rows[1]["final_label"] is None
    assert rows[1]["decision_source"] is None
    assert all(row["revision"] == 0 for row in rows)
    rows[0]["scores"]["intent_a"] = 0
    assert records == before


def test_capacity_zero_never_forces_automatic_and_ties_always_need_review():
    records = [record("tie", {"intent_a": 0.5, "intent_b": 0.5, "intent_c": 0.0}), record()]
    rows = plan_batch(LABELS, records, Policy(confidence_threshold=0, review_capacity=0))
    assert rows[0]["routing_reason"] == "ambiguous_top_tie"
    assert rows[0]["margin"] == 0
    assert rows[0]["predicted_label"] == LABELS[0]
    assert rows[0]["review_rank"] == 1
    assert rows[0]["status"] == "pending" and rows[0]["final_label"] is None
    assert rows[1]["status"] == "auto_routed"


def test_all_candidate_queue_rank_is_confidence_then_id():
    rows = plan_batch(
        LABELS,
        [
            record("z", {"intent_a": 0.6, "intent_b": 0.3, "intent_c": 0.1}),
            record("b", {"intent_a": 0.4, "intent_b": 0.4, "intent_c": 0.2}),
            record("a", {"intent_a": 0.4, "intent_b": 0.4, "intent_c": 0.2}),
        ],
        Policy(review_capacity=1),
    )
    by_id = {row["id"]: row for row in rows}
    assert [by_id[key]["review_rank"] for key in ["a", "b", "z"]] == [1, 2, 3]
    assert by_id["a"]["status"] == "review_queued"
    assert by_id["b"]["status"] == by_id["z"]["status"] == "pending"


def test_random_audit_is_deterministic_order_independent_and_budgeted():
    records = [record(str(i)) for i in range(100)]
    policy = Policy(audit_fraction=0.4, audit_seed=78, review_capacity=2)
    first = plan_batch(LABELS, records, policy)
    second = plan_batch(LABELS, records[::-1], policy)
    assert {row["id"]: row for row in first} == {row["id"]: row for row in second}
    audited = [row for row in first if row["audit_selected"]]
    assert 10 < len(audited) < 80
    assert sum(row["status"] == "review_queued" for row in audited) == 2
    assert all(row["routing_reason"] == "random_audit" for row in audited)
    different = plan_batch(LABELS, records, Policy(audit_fraction=0.4, audit_seed=79))
    assert [row["audit_selected"] for row in first] != [row["audit_selected"] for row in different]
    assert not any(row["audit_selected"] for row in plan_batch(LABELS, records, Policy()))
    all_audit = plan_batch(LABELS, records, Policy(audit_fraction=1, review_capacity=0))
    assert all(row["audit_selected"] and row["status"] == "pending" for row in all_audit)


def test_threshold_is_inclusive_and_missing_text_defaults_empty():
    row = {"id": "threshold", "scores": {"yes": 0.85, "no": 0.15}}
    result = plan_batch(["yes", "no"], [row], Policy())[0]
    assert result["status"] == "auto_routed" and result["text"] == ""


def test_supports_77_and_500_classes_without_airline_fields():
    for count in (77, 500):
        labels = [f"intent_{i}" for i in range(count)]
        scores = dict.fromkeys(labels, 0.0)
        scores[labels[-1]] = 1.0
        assert (
            plan_batch(labels, [{"id": "test", "scores": scores}], Policy())[0]["predicted_label"]
            == labels[-1]
        )


@pytest.mark.parametrize(
    "labels",
    [
        None,
        (),
        [],
        ["only"],
        ["a", "a"],
        ["a", ""],
        ["a", "  "],
        ["a", 2],
        list(map(str, range(501))),
    ],
)
def test_rejects_invalid_labels(labels):
    with pytest.raises(ValueError):
        plan_batch(labels, [record()], Policy())


@pytest.mark.parametrize(
    "record_id", [None, 3, True, "", " ", "x" * 201, "a/b", "a\x00b", "a\nb", "a\x7fb"]
)
def test_rejects_invalid_ids(record_id):
    with pytest.raises(ValueError):
        plan_batch(LABELS, [record(record_id)], Policy())


@pytest.mark.parametrize("text", [None, 2, True, [], "x" * 20001])
def test_rejects_invalid_text(text):
    with pytest.raises(ValueError):
        plan_batch(LABELS, [record(text=text)], Policy())


@pytest.mark.parametrize(
    "scores",
    [
        None,
        [],
        {},
        {"intent_a": 1.0},
        {"intent_a": 0.9, "intent_b": 0.07, "intent_c": 0.03, "extra": 0},
        {"intent_a": "0.9", "intent_b": 0.07, "intent_c": 0.03},
        {"intent_a": True, "intent_b": 0, "intent_c": 0},
        {"intent_a": float("nan"), "intent_b": 0, "intent_c": 0},
        {"intent_a": float("inf"), "intent_b": 0, "intent_c": 0},
        {"intent_a": -0.1, "intent_b": 0.6, "intent_c": 0.5},
        {"intent_a": 1.1, "intent_b": 0, "intent_c": 0},
        {"intent_a": 0.8, "intent_b": 0.1, "intent_c": 0.09},
    ],
)
def test_rejects_invalid_scores_without_imputation(scores):
    row = record()
    row["scores"] = scores
    with pytest.raises(ValueError):
        plan_batch(LABELS, [row], Policy())


@pytest.mark.parametrize("records", [None, (), [], [None], [{"scores": {}}]])
def test_rejects_invalid_records_container(records):
    with pytest.raises(ValueError):
        plan_batch(LABELS, records, Policy())


def test_near_tie_from_decimal_text_still_requires_review():
    first = record("decimal-tie")
    first["scores"] = {"intent_a": 0.1 + 0.25, "intent_b": 0.1 + 0.25, "intent_c": 0.3}
    planned = plan_batch(LABELS, [first], Policy(confidence_threshold=0.2, review_capacity=1))
    assert planned[0]["routing_reason"] == "ambiguous_top_tie"
    assert planned[0]["status"] == "review_queued"
    assert planned[0]["margin"] == 0


def test_rejects_duplicate_ids_and_record_limit_atomically():
    for records in ([record(), record()], [record(str(i)) for i in range(10001)]):
        with pytest.raises(ValueError):
            plan_batch(LABELS, records, Policy())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"confidence_threshold": -0.1},
        {"confidence_threshold": 1.1},
        {"confidence_threshold": True},
        {"confidence_threshold": "0.8"},
        {"confidence_threshold": float("nan")},
        {"confidence_threshold": float("inf")},
        {"audit_fraction": -0.1},
        {"audit_fraction": 1.1},
        {"audit_fraction": True},
        {"audit_fraction": "0.3"},
        {"audit_fraction": float("nan")},
        {"review_capacity": -1},
        {"review_capacity": 1.5},
        {"review_capacity": True},
        {"audit_seed": True},
        {"audit_seed": 1.0},
        {"audit_seed": "42"},
        {"policy_version": ""},
        {"policy_version": " "},
        {"policy_version": None},
        {"policy_version": "x" * 201},
    ],
)
def test_policy_validation_is_strict(kwargs):
    with pytest.raises(ValueError):
        Policy(**kwargs)


def test_probability_sum_tolerance_does_not_renormalise():
    row = {"id": "tolerance", "scores": {"yes": 0.6, "no": 0.4000005}}
    assert plan_batch(["yes", "no"], [row], Policy())[0]["scores"] == row["scores"]
