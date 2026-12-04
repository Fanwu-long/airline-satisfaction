from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from fastapi.testclient import TestClient

from reviewflow.api import create_app
from reviewflow.benchmark import verify_results
from reviewflow.engine import Policy, plan_batch
from reviewflow.reporting import batch_report, replay_events
from reviewflow.store import SQLiteStore

ROOT_RESULTS = "research/reviewflow/benchmark_results.json"


def test_report_separates_agreement_from_accuracy(tmp_path):
    store = SQLiteStore(tmp_path / "state.sqlite3")
    labels = ["alpha", "beta"]
    policy = Policy(confidence_threshold=0.8, review_capacity=1)
    records = [
        {"id": "a", "text": "clear", "scores": {"alpha": 0.9, "beta": 0.1}},
        {"id": "b", "text": "uncertain", "scores": {"alpha": 0.55, "beta": 0.45}},
    ]
    batch = store.create_batch(
        "report", labels, {"id": "fixture"}, asdict(policy), plan_batch(labels, records, policy)
    )
    store.review(
        batch["id"], "b", action="correct", label="beta", reviewer="ada", expected_revision=0
    )
    report = batch_report(store, batch["id"])
    assert report["counts"] == {
        "records": 2,
        "auto": 1,
        "queued": 0,
        "pending": 0,
        "reviewed": 1,
        "unable": 0,
        "corrected": 1,
    }
    assert report["selected_queue_agreement"] == 0
    assert "not unbiased" in report["agreement_note"]


def test_replay_keeps_revision_after_capacity_promotion():
    events = [
        {"event": "batch_created", "item_id": None, "payload": {"review_capacity": 1}},
        {
            "event": "capacity_added",
            "item_id": None,
            "payload": {"review_capacity": 2, "promoted_item_ids": ["b"]},
        },
        {
            "event": "review_approve",
            "item_id": "b",
            "payload": {
                "previous_revision": 1,
                "revision": 2,
                "predicted_label": "alpha",
                "final_label": "alpha",
            },
        },
    ]
    replayed = replay_events(events)
    assert replayed["items"]["b"]["revision"] == 2
    assert replayed["review_capacity"] == 2


def test_replay_detects_a_broken_revision():
    events = [
        {"event": "batch_created", "item_id": None, "payload": {"review_capacity": 1}},
        {
            "event": "review_correct",
            "item_id": "b",
            "payload": {
                "previous_revision": 0,
                "revision": 1,
                "predicted_label": "alpha",
                "final_label": "beta",
            },
        },
    ]
    replayed = replay_events(events)
    assert replayed["items"]["b"]["predicted_label"] == "alpha"
    events[1]["payload"]["previous_revision"] = 4
    try:
        replay_events(events)
    except ValueError as exc:
        assert "Revision mismatch" in str(exc)
    else:
        raise AssertionError("broken revision was accepted")


def test_example_csv_round_trip_exports_replayable_events(tmp_path):
    app = create_app(tmp_path / "state.sqlite3")
    with TestClient(app) as client:
        payload = Path("examples/reviewflow_scores.csv").read_bytes()
        response = client.post(
            "/api/batches/csv",
            files={"file": ("scores.csv", payload, "text/csv")},
            data={
                "name": "Example",
                "policy_json": json.dumps({"confidence_threshold": 0.85, "review_capacity": 2}),
            },
        )
        assert response.status_code == 201, response.text
        batch_id = response.json()["id"]
        queued = client.get(
            f"/api/batches/{batch_id}/items", params={"status": "review_queued"}
        ).json()["items"]
        target = next(item for item in queued if item["predicted_label"] != "balance_query")
        reviewed = client.post(
            f"/api/batches/{batch_id}/items/{target['id']}/review",
            json={
                "action": "correct",
                "label": "balance_query",
                "reviewer": "ada",
                "notes": "",
                "expected_revision": 0,
            },
        )
        assert reviewed.status_code == 200
        events = client.get(f"/api/batches/{batch_id}/events").json()
    replayed = replay_events(events)
    assert replayed["items"][target["id"]]["final_label"] == "balance_query"
    assert replayed["items"][target["id"]]["predicted_label"] != "balance_query"


def test_committed_results_pass_internal_verification():
    verified = verify_results(ROOT_RESULTS)
    assert verified["consistent"] is True
    assert verified["wilson_upper_exact"] > 0.05
    assert verified["held_back_count"] == 399
