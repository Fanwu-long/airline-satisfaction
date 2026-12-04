from __future__ import annotations

from dataclasses import asdict

import pytest

from reviewflow.engine import Policy, plan_batch
from reviewflow.store import ConflictError, NotFoundError, SQLiteStore

LABELS = ["alpha", "beta", "gamma"]
MODEL = {"id": "unit-test-model", "version": "1.0.0", "mode": "imported_scores"}


def scores(alpha: float, beta: float, gamma: float) -> dict[str, float]:
    total = alpha + beta + gamma
    return {"alpha": alpha / total, "beta": beta / total, "gamma": gamma / total}


def record(identifier: str, alpha: float, beta: float, gamma: float, text: str = "") -> dict:
    return {
        "id": identifier,
        "text": text or f"text for {identifier}",
        "scores": scores(alpha, beta, gamma),
    }


def policy(**overrides) -> Policy:
    values = {
        "confidence_threshold": 0.80,
        "review_capacity": 1,
        "audit_fraction": 0.0,
        "audit_seed": 7,
        "policy_version": "unit-test-v1",
    }
    values.update(overrides)
    return Policy(**values)


def create(store: SQLiteStore, records: list[dict], chosen: Policy | None = None, name="batch"):
    chosen = chosen or policy()
    planned = plan_batch(LABELS, records, chosen)
    return store.create_batch(name, LABELS, MODEL, asdict(chosen), planned)


@pytest.fixture()
def store(tmp_path):
    return SQLiteStore(tmp_path / "state" / "state.sqlite3")


def queue_batch(store: SQLiteStore, capacity: int = 1) -> dict:
    """One auto row plus review candidates ranked r2 (.60), r3 (.60), r4 (.70)."""
    records = [
        record("r1", 0.95, 0.03, 0.02),
        record("r2", 0.10, 0.60, 0.30),
        record("r3", 0.60, 0.10, 0.30),
        record("r4", 0.70, 0.15, 0.15),
    ]
    return create(store, records, policy(review_capacity=capacity))


def test_create_batch_roundtrip_and_listing(store):
    batch = create(store, [record("r1", 0.9, 0.05, 0.05), record("r2", 0.4, 0.35, 0.25)])
    assert batch["id"] and batch["name"] == "batch"
    assert batch["labels"] == LABELS
    assert batch["model"] == MODEL
    assert batch["records_total"] == 2
    assert batch["revision"] == 0
    assert batch["review_capacity"] == 1
    assert batch["policy"]["review_capacity"] == 1
    listed = store.list_batches()
    assert [item["id"] for item in listed] == [batch["id"]]
    assert store.get_batch(batch["id"]) == batch


def test_create_batch_is_atomic_and_rejects_forged_plan(store):
    chosen = policy()
    planned = plan_batch(
        LABELS, [record("r1", 0.9, 0.05, 0.05), record("r2", 0.4, 0.35, 0.25)], chosen
    )
    planned[1]["status"] = "auto_routed"
    with pytest.raises(ValueError, match="frozen routing policy"):
        store.create_batch("forged", LABELS, MODEL, asdict(chosen), planned)
    assert store.list_batches() == []


def test_create_batch_rejects_missing_fields_and_bad_metadata(store):
    chosen = policy()
    planned = plan_batch(LABELS, [record("r1", 0.9, 0.05, 0.05)], chosen)
    broken = [dict(row) for row in planned]
    del broken[0]["review_rank"]
    with pytest.raises(ValueError, match="missing routing fields"):
        store.create_batch("broken", LABELS, MODEL, asdict(chosen), broken)
    with pytest.raises(ValueError, match="model and policy"):
        store.create_batch("broken", LABELS, "not-a-dict", asdict(chosen), planned)
    with pytest.raises(ValueError, match="nonempty list"):
        store.create_batch("broken", LABELS, MODEL, asdict(chosen), [])


def test_capacity_zero_keeps_every_candidate_pending(store):
    batch = create(
        store,
        [record("r1", 0.95, 0.03, 0.02), record("r2", 0.4, 0.35, 0.25)],
        policy(review_capacity=0),
    )
    items = store.list_items(batch["id"])["items"]
    statuses = {item["id"]: item["status"] for item in items}
    assert statuses == {"r1": "auto_routed", "r2": "pending"}
    assert items[1]["review_rank"] == 1


def test_exact_top_tie_requires_review_even_with_high_confidence(store):
    batch = create(store, [record("tie", 0.49, 0.02, 0.49)], policy(review_capacity=5))
    item = store.get_item(batch["id"], "tie")
    assert item["status"] == "review_queued"
    assert item["routing_reason"] == "ambiguous_top_tie"
    assert item["final_label"] is None
    assert item["review_rank"] == 1


def test_pending_overflow_and_promotion_follow_stored_rank(store):
    batch = queue_batch(store)
    items = {item["id"]: item for item in store.list_items(batch["id"])["items"]}
    assert items["r1"]["status"] == "auto_routed"
    assert items["r2"]["status"] == "review_queued"  # highest candidate confidence, id tie-break
    assert items["r2"]["review_rank"] == 1
    assert items["r3"]["status"] == "pending"
    assert items["r4"]["status"] == "pending"
    promoted = store.add_capacity(batch["id"], additional=1, actor="lead", expected_revision=0)
    assert promoted["revision"] == 1
    assert promoted["review_capacity"] == 2
    after = {item["id"]: item for item in store.list_items(batch["id"])["items"]}
    assert after["r3"]["status"] == "review_queued"
    assert after["r3"]["revision"] == 1
    assert after["r4"]["status"] == "pending"
    assert after["r2"]["status"] == "review_queued"
    events = store.events(batch["id"])
    assert [event["event"] for event in events] == ["batch_created", "capacity_added"]
    assert events[-1]["payload"]["promoted_item_ids"] == ["r3"]
    assert events[-1]["actor"] == "lead"


def test_review_approve_keeps_original_prediction_and_records_actor(store):
    batch = queue_batch(store)
    item = store.get_item(batch["id"], "r2")
    reviewed = store.review(
        batch["id"],
        "r2",
        action="approve",
        label=None,
        reviewer="alice",
        notes="clear enough",
        expected_revision=0,
    )
    assert reviewed["status"] == "reviewed"
    assert reviewed["final_label"] == item["predicted_label"] == "beta"
    assert reviewed["decision_source"] == "human"
    assert reviewed["reviewer"] == "alice"
    assert reviewed["notes"] == "clear enough"
    assert reviewed["revision"] == 1
    assert reviewed["reviewed_at"]
    assert reviewed["predicted_label"] == "beta"
    assert store.get_batch(batch["id"])["revision"] == 0  # review does not bump batch revision
    event = store.events(batch["id"])[-1]
    assert event["event"] == "review_approve"
    assert event["payload"]["previous_revision"] == 0
    assert event["payload"]["revision"] == 1


def test_review_correct_and_unable(store):
    batch = queue_batch(store, capacity=2)
    corrected = store.review(
        batch["id"], "r2", action="correct", label="gamma", reviewer="bob", expected_revision=0
    )
    assert corrected["final_label"] == "gamma"
    assert corrected["decision_source"] == "human"
    assert corrected["predicted_label"] == "beta"
    unable = store.review(
        batch["id"], "r3", action="unable", label=None, reviewer="bob", expected_revision=0
    )
    assert unable["status"] == "unable"
    assert unable["final_label"] is None
    assert unable["decision_source"] == "human"
    stats = store.stats(batch["id"])
    assert stats["unable_count"] == 1
    assert stats["reviewed_count"] == 1
    assert stats["corrected_count"] == 1
    assert stats["model_human_agreement"] == 0.0


def test_review_rejects_wrong_state_revision_and_payload(store):
    batch = queue_batch(store, capacity=2)  # r2 and r3 are queued, r1 is auto, r4 pending
    with pytest.raises(ConflictError):
        store.review(
            batch["id"], "r1", action="approve", label=None, reviewer="x", expected_revision=0
        )
    with pytest.raises(ConflictError):
        store.review(
            batch["id"], "r2", action="approve", label=None, reviewer="x", expected_revision=5
        )
    with pytest.raises(ValueError):
        store.review(
            batch["id"], "r3", action="correct", label="delta", reviewer="x", expected_revision=0
        )
    with pytest.raises(ValueError):
        store.review(
            batch["id"], "r3", action="approve", label="beta", reviewer="x", expected_revision=0
        )
    with pytest.raises(ValueError):
        store.review(
            batch["id"], "r3", action="delete", label=None, reviewer="x", expected_revision=0
        )
    with pytest.raises(ValueError):
        store.review(
            batch["id"], "r3", action="approve", label=None, reviewer=" ", expected_revision=0
        )
    store.review(batch["id"], "r2", action="approve", label=None, reviewer="x", expected_revision=0)
    with pytest.raises(ConflictError):
        store.review(
            batch["id"], "r2", action="unable", label=None, reviewer="x", expected_revision=1
        )
    with pytest.raises(ConflictError):
        store.review(
            batch["id"], "r2", action="approve", label=None, reviewer="x", expected_revision=0
        )


def test_missing_batch_and_item_are_not_found(store):
    batch = queue_batch(store)
    with pytest.raises(NotFoundError):
        store.get_batch("missing")
    with pytest.raises(NotFoundError):
        store.get_item(batch["id"], "missing")
    with pytest.raises(NotFoundError):
        store.review(
            "missing", "r2", action="approve", label=None, reviewer="x", expected_revision=0
        )


def test_item_ids_reject_slash_and_control_characters(store):
    batch = queue_batch(store)
    with pytest.raises(ValueError):
        store.get_item(batch["id"], "a/b")
    with pytest.raises(ValueError):
        store.get_item(batch["id"], "a\x01b")


def test_add_capacity_is_optimistic_and_explicit(store):
    batch = queue_batch(store)
    with pytest.raises(ConflictError):
        store.add_capacity(batch["id"], additional=1, actor="x", expected_revision=1)
    store.add_capacity(batch["id"], additional=2, actor="x", expected_revision=0)
    with pytest.raises(ConflictError):
        store.add_capacity(batch["id"], additional=1, actor="x", expected_revision=0)
    with pytest.raises(ValueError):
        store.add_capacity(batch["id"], additional=0, actor="x", expected_revision=1)
    with pytest.raises(ValueError):
        store.add_capacity(batch["id"], additional=1, actor=" ", expected_revision=1)
    items = {item["id"]: item for item in store.list_items(batch["id"])["items"]}
    assert items["r3"]["status"] == "review_queued"
    assert items["r4"]["status"] == "review_queued"


def test_capacity_does_not_recycle_processed_slots(store):
    batch = queue_batch(store)
    store.review(batch["id"], "r2", action="unable", label=None, reviewer="x", expected_revision=0)
    stats = store.stats(batch["id"])
    assert stats["used_review_slots"] == 1
    assert stats["review_capacity"] == 1
    store.add_capacity(batch["id"], additional=1, actor="x", expected_revision=0)
    stats = store.stats(batch["id"])
    assert stats["review_capacity"] == 2
    assert stats["used_review_slots"] == 2
    items = {item["id"]: item for item in store.list_items(batch["id"])["items"]}
    assert items["r3"]["status"] == "review_queued"
    assert items["r2"]["status"] == "unable"  # not recycled back into the queue


def test_stats_agreement_only_over_reviewed_rows(store):
    batch = store.create_batch(
        "stats",
        LABELS,
        MODEL,
        asdict(policy(review_capacity=3)),
        plan_batch(
            LABELS,
            [
                record("r1", 0.95, 0.03, 0.02),
                record("r2", 0.10, 0.60, 0.30),
                record("r3", 0.60, 0.10, 0.30),
                record("r4", 0.45, 0.10, 0.45),
            ],
            policy(review_capacity=3),
        ),
    )
    assert store.stats(batch["id"])["model_human_agreement"] is None
    store.review(batch["id"], "r2", action="approve", label=None, reviewer="x", expected_revision=0)
    store.review(
        batch["id"], "r3", action="correct", label="gamma", reviewer="x", expected_revision=0
    )
    stats = store.stats(batch["id"])
    assert stats["records_total"] == 4
    assert stats["auto_count"] == 1
    assert stats["reviewed_count"] == 2
    assert stats["corrected_count"] == 1
    assert stats["model_human_agreement"] == 0.5
    assert stats["completed_count"] == 3
    assert stats["counts"] == {
        "auto_routed": 1,
        "review_queued": 1,
        "pending": 0,
        "reviewed": 2,
        "unable": 0,
    }


def test_correct_requires_vocabulary_label(store):
    batch = queue_batch(store, capacity=2)
    with pytest.raises(ValueError):
        store.review(
            batch["id"], "r3", action="correct", label="delta", reviewer="x", expected_revision=0
        )
    reviewed = store.review(
        batch["id"], "r3", action="correct", label="gamma", reviewer="x", expected_revision=0
    )
    assert reviewed["final_label"] == "gamma"


def test_search_filters_and_pagination(store):
    records = [record(f"id-{index}", 0.5, 0.3, 0.2, text=f"message {index}") for index in range(6)]
    batch = create(store, records, policy(review_capacity=6))
    page = store.list_items(batch["id"], limit=2, offset=0)
    assert page["total"] == 6
    assert [item["id"] for item in page["items"]] == ["id-0", "id-1"]
    assert store.list_items(batch["id"], limit=2, offset=4)["items"][0]["id"] == "id-4"
    filtered = store.list_items(batch["id"], status="review_queued")
    assert filtered["total"] == 6
    assert store.list_items(batch["id"], status="reviewed")["total"] == 0
    assert store.list_items(batch["id"], query="ID-3")["total"] == 1
    assert store.list_items(batch["id"], query="message 4")["total"] == 1
    with pytest.raises(ValueError):
        store.list_items(batch["id"], status="forged")
    with pytest.raises(ValueError):
        store.list_items(batch["id"], limit=0)


def test_export_rows_separate_model_and_human_fields(store):
    batch = queue_batch(store)
    store.review(
        batch["id"], "r2", action="correct", label="gamma", reviewer="carol", expected_revision=0
    )
    rows = store.export_rows(batch["id"])
    assert len(rows) == 4
    row = next(item for item in rows if item["id"] == "r2")
    assert row["predicted_label"] == "beta"
    assert row["final_label"] == "gamma"
    assert row["decision_source"] == "human"
    assert row["reviewer"] == "carol"
    assert row["batch_id"] == batch["id"]
    assert row["batch_name"] == "batch"
    assert row["model"] == MODEL
    assert row["policy"]["policy_version"] == "unit-test-v1"
    auto = next(item for item in rows if item["id"] == "r1")
    assert auto["final_label"] == auto["predicted_label"]
    assert auto["decision_source"] == "model"


def test_state_and_history_survive_restart(store, tmp_path):
    batch = queue_batch(store, capacity=2)
    store.review(batch["id"], "r2", action="approve", label=None, reviewer="x", expected_revision=0)
    reopened = SQLiteStore(tmp_path / "state" / "state.sqlite3")
    assert reopened.get_batch(batch["id"])["id"] == batch["id"]
    items = {item["id"]: item for item in reopened.list_items(batch["id"])["items"]}
    assert items["r2"]["status"] == "reviewed"
    assert len(reopened.events(batch["id"])) == 2
    reopened.review(
        batch["id"], "r3", action="unable", label=None, reviewer="y", expected_revision=0
    )
    assert reopened.stats(batch["id"])["unable_count"] == 1


def test_stale_write_from_second_connection_conflicts(tmp_path):
    path = tmp_path / "state.sqlite3"
    first, second = SQLiteStore(path), SQLiteStore(path)
    batch = queue_batch(first)
    second.get_item(batch["id"], "r2")
    first.review(batch["id"], "r2", action="approve", label=None, reviewer="a", expected_revision=0)
    with pytest.raises(ConflictError):
        second.review(
            batch["id"], "r2", action="unable", label=None, reviewer="b", expected_revision=0
        )


def test_events_are_append_only_and_ordered(store):
    batch = queue_batch(store)
    store.review(batch["id"], "r2", action="approve", label=None, reviewer="a", expected_revision=0)
    store.add_capacity(batch["id"], additional=1, actor="b", expected_revision=0)
    events = store.events(batch["id"])
    assert [event["event"] for event in events] == [
        "batch_created",
        "review_approve",
        "capacity_added",
    ]
    assert [event["seq"] for event in events] == sorted(event["seq"] for event in events)
    assert all(event["created_at"] for event in events)
    for name in ("update_event", "delete_event", "delete_batch", "delete_item"):
        assert not hasattr(store, name)
