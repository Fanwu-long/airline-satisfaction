"""Batch summaries and event replay. Aggregates are not accuracy claims."""

from __future__ import annotations

import json
from pathlib import Path

from .store import SQLiteStore


def batch_report(store: SQLiteStore, batch_id: str) -> dict:
    batch = store.get_batch(batch_id)
    stats = store.stats(batch_id)
    items = store.list_items(batch_id, limit=10000)["items"]
    final_counts: dict[str, int] = {}
    for item in items:
        if item["final_label"] is not None:
            final_counts[item["final_label"]] = final_counts.get(item["final_label"], 0) + 1
    return {
        "batch_id": batch["id"],
        "name": batch["name"],
        "revision": batch["revision"],
        "review_capacity": stats["review_capacity"],
        "counts": {
            "records": stats["records_total"],
            "auto": stats["auto_count"],
            "queued": stats["queued_count"],
            "pending": stats["pending_count"],
            "reviewed": stats["reviewed_count"],
            "unable": stats["unable_count"],
            "corrected": stats["corrected_count"],
        },
        "final_label_counts": dict(sorted(final_counts.items())),
        "selected_queue_agreement": stats["model_human_agreement"],
        "agreement_note": "Agreement on a selected review queue is not unbiased model accuracy.",
    }


def replay_events(events: list[dict]) -> dict:
    """Rebuild item state from an exported event list and check its invariants."""
    if not events or events[0].get("event") != "batch_created":
        raise ValueError("Replay requires batch_created as the first event")
    items: dict[str, dict] = {}
    capacity = events[0]["payload"]["review_capacity"]
    for event in events:
        kind = event["event"]
        payload = event["payload"]
        if kind == "batch_created":
            continue
        if kind.startswith("review_"):
            item_id = event["item_id"]
            current = items.setdefault(item_id, {"revision": 0, "status": "review_queued"})
            if current["revision"] != payload["previous_revision"]:
                raise ValueError(f"Revision mismatch for {item_id}")
            current.update(
                revision=payload["revision"],
                status="unable" if kind == "review_unable" else "reviewed",
                predicted_label=payload["predicted_label"],
                final_label=payload["final_label"],
            )
        elif kind == "capacity_added":
            capacity = payload["review_capacity"]
            for item_id in payload["promoted_item_ids"]:
                current = items.setdefault(item_id, {"revision": 0, "status": "pending"})
                current["status"] = "review_queued"
                current["revision"] = current.get("revision", 0) + 1
        else:
            raise ValueError(f"Unknown event: {kind}")
    return {"review_capacity": capacity, "items": items, "events": len(events)}


def load_events(path: Path) -> list[dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Event export must be a list")
    return payload
