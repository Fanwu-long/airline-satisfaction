from __future__ import annotations

from fastapi.testclient import TestClient

from reviewflow.api import create_app
from reviewflow.demo import demo_batch


def test_overview_reports_cross_batch_totals(tmp_path):
    app = create_app(tmp_path / "state.sqlite3")
    with TestClient(app) as client:
        assert client.get("/api/overview/global").json()["batch_count"] == 0
        batch = client.post("/api/batches", json=demo_batch()).json()
        global_view = client.get("/api/overview/global").json()
        assert global_view["batch_count"] == 1
        assert global_view["records_total"] == 6
        assert global_view["counts"]["review_queued"] == 2
        assert global_view["latest_batch_id"] == batch["id"]
        listing = client.get("/api/overview/batches").json()
        assert listing["total"] == 1
        row = listing["items"][0]
        assert row["id"] == batch["id"]
        assert row["queued"] == 2 and row["auto"] == 3


def test_next_item_walks_the_queue(tmp_path):
    app = create_app(tmp_path / "state.sqlite3")
    with TestClient(app) as client:
        batch = client.post("/api/batches", json=demo_batch()).json()
        first = client.get(f"/api/batches/{batch['id']}/next-item").json()
        assert first["status"] == "review_queued"
        queued = client.get(
            f"/api/batches/{batch['id']}/items", params={"status": "review_queued"}
        ).json()["items"]
        assert first["id"] == queued[0]["id"]
        second = client.get(
            f"/api/batches/{batch['id']}/next-item", params={"after": first["id"]}
        ).json()
        assert second["id"] == queued[1]["id"]
        last = client.get(
            f"/api/batches/{batch['id']}/next-item", params={"after": queued[-1]["id"]}
        ).json()
        assert last is None


def test_policy_validation_accepts_and_rejects(tmp_path):
    app = create_app(tmp_path / "state.sqlite3")
    with TestClient(app) as client:
        ok = client.post(
            "/api/policy/validate",
            json={"policy": {"confidence_threshold": 0.7, "review_capacity": 3}},
        )
        assert ok.status_code == 200
        assert ok.json()["policy"]["review_capacity"] == 3
        bad = client.post("/api/policy/validate", json={"policy": {"confidence_threshold": 1.5}})
        assert bad.status_code == 422
        unknown = client.post("/api/policy/validate", json={"policy": {"nope": 1}})
        assert unknown.status_code == 422


def test_write_token_guards_mutations_only(tmp_path):
    app = create_app(tmp_path / "state.sqlite3", token="secret-token")
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        blocked = client.post("/api/batches", json=demo_batch())
        assert blocked.status_code == 401
        allowed = client.post(
            "/api/batches", json=demo_batch(), headers={"X-ReviewFlow-Token": "secret-token"}
        )
        assert allowed.status_code == 201
        wrong = client.post(
            "/api/batches", json=demo_batch(), headers={"X-ReviewFlow-Token": "nope"}
        )
        assert wrong.status_code == 401
