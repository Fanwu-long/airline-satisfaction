from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from reviewflow.api import create_app
from reviewflow.demo import demo_batch
from reviewflow.text_model import TextModel

MODEL_CORPUS = [
    "where is my new card",
    "card has not arrived",
    "my card payment failed",
    "the payment was rejected",
    "please cancel my transfer",
    "stop the transfer i sent",
]
MODEL_TARGETS = [
    "card_arrival",
    "card_arrival",
    "card_payment",
    "card_payment",
    "cancel_transfer",
    "cancel_transfer",
]
MODEL_LABELS = sorted(set(MODEL_TARGETS))


@pytest.fixture()
def client(tmp_path):
    app = create_app(tmp_path / "state" / "api.sqlite3")
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def model_dir(tmp_path):
    pipeline = Pipeline(
        [
            ("features", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ("classifier", LogisticRegression(C=10.0, max_iter=1000)),
        ]
    )
    pipeline.fit(MODEL_CORPUS, MODEL_TARGETS)
    model = TextModel(pipeline, MODEL_LABELS, {"id": "tiny-api-model", "version": "0.0.1"})
    return model.save(tmp_path / "model")


@pytest.fixture()
def text_client(tmp_path, model_dir):
    app = create_app(tmp_path / "state" / "text.sqlite3", model_dir=model_dir)
    with TestClient(app) as test_client:
        yield test_client


def create_demo(client) -> dict:
    response = client.post("/api/batches", json=demo_batch())
    assert response.status_code == 201, response.text
    return response.json()


def score_batch(name="scores", records=None, policy=None) -> dict:
    labels = ["alpha", "beta", "gamma"]
    payload = {
        "name": name,
        "labels": labels,
        "model": {"id": "imported", "version": "test", "mode": "user_supplied_scores"},
        "records": records
        or [
            {
                "id": "r1",
                "text": "confident alpha",
                "scores": {"alpha": 0.9, "beta": 0.05, "gamma": 0.05},
            },
            {
                "id": "r2",
                "text": "unsure beta",
                "scores": {"alpha": 0.2, "beta": 0.5, "gamma": 0.3},
            },
            {
                "id": "r3",
                "text": "=1+1 plus text",
                "scores": {"alpha": 0.3, "beta": 0.3, "gamma": 0.4},
            },
        ],
        "policy": policy
        or {
            "confidence_threshold": 0.8,
            "review_capacity": 1,
            "audit_fraction": 0,
            "audit_seed": 42,
            "policy_version": "api-test-v1",
        },
    }
    return payload


def test_policy_file_overrides_demo_defaults(tmp_path):
    app = create_app(
        tmp_path / "state.sqlite3",
        default_policy={"review_capacity": 1, "policy_version": "file-v1"},
    )
    with TestClient(app) as client:
        policy = client.get("/api/demo").json()["policy"]
    assert policy["review_capacity"] == 1
    assert policy["policy_version"] == "file-v1"
    assert policy["confidence_threshold"] == 0.85


def test_health_meta_and_static_shell(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "version": "0.1.0", "mode": "local_prototype"}
    meta = client.get("/api/meta").json()
    assert meta["model_available"] is False
    assert meta["model"] is None
    assert meta["labels"] == []
    assert meta["max_records"] == 10000
    assert isinstance(meta["model_limitations"], list) and meta["model_limitations"]
    assert "authentication" in meta["notice"].lower()
    page = client.get("/")
    assert page.status_code == 200
    assert "ReviewFlow" in page.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_demo_batch_is_fictional_and_routes_by_confidence(client):
    demo = client.get("/api/demo").json()
    assert demo["model"]["id"] == "fictional-demo"
    assert "not real users" in demo["model"]["notice"].lower()
    batch = create_demo(client)
    assert batch["records_total"] == 6
    items = {
        item["id"]: item for item in client.get(f"/api/batches/{batch['id']}/items").json()["items"]
    }
    assert items["demo-001"]["status"] == "auto_routed"
    assert items["demo-005"]["status"] == "review_queued"
    assert items["demo-005"]["routing_reason"] == "ambiguous_top_tie"
    assert items["demo-002"]["status"] == "pending"
    assert items["demo-004"]["status"] == "review_queued"
    stats = client.get(f"/api/batches/{batch['id']}/stats").json()
    assert stats["auto_count"] == 3
    assert stats["queued_count"] == 2
    assert stats["pending_count"] == 1


def test_invalid_batches_are_rejected_atomically(client):
    payload = score_batch(
        records=[{"id": "r1", "text": "x", "scores": {"alpha": 0.5, "beta": 0.3, "gamma": 0.1}}]
    )
    response = client.post("/api/batches", json=payload)
    assert response.status_code == 422
    assert client.get("/api/batches").json() == []
    duplicate = score_batch(
        records=[{**score_batch()["records"][0]}, {**score_batch()["records"][0]}]
    )
    assert client.post("/api/batches", json=duplicate).status_code == 422
    extra = {**score_batch(), "unexpected": True}
    assert client.post("/api/batches", json=extra).status_code == 422
    bad_policy = score_batch(policy={"confidence_threshold": 2})
    assert client.post("/api/batches", json=bad_policy).status_code == 422


def test_review_capacity_flow_and_exports(client):
    batch = create_demo(client)
    batch_id = batch["id"]
    assert client.get("/api/batches/missing").status_code == 404
    assert client.get(f"/api/batches/{batch_id}/items/missing").status_code == 404

    approve = client.post(
        f"/api/batches/{batch_id}/items/demo-005/review",
        json={
            "action": "approve",
            "label": None,
            "reviewer": "tester",
            "notes": "tie is clear",
            "expected_revision": 0,
        },
    )
    assert approve.status_code == 200, approve.text
    assert approve.json()["status"] == "reviewed"
    assert approve.json()["decision_source"] == "human"
    repeated = client.post(
        f"/api/batches/{batch_id}/items/demo-005/review",
        json={
            "action": "unable",
            "label": None,
            "reviewer": "tester",
            "notes": "",
            "expected_revision": 1,
        },
    )
    assert repeated.status_code == 409
    stale = client.post(
        f"/api/batches/{batch_id}/items/demo-004/review",
        json={
            "action": "correct",
            "label": "card_not_working",
            "reviewer": "tester",
            "notes": "",
            "expected_revision": 9,
        },
    )
    assert stale.status_code == 409
    corrected = client.post(
        f"/api/batches/{batch_id}/items/demo-004/review",
        json={
            "action": "correct",
            "label": "card_not_working",
            "reviewer": "tester",
            "notes": "not a balance question",
            "expected_revision": 0,
        },
    )
    assert corrected.status_code == 200
    assert corrected.json()["final_label"] == "card_not_working"

    capacity = client.post(
        f"/api/batches/{batch_id}/capacity",
        json={"additional": 1, "actor": "supervisor", "expected_revision": 0},
    )
    assert capacity.status_code == 200
    assert capacity.json()["revision"] == 1
    assert capacity.json()["review_capacity"] == 3
    promoted = client.get(f"/api/batches/{batch_id}/items/demo-002").json()
    assert promoted["status"] == "review_queued"
    conflict = client.post(
        f"/api/batches/{batch_id}/capacity",
        json={"additional": 1, "actor": "supervisor", "expected_revision": 0},
    )
    assert conflict.status_code == 409

    stats = client.get(f"/api/batches/{batch_id}/stats").json()
    assert stats["reviewed_count"] == 2
    assert stats["corrected_count"] == 1
    assert stats["review_capacity"] == 3

    export = client.get(f"/api/batches/{batch_id}/export.csv")
    assert export.status_code == 200
    assert export.headers["content-type"].startswith("text/csv")
    assert "final_label" in export.text.splitlines()[0]
    events = client.get(f"/api/batches/{batch_id}/events.json")
    assert events.status_code == 200
    assert "attachment" in events.headers["content-disposition"]
    parsed = json.loads(events.text)
    assert [event["event"] for event in parsed][0] == "batch_created"
    assert {event["event"] for event in parsed} >= {
        "review_approve",
        "review_correct",
        "capacity_added",
    }
    stored = client.get(f"/api/batches/{batch_id}/events").json()
    assert stored == parsed


def test_csv_export_neutralises_spreadsheet_formulas(client):
    batch = client.post("/api/batches", json=score_batch()).json()
    export = client.get(f"/api/batches/{batch['id']}/export.csv").text
    assert "'=1+1 plus text" in export
    assert "\n=1+1" not in export


def test_search_status_and_pagination_validation(client):
    batch = create_demo(client)
    batch_id = batch["id"]
    page = client.get(f"/api/batches/{batch_id}/items", params={"limit": 2, "offset": 2})
    assert page.status_code == 200
    assert page.json()["total"] == 6
    assert len(page.json()["items"]) == 2
    queued = client.get(f"/api/batches/{batch_id}/items", params={"status": "review_queued"})
    assert queued.json()["total"] == 2
    search = client.get(f"/api/batches/{batch_id}/items", params={"query": "DEMO-005"})
    assert search.json()["total"] == 1
    assert client.get(f"/api/batches/{batch_id}/items", params={"limit": 0}).status_code == 422
    assert client.get(f"/api/batches/{batch_id}/items", params={"limit": 500}).status_code == 422
    assert (
        client.get(f"/api/batches/{batch_id}/items", params={"query": "x" * 600}).status_code == 422
    )
    assert (
        client.get(f"/api/batches/{batch_id}/items", params={"status": "forged"}).status_code == 422
    )


def test_score_mode_csv_import_infers_vocabulary(client):
    csv_body = (
        b"id,text,score::alpha,score::beta,score::gamma\n"
        b"row-1,alpha message,0.9,0.05,0.05\n"
        b'row-2,"beta, quoted message",0.1,0.8,0.1\n'
    )
    response = client.post(
        "/api/batches/csv",
        files={"file": ("scores.csv", csv_body, "text/csv")},
        data={
            "name": "csv scores",
            "policy_json": json.dumps({"confidence_threshold": 0.8, "review_capacity": 1}),
        },
    )
    assert response.status_code == 201, response.text
    batch = response.json()
    assert batch["labels"] == ["alpha", "beta", "gamma"]
    assert batch["model"]["mode"] == "user_supplied_scores"
    assert batch["records_total"] == 2


def test_text_mode_without_model_is_rejected(client):
    response = client.post(
        "/api/batches/text",
        json={
            "name": "no model",
            "records": [{"id": "t1", "text": "where is my card"}],
            "policy": {"confidence_threshold": 0.8, "review_capacity": 1},
        },
    )
    assert response.status_code == 503
    text_csv = b"id,text\nt1,where is my card\n"
    response = client.post(
        "/api/batches/csv",
        files={"file": ("text.csv", text_csv, "text/csv")},
        data={"name": "text csv", "policy_json": "{}"},
    )
    assert response.status_code == 503


def test_text_mode_with_trusted_model(text_client):
    meta = text_client.get("/api/meta").json()
    assert meta["model_available"] is True
    assert meta["model"]["id"] == "tiny-api-model"
    assert meta["labels"] == MODEL_LABELS
    response = text_client.post(
        "/api/batches/text",
        json={
            "name": "model batch",
            "records": [{"id": "t1", "text": "where is my new card"}],
            "policy": {"confidence_threshold": 0.5, "review_capacity": 1},
        },
    )
    assert response.status_code == 201, response.text
    batch = response.json()
    assert batch["labels"] == MODEL_LABELS
    assert batch["model"]["id"] == "tiny-api-model"
    item = text_client.get(f"/api/batches/{batch['id']}/items/t1").json()
    assert abs(sum(item["scores"].values()) - 1.0) < 1e-9
    blank = text_client.post(
        "/api/batches/text",
        json={
            "name": "blank",
            "records": [{"id": "t1", "text": "   "}],
            "policy": {"confidence_threshold": 0.5, "review_capacity": 1},
        },
    )
    assert blank.status_code == 422


def test_write_requests_require_same_origin(client):
    payload = demo_batch()
    cross = client.post("/api/batches", json=payload, headers={"Origin": "http://evil.example"})
    assert cross.status_code == 403
    same = client.post("/api/batches", json=payload, headers={"Origin": "http://testserver"})
    assert same.status_code == 201


def test_oversized_json_body_is_rejected(client):
    payload = demo_batch()
    payload["records"] = payload["records"] * 5000
    body = json.dumps(payload)
    assert len(body) > 5 * 1024 * 1024
    response = client.post(
        "/api/batches", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 413
