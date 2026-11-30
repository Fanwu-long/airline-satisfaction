"""API smoke tests. These do not require a trained model."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from api import main  # noqa: E402


class _FakeBuilder:
    feature_columns = ["Age", "Flight Distance", "Class"]


class _FakePredictor:
    model_name = "fake"
    metadata = {"version": "test", "oof_auc": 0.9, "threshold": 0.5}
    builder = _FakeBuilder()

    def predict_frame(self, frame):
        return np.full(len(frame), 0.73)


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    main._PREDICTOR = _FakePredictor()
    monkeypatch.setattr(main, "get_predictor", lambda: _FakePredictor())
    yield


def _payload():
    return {
        "age": 36,
        "flight_distance": 694,
        "inflight_wifi_service": 4,
        "departure_arrival_time_convenient": 4,
        "ease_of_online_booking": 4,
        "gate_location": 3,
        "food_and_drink": 1,
        "online_boarding": 4,
        "seat_comfort": 1,
        "inflight_entertainment": 1,
        "on_board_service": 3,
        "leg_room_service": 4,
        "baggage_handling": 4,
        "checkin_service": 3,
        "cleanliness": 1,
        "departure_delay_in_minutes": 0,
        "arrival_delay_in_minutes": 0,
        "gender": "Female",
        "customer_type": "Loyal Customer",
        "type_of_travel": "Personal Travel",
        "travel_class": "Eco",
    }


def test_health():
    client = TestClient(main.app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict():
    client = TestClient(main.app)
    response = client.post("/predict", json=_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["satisfaction_probability"] == 0.73
    assert body["satisfied"] is True
    assert body["model"] == "fake"


def test_batch():
    client = TestClient(main.app)
    response = client.post("/predict/batch", json={"passengers": [_payload(), _payload()]})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_model_info():
    client = TestClient(main.app)
    response = client.get("/model")
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "fake"
    assert body["n_features"] == 3


def test_predict_csv():
    client = TestClient(main.app)
    csv = "id,Age,Flight Distance,Class\n1,30,100,Eco\n2,40,900,Business\n"
    response = client.post(
        "/predict/csv",
        files={"file": ("passengers.csv", csv, "text/csv")},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    lines = response.text.strip().splitlines()
    assert lines[0] == "id,satisfaction,prediction"
    assert len(lines) == 3
    assert "0.73" in response.text
