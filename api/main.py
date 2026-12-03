"""FastAPI inference service.

Run locally:
    uvicorn api.main:app --reload --port 8000

The model bundle is read from `AIRLINE_MODEL_DIR` (default: artifacts/model).
"""

from __future__ import annotations

import io
import os
from functools import lru_cache
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from airline_satisfaction.predict import Predictor

app = FastAPI(
    title="Legacy Airline Satisfaction Demo",
    description=(
        "Archived competition-model demo: 21 features, positive label=satisfied. "
        "Not the independent reliability study; no calibrated refusal policy or production validation."
    ),
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Passenger(BaseModel):
    """One passenger row. Field names are API-friendly snake_case versions."""

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        json_schema_extra={
            "example": {
                "age": 47,
                "flight_distance": 1234,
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
        },
    )

    age: int = Field(ge=0, le=120)
    flight_distance: int = Field(ge=0)
    inflight_wifi_service: int = Field(ge=0, le=5)
    departure_arrival_time_convenient: int = Field(ge=0, le=5)
    ease_of_online_booking: int = Field(ge=0, le=5)
    gate_location: int = Field(ge=0, le=5)
    food_and_drink: int = Field(ge=0, le=5)
    online_boarding: int = Field(ge=0, le=5)
    seat_comfort: int = Field(ge=0, le=5)
    inflight_entertainment: int = Field(ge=0, le=5)
    on_board_service: int = Field(ge=0, le=5)
    leg_room_service: int = Field(ge=0, le=5)
    baggage_handling: int = Field(ge=0, le=5)
    checkin_service: int = Field(ge=0, le=5)
    cleanliness: int = Field(ge=0, le=5)
    departure_delay_in_minutes: int = Field(ge=0)
    arrival_delay_in_minutes: float = Field(ge=0)
    gender: Literal["Male", "Female"]
    customer_type: Literal["Loyal Customer", "disloyal Customer"]
    type_of_travel: Literal["Personal Travel", "Business travel"]
    travel_class: Literal["Eco", "Eco Plus", "Business"]

    def to_record(self) -> dict[str, object]:
        return {
            "Age": self.age,
            "Flight Distance": self.flight_distance,
            "Inflight wifi service": self.inflight_wifi_service,
            "Departure/Arrival time convenient": self.departure_arrival_time_convenient,
            "Ease of Online booking": self.ease_of_online_booking,
            "Gate location": self.gate_location,
            "Food and drink": self.food_and_drink,
            "Online boarding": self.online_boarding,
            "Seat comfort": self.seat_comfort,
            "Inflight entertainment": self.inflight_entertainment,
            "On-board service": self.on_board_service,
            "Leg room service": self.leg_room_service,
            "Baggage handling": self.baggage_handling,
            "Checkin service": self.checkin_service,
            "Cleanliness": self.cleanliness,
            "Departure Delay in Minutes": self.departure_delay_in_minutes,
            "Arrival Delay in Minutes": self.arrival_delay_in_minutes,
            "Gender": self.gender,
            "Customer Type": self.customer_type,
            "Type of Travel": self.type_of_travel,
            "Class": self.travel_class,
        }


class PredictionResponse(BaseModel):
    satisfaction_probability: float
    satisfied: bool
    threshold: float
    model: str


class BatchRequest(BaseModel):
    passengers: list[Passenger]


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    model_dir = os.environ.get("AIRLINE_MODEL_DIR", "artifacts/model")
    try:
        return Predictor(model_dir)
    except Exception as exc:  # pragma: no cover - depends on local artifacts
        raise HTTPException(status_code=503, detail=f"model not available: {exc}") from exc


def _response(probability: float, threshold: float) -> PredictionResponse:
    predictor = get_predictor()
    return PredictionResponse(
        satisfaction_probability=round(float(probability), 6),
        satisfied=bool(probability >= threshold),
        threshold=threshold,
        model=predictor.model_name,
    )


@app.get("/")
def root() -> dict[str, object]:
    return {
        "name": "Airline Satisfaction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "model": "/model",
    }


@app.get("/health")
def health() -> dict[str, object]:
    try:
        predictor = get_predictor()
    except HTTPException:
        return {"status": "degraded", "model": None}
    return {"status": "ok", "model": predictor.model_name}


@app.post("/predict", response_model=PredictionResponse)
def predict(passenger: Passenger, threshold: float = 0.5) -> PredictionResponse:
    frame = pd.DataFrame([passenger.to_record()])
    probability = float(get_predictor().predict_frame(frame)[0])
    return _response(probability, threshold)


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest, threshold: float = 0.5) -> BatchResponse:
    if not request.passengers:
        return BatchResponse(predictions=[])
    frame = pd.DataFrame([p.to_record() for p in request.passengers])
    probabilities = get_predictor().predict_frame(frame)
    return BatchResponse(
        predictions=[_response(float(p), threshold) for p in np.asarray(probabilities).ravel()]
    )


@app.get("/model")
def model_info() -> dict[str, object]:
    predictor = get_predictor()
    metadata = predictor.metadata or {}
    return {
        "model": predictor.model_name,
        "version": metadata.get("version"),
        "oof_auc": metadata.get("oof_auc"),
        "threshold": metadata.get("threshold", 0.5),
        "n_features": len(predictor.builder.feature_columns),
        "features": predictor.builder.feature_columns,
    }


@app.post("/predict/csv")
async def predict_csv(
    file: Annotated[UploadFile, File()],
    threshold: float = 0.5,
) -> Response:
    """Score a CSV file and return `id,satisfaction,prediction`."""

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="upload a .csv file")
    raw = await file.read()
    try:
        frame = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid CSV: {exc}") from exc
    if frame.empty:
        raise HTTPException(status_code=400, detail="CSV is empty")

    try:
        probabilities = get_predictor().predict_frame(frame)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=f"missing columns: {exc}") from exc

    ids = frame["id"] if "id" in frame.columns else pd.Series(np.arange(len(frame)))
    out = pd.DataFrame({"id": ids, "satisfaction": probabilities})
    out["prediction"] = (out["satisfaction"] >= threshold).astype(int)
    return Response(
        content=out.to_csv(index=False),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="predictions.csv"'},
    )
