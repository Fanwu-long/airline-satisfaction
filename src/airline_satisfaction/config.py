"""Project-wide constants and path helpers."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TARGET = "satisfaction"
ID_COL = "id"

FEATURE_COLUMNS = [
    "Age",
    "Flight Distance",
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Cleanliness",
    "Departure Delay in Minutes",
    "Arrival Delay in Minutes",
    "Gender",
    "Customer Type",
    "Type of Travel",
    "Class",
]

RATING_COLUMNS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Cleanliness",
]

DELAY_COLUMNS = ["Departure Delay in Minutes", "Arrival Delay in Minutes"]

CATEGORICAL_COLUMNS = ["Gender", "Customer Type", "Type of Travel", "Class"]

# CatBoost benefits from treating Flight Distance as a categorical split feature
# because it is heavily rounded/repeated in the synthetic data.
CATBOOST_CATEGORICAL_COLUMNS = [*CATEGORICAL_COLUMNS, "Flight Distance"]

NUMERIC_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]

TARGET_LABELS = {0: "neutral or dissatisfied", 1: "satisfied"}

# Smoothed target-rate encoding, fitted on the *original* dataset only.
LOOKUP_PREFIX = "orig_rate__"
COMBO_NAME = "Travel|Class|Customer"
SMOOTH = 20.0
# Positive rate of the original Invistico dataset; replaced at fit time.
P0 = 0.43446258084385586

DEFAULT_COMPETITION = "playground-series-s6e10"
DEFAULT_ORIGINAL_DATASET = "teejmahal20/airline-passenger-satisfaction"

DEFAULT_SEED = 42
DEFAULT_FOLDS = 5


def default_data_dir() -> Path:
    """Return the data directory, honouring `AIRLINE_DATA_DIR`."""

    return Path(os.environ.get("AIRLINE_DATA_DIR", PROJECT_ROOT / "data")).expanduser().resolve()


def default_artifacts_dir() -> Path:
    """Return the artifact directory, honouring `AIRLINE_ARTIFACTS_DIR`."""

    raw = os.environ.get("AIRLINE_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")
    return Path(raw).expanduser().resolve()


def default_reports_dir() -> Path:
    """Return the reports directory, honouring `AIRLINE_REPORTS_DIR`."""

    raw = os.environ.get("AIRLINE_REPORTS_DIR", PROJECT_ROOT / "reports")
    return Path(raw).expanduser().resolve()
