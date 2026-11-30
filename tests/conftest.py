from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from airline_satisfaction.config import FEATURE_COLUMNS, ID_COL, TARGET


def make_frames(n: int = 600, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ratings = rng.integers(0, 6, size=(n, 13))
    data: dict[str, object] = {
        "Age": rng.integers(18, 75, n),
        "Flight Distance": rng.integers(50, 4000, n),
        "Departure Delay in Minutes": rng.integers(0, 180, n),
        "Arrival Delay in Minutes": rng.integers(0, 180, n).astype(float),
        "Gender": rng.choice(["Male", "Female"], n),
        "Customer Type": rng.choice(["Loyal Customer", "disloyal Customer"], n),
        "Type of Travel": rng.choice(["Personal Travel", "Business travel"], n),
        "Class": rng.choice(["Eco", "Eco Plus", "Business"], n),
    }
    for i, col in enumerate(
        [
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
    ):
        data[col] = ratings[:, i]
    frame = pd.DataFrame(data)
    logits = (ratings.mean(axis=1) - 3.0) * 1.5 + rng.normal(0, 0.5, n)
    frame[TARGET] = (logits > 0).astype(bool)
    frame.insert(0, ID_COL, np.arange(n))
    train = frame[FEATURE_COLUMNS + [TARGET, ID_COL]].copy()
    test = frame[FEATURE_COLUMNS + [ID_COL]].copy()
    test[ID_COL] = test[ID_COL] + 10_000
    sample = pd.DataFrame({ID_COL: test[ID_COL], TARGET: 0.5})
    return train, test, sample


@pytest.fixture()
def toy_frames():
    return make_frames()


@pytest.fixture()
def toy_original():
    np.random.default_rng(11)
    n = 300
    base = make_frames(n=n, seed=11)[0].drop(columns=[ID_COL])
    base[TARGET] = np.where(base[TARGET], "satisfied", "neutral or dissatisfied")
    return base
