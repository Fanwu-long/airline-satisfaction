"""Small shared helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ID_COL, TARGET


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_submission(
    sample: pd.DataFrame,
    test_ids: pd.Series,
    predictions: np.ndarray,
    path: str | Path,
) -> pd.DataFrame:
    """Write `id,satisfaction` in sample-submission order."""

    if len(predictions) != len(test_ids):
        raise ValueError(f"prediction length {len(predictions)} != test length {len(test_ids)}")
    mapping = dict(zip(test_ids.to_numpy(), np.asarray(predictions, dtype=float), strict=False))
    out = sample.copy()
    out[TARGET] = out[ID_COL].map(mapping)
    if out[TARGET].isna().any():
        raise ValueError("some sample_submission ids were not scored")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out
