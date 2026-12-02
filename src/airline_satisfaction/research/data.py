"""Source-separated survey data, fixed sample budgets, and missingness stress tests."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CATEGORICAL = ["Gender", "Customer Type", "Type of Travel", "Class"]
RATINGS = [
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
    "Inflight service",
    "Cleanliness",
]
FEATURES = [
    "Age",
    "Flight Distance",
    *RATINGS,
    "Departure Delay in Minutes",
    "Arrival Delay in Minutes",
    *CATEGORICAL,
]
LABELS = {"satisfied": 0, "neutral or dissatisfied": 1}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_hash(frame: pd.DataFrame) -> np.ndarray:
    canonical = frame[FEATURES].copy()
    for col in FEATURES:
        if col in CATEGORICAL:
            canonical[col] = canonical[col].astype("string").fillna("<missing>")
        else:
            canonical[col] = pd.to_numeric(canonical[col], errors="raise").astype("Float64")
    return pd.util.hash_pandas_object(canonical, index=False).to_numpy(dtype=np.uint64)


def prepare_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Validate and deduplicate exact feature records; refuse conflicting labels."""
    missing = sorted(set([*FEATURES, "id", "satisfaction"]) - set(raw.columns))
    if missing:
        raise ValueError(f"Missing source survey columns: {missing}")
    if raw["id"].isna().any() or raw["id"].duplicated().any():
        raise ValueError("Source ids must be non-null and unique")
    target = raw["satisfaction"].map(LABELS)
    if target.isna().any():
        raise ValueError("Unexpected labels: expected satisfied / neutral or dissatisfied")
    frame = raw[["id", *FEATURES]].copy()
    frame["target_non_satisfied"] = target.astype(np.int8)
    frame["record_hash"] = feature_hash(frame)
    counts = frame.groupby("record_hash")["target_non_satisfied"].nunique()
    if (counts > 1).any():
        raise ValueError("Conflicting labels for identical feature records; audit before splitting")
    before = len(frame)
    frame = frame.drop_duplicates("record_hash").reset_index(drop=True)
    return frame, before - len(frame)


@dataclass
class SurveyPartitions:
    frames: dict[str, pd.DataFrame]
    manifest: dict

    def xy(self, split: str) -> tuple[pd.DataFrame, np.ndarray]:
        frame = self.frames[split]
        return frame[FEATURES].copy(), frame["target_non_satisfied"].to_numpy(dtype=np.int64)

    def save_private_manifest(self, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {}
        for name, frame in self.frames.items():
            payload[name + "_ids"] = frame["id"].to_numpy()
            payload[name + "_hashes"] = frame["record_hash"].to_numpy()
        np.savez_compressed(destination, **payload)


def _take(pool: pd.DataFrame, count: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if count < 2 or count >= len(pool):
        raise ValueError("Each requested split must contain at least 2 rows and leave unused rows")
    chosen, remaining = train_test_split(
        np.arange(len(pool)),
        train_size=count,
        random_state=seed,
        stratify=pool["target_non_satisfied"],
    )
    return pool.iloc[chosen].reset_index(drop=True), pool.iloc[remaining].reset_index(drop=True)


def load_partitions(
    source_dir: str | Path,
    *,
    train_rows: int = 20_000,
    tune_rows: int = 4_000,
    probability_rows: int = 4_000,
    conformal_rows: int = 4_000,
    test_rows: int = 0,
    split_seed: int = 20261202,
) -> SurveyPartitions:
    """Use only original/train.csv and original/test.csv; no teacher or competition data.

    The supplied test boundary is preserved. It is not claimed to be a pristine,
    never-seen benchmark: the earlier competition teacher used this source's labels.
    None of those trained artifacts are reused in this experiment.
    """
    root = Path(source_dir)
    train_path, test_path = root / "train.csv", root / "test.csv"
    train, train_duplicates = prepare_frame(pd.read_csv(train_path))
    test, test_duplicates = prepare_frame(pd.read_csv(test_path))
    if set(train["id"]) & set(test["id"]):
        raise ValueError("Overlapping source train/test ids")
    if set(train["record_hash"]) & set(test["record_hash"]):
        raise ValueError("Exact feature duplicates cross source train/test boundary")
    frames: dict[str, pd.DataFrame] = {}
    remaining = train
    sizes = {
        "train": train_rows,
        "tune": tune_rows,
        "probability_calibration": probability_rows,
        "conformal_calibration": conformal_rows,
    }
    if sum(sizes.values()) >= len(train):
        raise ValueError("Requested sample budget exhausts original train partition")
    for index, (name, size) in enumerate(sizes.items()):
        frames[name], remaining = _take(remaining, size, split_seed + index)
    if test_rows:
        if test_rows > len(test):
            raise ValueError("Requested test subset exceeds available test rows")
        if test_rows < len(test):
            test, _ = _take(test, test_rows, split_seed + 10)
    frames["test"] = test
    validate_disjoint(frames)
    manifest = {
        "source": "teejmahal20/airline-passenger-satisfaction",
        "source_files_sha256": {
            "train.csv": file_sha256(train_path),
            "test.csv": file_sha256(test_path),
        },
        "positive_class": "neutral or dissatisfied",
        "negative_class": "satisfied",
        "feature_columns": FEATURES,
        "rating_columns": RATINGS,
        "split_seed": split_seed,
        "source_train_rows_after_dedup": len(train),
        "unused_source_train_rows": len(remaining),
        "dropped_exact_duplicates": {"train": train_duplicates, "test": test_duplicates},
        "original_source_feature_count": len(FEATURES),
        "partitions": {
            name: {
                "n": len(frame),
                "positive_rate": float(frame["target_non_satisfied"].mean()),
                "record_hash_sha256": hashlib.sha256(
                    frame["record_hash"].to_numpy().tobytes()
                ).hexdigest(),
            }
            for name, frame in frames.items()
        },
        "limitations": [
            "Survey collection provenance and data redistribution license are not independently verified.",
            "No airline identifier or timestamp: no cross-airline or temporal validation claim.",
            "Exact duplicate audit is not proof of independence or absence of near duplicates.",
            "Legacy competition teacher used source test labels; never reuse that model here.",
            "General satisfaction item is withheld, not simulated as an observed feature.",
            "Zero service ratings are preserved: they may mean not applicable, not dissatisfaction.",
        ],
    }
    return SurveyPartitions(frames, manifest)


def validate_disjoint(frames: dict[str, pd.DataFrame]) -> None:
    names = list(frames)
    for i, name in enumerate(names):
        for other in names[i + 1 :]:
            if set(frames[name]["id"]) & set(frames[other]["id"]):
                raise ValueError(f"Row ids overlap: {name}/{other}")
            if set(frames[name]["record_hash"]) & set(frames[other]["record_hash"]):
                raise ValueError(f"Feature records overlap: {name}/{other}")


def stress_frames(clean: pd.DataFrame, seed: int = 20261202) -> dict[str, pd.DataFrame]:
    """Synthetic diagnostic shifts. These are not observed real nonresponse mechanisms."""
    out = {"clean": clean.copy()}
    for fraction in (0.10, 0.30):
        frame = clean.copy()
        # Same random draws at both rates give nested masks; identical across models/seeds.
        mask = np.random.default_rng(seed).random((len(frame), len(RATINGS))) < fraction
        frame[RATINGS] = frame[RATINGS].astype(float).mask(mask)
        out[f"missing_{int(fraction * 100)}pct"] = frame
    outage = clean.copy()
    outage[["Inflight wifi service", "Ease of Online booking", "Online boarding"]] = np.nan
    out["digital_ratings_outage"] = outage
    return out
