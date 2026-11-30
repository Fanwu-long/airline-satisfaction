"""Loading, validation, and download helpers for the competition data."""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    CATEGORICAL_COLUMNS,
    DEFAULT_COMPETITION,
    DEFAULT_ORIGINAL_DATASET,
    FEATURE_COLUMNS,
    ID_COL,
    RATING_COLUMNS,
    TARGET,
)

LOGGER = logging.getLogger(__name__)

_TARGET_MAP = {
    True: 1,
    False: 0,
    "True": 1,
    "False": 0,
    "true": 1,
    "false": 0,
    "1": 1,
    "0": 0,
    "satisfied": 1,
    "neutral or dissatisfied": 0,
    "Satisfied": 1,
    "Neutral or dissatisfied": 0,
}


class DataError(ValueError):
    """Raised when the local data does not match the expected schema."""


@dataclass
class Dataset:
    """Container for the competition and optional original data."""

    train: pd.DataFrame
    test: pd.DataFrame
    sample: pd.DataFrame
    original: pd.DataFrame | None = None
    feature_columns: list[str] | None = None

    @property
    def y(self) -> np.ndarray:
        return self.train[TARGET].astype(int).to_numpy()

    @property
    def n_features(self) -> int:
        return len(self.feature_columns or FEATURE_COLUMNS)


def resolve_data_dir(path: str | Path | None = None) -> Path:
    from .config import default_data_dir

    return Path(path).expanduser().resolve() if path else default_data_dir()


def _run_kaggle(args: list[str]) -> None:
    exe = shutil.which("kaggle")
    if exe is None:
        raise DataError(
            "Kaggle CLI not found. Install it with `pip install kaggle` and configure "
            "`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`."
        )
    LOGGER.info("running: kaggle %s", " ".join(args))
    proc = subprocess.run([exe, *args], text=True, capture_output=True)
    if proc.returncode != 0:
        raise DataError(
            "Kaggle download failed. Check that you accepted the competition rules "
            f"and that your API token is valid.\n{proc.stderr.strip()}"
        )


def download_data(
    data_dir: str | Path | None = None,
    competition: str = DEFAULT_COMPETITION,
    original_dataset: str = DEFAULT_ORIGINAL_DATASET,
    force: bool = False,
) -> Path:
    """Download competition and original data with the Kaggle CLI.

    Parameters
    ----------
    data_dir:
        Destination root. Files land in `data_dir/raw` and `data_dir/original`.
    competition, original_dataset:
        Kaggle slugs.
    force:
        Re-download even when the expected CSV files already exist.
    """

    root = resolve_data_dir(data_dir)
    raw = root / "raw"
    original = root / "original"
    raw.mkdir(parents=True, exist_ok=True)
    original.mkdir(parents=True, exist_ok=True)

    expected_raw = [raw / "train.csv", raw / "test.csv"]
    expected_original = [original / "train.csv", original / "test.csv"]

    if force or not all(p.exists() for p in expected_raw):
        _run_kaggle(["competitions", "download", "-c", competition, "-p", str(raw), "--unzip"])
    if force or not all(p.exists() for p in expected_original):
        _run_kaggle(
            ["datasets", "download", "-d", original_dataset, "-p", str(original), "--unzip"]
        )

    missing = [str(p) for p in [*expected_raw, *expected_original] if not p.exists()]
    if missing:
        raise DataError(
            "Download finished but expected files are missing: "
            + ", ".join(missing)
            + ". The archive may have a nested folder; move train.csv/test.csv manually."
        )
    return root


def normalise_target(series: pd.Series) -> pd.Series:
    """Map bool/string/int labels to a nullable integer Series of 0/1."""

    mapped = series.map(lambda v: _TARGET_MAP.get(v, _TARGET_MAP.get(str(v), np.nan)))
    return mapped.astype("Float64")


def validate_competition_frame(
    df: pd.DataFrame,
    name: str,
    require_target: bool = True,
    check_ranges: bool = True,
) -> pd.DataFrame:
    """Validate a competition-style frame and return a normalised copy."""

    expected = [ID_COL, *FEATURE_COLUMNS]
    if require_target:
        expected.append(TARGET)
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise DataError(f"{name}: missing columns {missing}")
    if df[ID_COL].duplicated().any():
        raise DataError(f"{name}: duplicated {ID_COL} values")
    if df[ID_COL].isna().any():
        raise DataError(f"{name}: null ids")

    out = df.copy()
    if require_target:
        target = normalise_target(out[TARGET])
        if target.isna().any():
            bad = out.loc[target.isna(), TARGET].value_counts().head().to_dict()
            raise DataError(f"{name}: unmappable target values {bad}")
        out[TARGET] = target.astype(int)

    if check_ranges:
        for col in RATING_COLUMNS:
            values = pd.to_numeric(out[col], errors="coerce")
            if values.isna().any() and out[col].notna().any():
                raise DataError(f"{name}: non-numeric values in {col}")
            if ((values < 0) | (values > 5)).any():
                raise DataError(f"{name}: {col} outside [0, 5]")
        for col in [
            "Age",
            "Flight Distance",
            "Departure Delay in Minutes",
            "Arrival Delay in Minutes",
        ]:
            values = pd.to_numeric(out[col], errors="coerce")
            if (values < 0).any():
                raise DataError(f"{name}: negative values in {col}")
    return out


def _first_existing(directory: Path, names: list[str]) -> Path | None:
    for name in names:
        path = directory / name
        if path.exists():
            return path
    candidates = sorted(directory.glob("*.csv"))
    return candidates[0] if len(candidates) == 1 else None


def load_competition_data(data_dir: str | Path | None = None) -> Dataset:
    """Load the competition train/test/sample files and validate them."""

    root = resolve_data_dir(data_dir)
    raw = root / "raw"
    train_path = _first_existing(raw, ["train.csv"])
    test_path = _first_existing(raw, ["test.csv"])
    sample_path = _first_existing(raw, ["sample_submission.csv"])
    if train_path is None or test_path is None:
        raise DataError(
            f"Missing train.csv/test.csv in {raw}. Run `airline-satisfaction data --download`."
        )

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    train = validate_competition_frame(train, "train", require_target=True)
    test = validate_competition_frame(test, "test", require_target=False)
    if len(test) < 1:
        raise DataError("test frame is empty")

    if sample_path is not None:
        sample = pd.read_csv(sample_path)
        if ID_COL not in sample.columns or TARGET not in sample.columns:
            raise DataError("sample_submission must contain id and satisfaction")
    else:
        sample = pd.DataFrame({ID_COL: test[ID_COL], TARGET: 0.5})

    if set(sample[ID_COL]) != set(test[ID_COL]):
        raise DataError("sample_submission ids do not match test ids")

    LOGGER.info(
        "loaded competition data: train=%s test=%s positive_rate=%.5f",
        train.shape,
        test.shape,
        float(train[TARGET].mean()),
    )
    return Dataset(
        train=train, test=test, sample=sample, original=None, feature_columns=FEATURE_COLUMNS
    )


def load_original_data(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the original Invistico Airlines dataset (train + test) with a 0/1 target."""

    root = resolve_data_dir(data_dir)
    original_dir = root / "original"
    paths = sorted(original_dir.glob("*.csv"))
    if not paths:
        raise DataError(
            f"No CSV files in {original_dir}. Run `airline-satisfaction data --download`."
        )

    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame = frame.drop(
            columns=[c for c in frame.columns if str(c).startswith("Unnamed")], errors="ignore"
        )
        frame.columns = [str(c).strip() for c in frame.columns]
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)

    missing = [c for c in FEATURE_COLUMNS + [TARGET] if c not in raw.columns]
    if missing:
        raise DataError(f"original data missing columns {missing}")

    target = normalise_target(raw[TARGET])
    if target.isna().any():
        bad = raw.loc[target.isna(), TARGET].value_counts().head().to_dict()
        raise DataError(f"original data: unmappable target values {bad}")

    out = raw[[*FEATURE_COLUMNS, TARGET]].copy()
    out[TARGET] = target.astype(int)
    for col in CATEGORICAL_COLUMNS:
        out[col] = out[col].astype("string")
    LOGGER.info(
        "loaded original data: shape=%s positive_rate=%.5f", out.shape, float(out[TARGET].mean())
    )
    return out


def load_dataset(
    data_dir: str | Path | None = None,
    with_original: bool = True,
) -> Dataset:
    """Load competition data and, optionally, the original dataset."""

    dataset = load_competition_data(data_dir)
    if with_original:
        dataset.original = load_original_data(data_dir)
    return dataset


def stratified_subsample(
    train: pd.DataFrame,
    test: pd.DataFrame,
    max_rows: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a stratified subsample of train (and a proportional test subsample)."""

    if max_rows >= len(train):
        return train, test
    frac = max_rows / len(train)
    parts = [
        group.sample(max(1, int(round(len(group) * frac))), random_state=seed)
        for _, group in train.groupby(TARGET, sort=False)
    ]
    sampled = (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    n_test = max(1, int(round(len(test) * frac)))
    test_sampled = test.sample(n_test, random_state=seed).reset_index(drop=True)
    return sampled, test_sampled
