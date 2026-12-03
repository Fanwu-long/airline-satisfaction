"""Official SFO annual survey: strict rating semantics and group-separated transfer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .sfo_sources import Q7_FEATURES, sha256


@dataclass
class SFOYear:
    year: int
    raw: pd.DataFrame
    x: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    weights: np.ndarray
    audit: dict


def parse_ratings(series: pd.Series, *, name: str) -> pd.Series:
    text = series.astype("string").str.strip()
    allowed_missing = text.isna() | text.str.lower().isin(["blank", "", "nan"])
    value = pd.to_numeric(text.mask(allowed_missing), errors="coerce")
    invalid = (~allowed_missing & value.isna()) | (value.notna() & ~value.isin(range(7)))
    if invalid.any():
        raise ValueError(f"Unexpected codes in {name}: {text[invalid].unique().tolist()}")
    return value.astype(float)


def prepare_sfo(raw: pd.DataFrame, year: int) -> SFOYear:
    frame = raw.copy()
    frame.columns = frame.columns.str.strip().str.lstrip("*")
    required = set([*Q7_FEATURES, "Q7ALL", "RESPNUM", "RUNID", "WEIGHT"])
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing source fields: {sorted(required - set(frame.columns))}")
    if frame.RESPNUM.isna().any() or frame.RESPNUM.duplicated().any():
        raise ValueError("Respondent record ids must be unique within year")
    if frame.RUNID.isna().any():
        raise ValueError("RUNID is required for clustered splitting/evaluation")
    target = parse_ratings(frame.Q7ALL, name="Q7ALL")
    valid = target.between(1, 5)
    values = {c: parse_ratings(frame[c], name=c) for c in Q7_FEATURES}
    x = pd.DataFrame({c: s.where(s.between(1, 5)) for c, s in values.items()})
    for c, s in values.items():
        x[f"blank__{c}"] = (s.isna() | s.eq(0)).astype(float)
        x[f"not_applicable__{c}"] = s.eq(6).astype(float)
    weights = pd.to_numeric(frame.WEIGHT, errors="raise")
    if (~np.isfinite(weights)).any() or (weights <= 0).any():
        raise ValueError("Survey weights must be positive finite numbers")
    audit = {
        "year": year,
        "raw_rows": len(frame),
        "columns": len(frame.columns),
        "valid_target_rows": int(valid.sum()),
        "dropped_target_rows": int((~valid).sum()),
        "target_codes": {str(k): int(v) for k, v in frame.Q7ALL.astype(str).value_counts().items()},
        "target_definition": "Q7ALL in1..3 => low_overall_airport_rating=1; in4..5 =>0; exclude0/6/blank",
        "valid_target_positive_rate": float((target[valid] <= 3).mean()),
        "valid_target_run_groups": int(frame.loc[valid, "RUNID"].nunique()),
        "all_components_unrated_valid_target": int(
            x.loc[valid, Q7_FEATURES].isna().all(axis=1).sum()
        ),
        "rating_blank_fraction": {
            c: float((values[c].isna() | values[c].eq(0))[valid].mean()) for c in Q7_FEATURES
        },
        "rating_not_applicable_fraction": {
            c: float(values[c][valid].eq(6).mean()) for c in Q7_FEATURES
        },
        "feature_columns": x.columns.tolist(),
        "input_exclusions": [
            "Q7ALL",
            "NETPRO",
            "Q9ALL",
            "Q10SAFE",
            "comments",
            "RESPNUM",
            "RUNID",
            "WEIGHT",
            "flight/airline/geography/demographics/timing",
        ],
        "weight_range": [float(weights[valid].min()), float(weights[valid].max())],
    }
    keep = frame.loc[valid].reset_index(drop=True)
    return SFOYear(
        year,
        keep,
        x.loc[valid].reset_index(drop=True),
        (target[valid] <= 3).to_numpy(dtype=np.int64),
        keep.RUNID.to_numpy(),
        weights[valid].to_numpy(dtype=float),
        audit,
    )


def load_sfo(path: Path, year: int, expected_hash: str | None = None) -> SFOYear:
    if expected_hash and sha256(path) != expected_hash:
        raise ValueError("Source hash mismatch; audit the new version before running")
    return prepare_sfo(pd.read_csv(path), year)


def group_partitions(groups: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    groups = np.asarray(groups)
    unique = np.unique(groups)
    if len(unique) < 12:
        raise ValueError("At least12 survey RUNID groups are required")
    shuffled = np.random.default_rng(seed).permutation(unique)
    n = len(shuffled)
    sizes = [int(n * 0.60), int(n * 0.15), int(n * 0.125)]
    bounds = np.cumsum([0, *sizes, n - sum(sizes)])
    names = ["train", "tune", "probability_calibration", "conformal_calibration"]
    splits = {
        name: np.flatnonzero(np.isin(groups, shuffled[bounds[i] : bounds[i + 1]]))
        for i, name in enumerate(names)
    }
    if sum(map(len, splits.values())) != len(groups):
        raise AssertionError("Rows not exhausted by group partitions")
    return splits


@dataclass
class SFOPreprocessor:
    medians: dict[str, float]
    columns: tuple[str, ...]

    @classmethod
    def fit(cls, train: pd.DataFrame) -> SFOPreprocessor:
        if not len(train):
            raise ValueError("Empty training frame")
        medians = {
            c: float(train[c].median()) if train[c].notna().any() else 3.0 for c in Q7_FEATURES
        }
        return cls(medians, tuple(train.columns))

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.loc[:, self.columns].copy()
        out[Q7_FEATURES] = out[Q7_FEATURES].fillna(self.medians)
        if not np.isfinite(out.to_numpy(dtype=float)).all():
            raise ValueError("Nonfinite encoded inputs")
        return out


def audit_dataset(root: Path, config: dict) -> tuple[SFOYear, SFOYear, dict, dict]:
    train = load_sfo(root / "survey_2016.csv", 2016, config["expected_sha256"]["survey_2016.csv"])
    test = load_sfo(root / "survey_2017.csv", 2017, config["expected_sha256"]["survey_2017.csv"])
    if list(train.x.columns) != list(test.x.columns):
        raise ValueError("Year schemas differ")
    splits = group_partitions(train.groups, config["split_seed"])
    for name, ix in splits.items():
        if np.unique(train.y[ix]).size != 2:
            raise ValueError(f"One-class partition {name}; do not silently resample")
    groups_by_split = {name: set(train.groups[ix]) for name, ix in splits.items()}
    names = list(splits)
    for i, name in enumerate(names):
        for other in names[i + 1 :]:
            assert not groups_by_split[name] & groups_by_split[other]

    def common_hash(frame):
        return pd.util.hash_pandas_object(
            frame[Q7_FEATURES].astype("string").fillna("<NA>"), index=False
        )

    hashes16, hashes17 = common_hash(train.raw), common_hash(test.raw)
    audit = {
        "years": {"2016": train.audit, "2017": test.audit},
        "source_sha256": {name: sha256(root / name) for name in config["expected_sha256"]},
        "partitions_2016": {
            name: {
                "n": len(ix),
                "groups": len(groups_by_split[name]),
                "positive_rate": float(train.y[ix].mean()),
                "row_ids_sha256": hashlib.sha256(
                    train.raw.iloc[ix].RESPNUM.to_numpy().tobytes()
                ).hexdigest(),
            }
            for name, ix in splits.items()
        },
        "exact_14rating_rows_shared_across_years": int(hashes17.isin(hashes16).sum()),
        "overlap_interpretation": "Coarse ordinal response patterns can coincide for unrelated people; no stable cross-year identity; not proof of duplicate respondents.",
        "temporal_claim": "Train/calibrate on2016 survey batches, test on2017 annual survey. Not same-task airline-label validation, not future-year guarantee.",
    }
    return train, test, splits, audit


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("research/sfo_transfer/protocol.json"))
    parser.add_argument("--out", type=Path, default=Path("research/sfo_transfer/data_audit.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    _, _, _, audit = audit_dataset(Path(config["data_dir"]), config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "years": {
                    y: {
                        k: v
                        for k, v in a.items()
                        if k
                        in [
                            "raw_rows",
                            "valid_target_rows",
                            "dropped_target_rows",
                            "valid_target_positive_rate",
                            "valid_target_run_groups",
                        ]
                    }
                    for y, a in audit["years"].items()
                },
                "partitions": audit["partitions_2016"],
                "overlap": audit["exact_14rating_rows_shared_across_years"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
