from __future__ import annotations

import numpy as np
import pytest

from airline_satisfaction.research.controlled import load_controlled_partitions
from airline_satisfaction.research.data import _take, prepare_frame


def test_new_holdout_comes_only_from_unused_source_train(tmp_path, toy_frames):
    raw = toy_frames[0].copy()
    raw["Inflight service"] = 3
    raw["satisfaction"] = np.where(raw["satisfaction"], "satisfied", "neutral or dissatisfied")
    raw.to_csv(tmp_path / "train.csv", index=False)
    cfg = {"source_dir": str(tmp_path), "holdout_rows": 100, "holdout_seed": 20261203}
    pilot = {
        "train_rows": 120,
        "tune_rows": 60,
        "probability_rows": 60,
        "conformal_rows": 60,
        "split_seed": 20261202,
    }
    data = load_controlled_partitions(cfg, pilot)
    pool, _ = prepare_frame(raw)
    for i, (split, size) in enumerate(
        zip(
            ["train", "tune", "probability_calibration", "conformal_calibration"],
            [120, 60, 60, 60],
            strict=True,
        )
    ):
        part, pool = _take(pool, size, pilot["split_seed"] + i)
        assert part.id.tolist() == data.frames[split].id.tolist()
    assert set(data.frames["test"].id).issubset(set(pool.id))
    assert data.manifest["pilot_unused_pool_rows"] == 300
    again = load_controlled_partitions(cfg, pilot)
    assert data.manifest == again.manifest
    cfg["source_train_hash_expected"] = "not-the-source-hash"
    with pytest.raises(ValueError, match="hash changed"):
        load_controlled_partitions(cfg, pilot)
