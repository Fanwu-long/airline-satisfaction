from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from airline_satisfaction.research.data import FEATURES, RATINGS
from airline_satisfaction.research.synthetic import (
    AUDIT_COLUMNS,
    GENERATOR_VERSION,
    TARGET,
    generate_survey,
    main,
)


def test_same_seed_is_exact_and_audit_explicit():
    a, ma = generate_survey(200, 42, "reference", "MAR", 0.2)
    b, mb = generate_survey(200, 42, "reference", "MAR", 0.2)
    pd.testing.assert_frame_equal(a, b)
    assert ma == mb
    assert set(FEATURES) <= set(a)
    assert a.is_synthetic.all() and a.origin.eq(GENERATOR_VERSION).all()
    assert ma["not_external_validation"] and not ma["source_data_used"]
    assert not ma["llm_labels_used"]
    assert not set(AUDIT_COLUMNS + [TARGET]) & set(FEATURES)
    assert a.true_probability.between(0, 1).all()
    assert set(a[TARGET]) == {0, 1}
    json.dumps(ma, allow_nan=False)


@pytest.mark.parametrize("mechanism", ["MCAR", "MAR", "MNAR"])
def test_masking_happens_after_labels_without_changing_nonratings(mechanism):
    clean, _ = generate_survey(500, 17, missingness="none")
    masked, meta = generate_survey(500, 17, missingness=mechanism, rate=0.3)
    other = [c for c in clean if c not in RATINGS]
    pd.testing.assert_frame_equal(clean[other], masked[other])
    observed = masked[RATINGS].notna()
    assert np.array_equal(clean[RATINGS].to_numpy()[observed], masked[RATINGS].to_numpy()[observed])
    assert abs(meta["actual_rate"] - 0.3) < 0.04
    assert not meta["missingness_mechanism"]["uses_target"]
    assert not meta["missingness_mechanism"]["uses_true_probability"]
    if mechanism == "MAR":
        assert not set(meta["missingness_mechanism"]["predictors"]) & set(RATINGS)


@pytest.mark.parametrize("mechanism", ["MCAR", "MAR", "MNAR"])
def test_rate_endpoints_and_zero_not_missing(mechanism):
    a, _ = generate_survey(1000, 3, missingness=mechanism, rate=0)
    assert not a[RATINGS].isna().any().any()
    assert (a[RATINGS] == 0).any().any()
    b, meta = generate_survey(1000, 3, missingness=mechanism, rate=1)
    assert b[RATINGS].isna().all().all()
    assert meta["actual_rate"] == 1
    np.testing.assert_array_equal(a[TARGET], b[TARGET])


def test_different_seed_and_shift_change_data():
    a, _ = generate_survey(500, 42)
    b, _ = generate_survey(500, 43)
    c, m = generate_survey(500, 42, regime="shifted")
    assert not a.equals(b) and not a.equals(c)
    assert m["regime_changes_from_reference"]


def test_cli_refuses_to_overwrite_and_marks_files(tmp_path):
    out = tmp_path / "new"
    assert main(["--out", str(out), "--rows", "50", "--missingness", "MNAR"]) == 0
    assert (out / "write.csv").exists()
    meta = json.loads((out / "manifest.json").read_text())
    assert meta["is_synthetic"] and meta["not_external_validation"]
    with pytest.raises(SystemExit):
        main(["--out", str(out)])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": -1},
        {"seed": -1},
        {"regime": "real"},
        {"missingness": "magic"},
        {"rate": 1.1},
        {"rate": float("nan")},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        generate_survey(**kwargs)


def test_full_suite_keeps_paired_conditions_and_distinct_cohorts(tmp_path):
    from airline_satisfaction.research.synthetic_suite import build_suite

    manifest = build_suite(tmp_path / "suite")
    assert manifest["csv_rows_total_including_paired_versions"] == 18500
    assert manifest["unique_simulation_ids"] == 9500
    assert len(manifest["files"]) == 10
    train = pd.read_csv(tmp_path / "suite/train.csv")
    valid = pd.read_csv(tmp_path / "suite/validation.csv")
    assert not set(train.synthetic_id) & set(valid.synthetic_id)
    for regime in ["reference", "shifted"]:
        complete = pd.read_csv(tmp_path / f"suite/test_{regime}_none.csv")
        assert not set(train.synthetic_id) & set(complete.synthetic_id)
        assert not set(valid.synthetic_id) & set(complete.synthetic_id)
        for mask in ["mcar", "mar", "mnar"]:
            partial = pd.read_csv(tmp_path / f"suite/test_{regime}_{mask}.csv")
            np.testing.assert_array_equal(complete.synthetic_id, partial.synthetic_id)
            np.testing.assert_array_equal(complete[TARGET], partial[TARGET])
            assert partial.is_synthetic.all()
    with pytest.raises(FileExistsError):
        build_suite(tmp_path / "suite")
