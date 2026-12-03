from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from airline_satisfaction.research.sfo import (
    SFOPreprocessor,
    group_partitions,
    parse_ratings,
    prepare_sfo,
)
from airline_satisfaction.research.sfo_run import cluster_loss_intervals, weighted_metrics
from airline_satisfaction.research.sfo_sources import Q7_FEATURES, validate_file


def sample(n=80):
    frame = pd.DataFrame({c: np.arange(n) % 7 for c in Q7_FEATURES})
    frame["Q7ALL"] = np.tile([1, 2, 3, 4, 5, 0, 6, "Blank"], n // 8)
    frame["RESPNUM"] = np.arange(n)
    frame["RUNID"] = np.arange(n) // 4
    frame["WEIGHT"] = np.linspace(0.5, 1.5, n)
    frame["NETPRO"] = 10
    return frame


def test_label_filter_precedes_binary_conversion():
    source = prepare_sfo(sample(), 2017)
    assert source.audit["raw_rows"] == 80
    assert len(source.y) == 50
    assert source.y.sum() == 30
    assert set(source.x) == set(
        Q7_FEATURES
        + [f"blank__{c}" for c in Q7_FEATURES]
        + [f"not_applicable__{c}" for c in Q7_FEATURES]
    )
    assert not {"Q7ALL", "NETPRO", "RESPNUM", "RUNID", "WEIGHT"} & set(source.x)


def test_blank_not_applicable_and_ratings_differ():
    frame = sample()
    frame["Q7ALL"] = 4
    frame.loc[:2, "Q7ART"] = [0, 6, 5]
    source = prepare_sfo(frame, 2016)
    assert source.x.loc[0, "blank__Q7ART"] == 1
    assert source.x.loc[0, "not_applicable__Q7ART"] == 0
    assert source.x.loc[1, "not_applicable__Q7ART"] == 1
    assert source.x.loc[1, "blank__Q7ART"] == 0
    assert source.x.loc[:1, "Q7ART"].isna().all()
    assert source.x.loc[2, "Q7ART"] == 5


@pytest.mark.parametrize("bad", [7, -1, 2.5, "bad"])
def test_unknown_rating_code_rejected(bad):
    with pytest.raises(ValueError):
        parse_ratings(pd.Series([1, bad]), name="Q7ART")


def test_group_splits_are_exhaustive_and_disjoint():
    groups = np.repeat(np.arange(40), 3)
    splits = group_partitions(groups, 42)
    assert sum(map(len, splits.values())) == 120
    names = list(splits)
    for i, name in enumerate(names):
        for other in names[i + 1 :]:
            assert not set(groups[splits[name]]) & set(groups[splits[other]])
    again = group_partitions(groups, 42)
    for name in splits:
        np.testing.assert_array_equal(splits[name], again[name])


def test_imputation_fits_training_only_and_preserves_indicators():
    source = prepare_sfo(sample(), 2016)
    prep = SFOPreprocessor.fit(source.x.iloc[:20])
    medians = dict(prep.medians)
    test = source.x.iloc[20:].copy()
    test["Q7ART"] = np.nan
    transformed = prep.transform(test)
    assert transformed.Q7ART.eq(medians["Q7ART"]).all()
    pd.testing.assert_series_equal(test["blank__Q7ART"], transformed["blank__Q7ART"])
    assert prep.medians == medians


def test_weights_are_not_target_or_predictor():
    source = prepare_sfo(sample(), 2017)
    original = source.y.copy()
    frame = sample()
    frame.WEIGHT *= 10
    changed = prepare_sfo(frame, 2017)
    np.testing.assert_array_equal(changed.y, original)
    pd.testing.assert_frame_equal(source.x, changed.x)
    frame.loc[0, "WEIGHT"] = 0
    with pytest.raises(ValueError):
        prepare_sfo(frame, 2017)


def test_weighted_metrics_and_cluster_bootstrap():
    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([0.1, 0.8, 0.3, 0.9, 0.2, 0.6])
    w = np.ones(6)
    metrics = weighted_metrics(y, p, w)
    assert metrics["accuracy_at_0_5"] == 1
    assert metrics["roc_auc"] == 1
    intervals = cluster_loss_intervals(y, np.stack([p, p]), [1, 1, 2, 2, 3, 3], w, iterations=20)
    assert intervals["log_loss"]["clusters"] == 3
    assert intervals["log_loss"]["ci95"][0] <= intervals["log_loss"]["ci95"][1]
    assert intervals["log_loss"]["mean"] == pytest.approx(metrics["log_loss"])


def test_official_download_validator_rejects_html_as_pdf(tmp_path):
    path = tmp_path / "codebook_2017.pdf"
    path.write_bytes(b"<html>" * 100)
    with pytest.raises(ValueError, match="Not a PDF"):
        validate_file(path)
