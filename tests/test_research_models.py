from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

pytest.importorskip("torch")
pytest.importorskip("tabm")

import torch
from torch import Tensor, nn

from airline_satisfaction.research import models
from airline_satisfaction.research.models import FittedTabM, fit_tabm

_RATING_COLUMNS = (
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
)


@pytest.fixture(scope="module", autouse=True)
def _single_cpu_thread() -> Iterator[None]:
    """Tiny CPU batches do not benefit from a large BLAS thread pool."""
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture(scope="module")
def raw_frames() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(13)
    n_rows = 24
    train = pd.DataFrame(
        {
            "Gender": ["Female", "Male"] * (n_rows // 2),
            "Customer Type": ["Loyal Customer", "disloyal Customer"] * (n_rows // 2),
            "Type of Travel": ["Business travel", "Personal Travel"] * (n_rows // 2),
            "Class": pd.Categorical(
                ["Eco", "Business"] * (n_rows // 2),
                categories=["Eco", "Business", "validation-only-class"],
            ),
            "Age": rng.integers(18, 70, n_rows).astype(float),
            "Flight Distance": rng.integers(100, 2000, n_rows),
            "Departure Delay in Minutes": rng.integers(0, 30, n_rows),
            "Arrival Delay in Minutes": rng.integers(0, 30, n_rows).astype(float),
        }
    )
    for column in _RATING_COLUMNS:
        train[column] = rng.integers(0, 6, n_rows).astype(float)
    train.loc[0, "Inflight wifi service"] = 0.0
    train.loc[1, "Inflight wifi service"] = np.nan
    train.loc[2, "Arrival Delay in Minutes"] = np.nan
    # A train-only zero fallback is needed even if validation has this feature.
    train["Cleanliness"] = np.nan
    train.loc[3, "Gender"] = None
    valid = train.iloc[:7].copy()
    valid["Age"] = 1_000_000.0
    valid["Cleanliness"] = 5.0
    valid.loc[0, "Age"] = np.nan
    valid.loc[0, "Gender"] = "validation-only-gender"
    valid.loc[1, "Gender"] = None
    valid.loc[0, "Class"] = "validation-only-class"
    y_train = np.tile(np.array([0, 1], dtype=np.int64), n_rows // 2)
    y_valid = np.array([0, 1, 0, 1, 1, 0, 1], dtype=np.int64)
    assert train.shape == (24, 22)
    return train, y_train, valid, y_valid


@pytest.fixture(scope="module")
def tiny_fit(
    raw_frames: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
) -> tuple[FittedTabM, dict[str, Any]]:
    train_before = raw_frames[0].copy(deep=True)
    valid_before = raw_frames[2].copy(deep=True)
    fitted = fit_tabm(
        *raw_frames,
        seed=23,
        device="cpu",
        epochs=2,
        batch_size=8,
        patience=2,
        k=2,
        d_block=8,
    )
    pd.testing.assert_frame_equal(raw_frames[0], train_before)
    pd.testing.assert_frame_equal(raw_frames[2], valid_before)
    return fitted


def test_fit_tabm_cpu_probabilities_and_metadata(
    raw_frames: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    tiny_fit: tuple[FittedTabM, dict[str, Any]],
) -> None:
    _, _, valid, y_valid = raw_frames
    fitted, metadata = tiny_fit
    probabilities = fitted.predict_proba(valid)
    assert isinstance(probabilities, np.ndarray)
    assert probabilities.shape == (len(valid),)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert not fitted.model.training
    assert metadata["seed"] == 23
    assert metadata["epochs_ran"] == 2
    assert 1 <= metadata["best_epoch"] <= 2
    assert metadata["best_validation_log_loss"] == pytest.approx(
        log_loss(y_valid, probabilities, labels=[0, 1])
    )
    assert metadata["best_validation_log_loss"] == min(metadata["validation_log_loss_history"])
    assert metadata["fit_seconds"] > 0
    assert metadata["device"] == "cpu"
    assert metadata["peak_allocated_vram_mb"] == 0.0
    assert metadata["versions"]["tabm"]
    assert metadata["versions"]["torch"]
    assert metadata["tabm_config"]["arch_type"] == "tabm"
    assert metadata["tabm_config"]["num_embeddings"] is None
    assert metadata["tabm_config"]["n_blocks"] == 3
    assert metadata["tabm_config"]["k"] == 2
    assert metadata["tabm_config"]["d_block"] == 8
    assert metadata["tabm_config"]["n_num_features"] == 18
    assert len(metadata["tabm_config"]["cat_cardinalities"]) == 4
    assert metadata["optimizer"] == {"name": "AdamW", "lr": 1e-3, "weight_decay": 1e-4}
    assert metadata["is_tabm_dagger"] is False
    assert metadata["positive_label"] == 1
    assert metadata["positive_class"] == "neutral or dissatisfied"
    json.dumps(metadata, allow_nan=False)


def test_preprocessing_uses_only_training_rows_and_retains_zero(
    raw_frames: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    tiny_fit: tuple[FittedTabM, dict[str, Any]],
) -> None:
    train, _, valid, _ = raw_frames
    fitted, _ = tiny_fit
    processor = fitted.preprocessor
    assert set(_RATING_COLUMNS).issubset(processor.numeric_columns)
    numeric_train = train.loc[:, list(processor.numeric_columns)]
    expected_medians = numeric_train.median().fillna(0.0)
    imputed_train = numeric_train.fillna(expected_medians).to_numpy(dtype=float)
    expected_scaler = StandardScaler().fit(imputed_train)
    assert processor.scaler is not None
    np.testing.assert_array_equal(processor.numeric_medians, expected_medians.to_numpy())
    np.testing.assert_allclose(processor.scaler.mean_, expected_scaler.mean_)
    np.testing.assert_allclose(processor.scaler.scale_, expected_scaler.scale_)
    assert processor.scaler.n_samples_seen_ == len(train)
    train_numeric, _ = processor.transform(train)
    np.testing.assert_allclose(
        train_numeric, expected_scaler.transform(imputed_train), rtol=1e-6, atol=1e-6
    )
    wifi_index = processor.numeric_columns.index("Inflight wifi service")
    unscaled = processor.scaler.inverse_transform(train_numeric)
    assert unscaled[0, wifi_index] == pytest.approx(0.0, abs=1e-6)
    assert unscaled[1, wifi_index] == pytest.approx(expected_medians["Inflight wifi service"])
    assert "validation-only-gender" not in processor.category_maps["Gender"]
    assert "validation-only-class" not in processor.category_maps["Class"]

    before_medians = processor.numeric_medians.copy()
    before_mean = processor.scaler.mean_.copy()
    before_scale = processor.scaler.scale_.copy()
    before_categories = {
        column: mapping.copy() for column, mapping in processor.category_maps.items()
    }
    held_out = valid.copy()
    held_out["Age"] = 2_000_000.0
    held_out["Gender"] = "test-only-gender"
    fitted.predict_proba(held_out)
    np.testing.assert_array_equal(processor.numeric_medians, before_medians)
    np.testing.assert_array_equal(processor.scaler.mean_, before_mean)
    np.testing.assert_array_equal(processor.scaler.scale_, before_scale)
    assert processor.category_maps == before_categories


def test_unknown_missing_and_omitted_questions(
    raw_frames: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    tiny_fit: tuple[FittedTabM, dict[str, Any]],
) -> None:
    train, _, valid, _ = raw_frames
    fitted, _ = tiny_fit
    processor = fitted.preprocessor
    numeric, categorical = processor.transform(valid)
    assert np.isfinite(numeric).all()
    gender_index = processor.categorical_columns.index("Gender")
    class_index = processor.categorical_columns.index("Class")
    assert categorical[0, gender_index] == 1  # unknown, reserved even if absent in train
    assert categorical[1, gender_index] == 0  # missing, never confused with unknown
    assert categorical[0, class_index] == 1  # unobserved pandas category is still unknown
    _, train_categorical = processor.transform(train)
    assert train_categorical[0, gender_index] >= 2
    for index, cardinality in enumerate(processor.cat_cardinalities):
        assert (categorical[:, index] < cardinality).all()
    assert processor.scaler is not None
    age_index = processor.numeric_columns.index("Age")
    unscaled = processor.scaler.inverse_transform(numeric)
    assert unscaled[0, age_index] == pytest.approx(processor.numeric_medians[age_index])

    explicit_missing = valid.copy()
    explicit_missing["Age"] = np.nan
    explicit_missing["Gender"] = None
    omitted = valid.drop(columns=["Age", "Gender"])
    np.testing.assert_allclose(
        fitted.predict_proba(omitted), fitted.predict_proba(explicit_missing), rtol=0, atol=0
    )
    np.testing.assert_allclose(
        fitted.predict_proba(valid.loc[:, list(reversed(valid.columns))]),
        fitted.predict_proba(valid),
        rtol=0,
        atol=0,
    )
    assert fitted.predict_proba(valid.iloc[:0]).shape == (0,)


def test_fixed_seed_is_repeatable_on_cpu(
    raw_frames: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    tiny_fit: tuple[FittedTabM, dict[str, Any]],
) -> None:
    fitted_again, metadata_again = fit_tabm(
        *raw_frames,
        seed=23,
        device="cpu",
        epochs=2,
        batch_size=8,
        patience=2,
        k=2,
        d_block=8,
    )
    fitted, metadata = tiny_fit
    np.testing.assert_array_equal(
        fitted.predict_proba(raw_frames[2]), fitted_again.predict_proba(raw_frames[2])
    )
    assert metadata["validation_log_loss_history"] == metadata_again["validation_log_loss_history"]


def test_prediction_averages_sigmoids_in_bounded_batches() -> None:
    class FixedMembers(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.batch_sizes: list[int] = []

        def forward(self, numeric: Tensor | None, categorical: Tensor | None) -> Tensor:
            assert numeric is not None
            assert categorical is None
            self.batch_sizes.append(len(numeric))
            return torch.tensor([-4.0, 2.0]).view(1, 2, 1).expand(len(numeric), -1, -1)

    frame = pd.DataFrame({"rating": np.arange(7, dtype=float)})
    processor = models._TabMPreprocessor.fit(frame)
    model = FixedMembers()
    fitted = FittedTabM(model, processor, torch.device("cpu"), batch_size=3)
    probabilities = fitted.predict_proba(frame)
    expected = torch.tensor([-4.0, 2.0]).sigmoid().mean().item()
    incorrect = torch.tensor([-4.0, 2.0]).mean().sigmoid().item()
    np.testing.assert_allclose(probabilities, expected)
    assert not np.isclose(expected, incorrect)
    assert model.batch_sizes == [3, 3, 1]


def test_non_numeric_and_integer_encoded_categories_use_dedicated_indices() -> None:
    frame = pd.DataFrame(
        {
            "Class": [1, 2, 1],
            "free_text": ["first", "second", None],
            "rating": pd.Series([0, 5, pd.NA], dtype="Int64"),
        }
    )
    processor = models._TabMPreprocessor.fit(frame)
    assert processor.numeric_columns == ("rating",)
    assert processor.categorical_columns == ("Class", "free_text")
    held_out = pd.DataFrame({"Class": [3, None], "free_text": ["unknown", None]})
    numeric, categorical = processor.transform(held_out)
    assert np.isfinite(numeric).all()
    np.testing.assert_array_equal(categorical, [[1, 1], [0, 0]])
    assert processor.cat_cardinalities == [4, 4]


@pytest.mark.parametrize("categorical_only", [False, True])
def test_single_feature_kind_and_single_class_validation(categorical_only: bool) -> None:
    if categorical_only:
        frame = pd.DataFrame({"category": ["a", "b", None, "a"]})
        valid = pd.DataFrame({"category": ["unseen", None]})
    else:
        frame = pd.DataFrame({"rating": [0.0, 5.0, np.nan, 2.0]})
        valid = pd.DataFrame({"rating": [np.nan, 0.0]})
    fitted, metadata = fit_tabm(
        frame,
        np.array([0, 1, 0, 1]),
        valid,
        np.array([1, 1]),
        seed=9,
        device="cpu",
        epochs=2,
        batch_size=2,
        k=2,
        d_block=8,
    )
    probabilities = fitted.predict_proba(valid)
    assert probabilities.shape == (2,)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.isfinite(metadata["best_validation_log_loss"])


def test_early_stopping_restores_best_checkpoint_and_uses_member_bce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use a controlled two-member model to test optimizer/loss/stopping semantics."""
    captured_config: dict[str, Any] = {}
    snapshots: list[dict[str, Tensor]] = []
    observed_loss_shapes: list[tuple[int, ...]] = []
    observed_targets: list[np.ndarray] = []
    scores = iter([0.4, 0.6])

    class TinyMembers(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.logits = nn.Parameter(torch.tensor([-2.0, 1.0]))

        def forward(self, numeric: Tensor | None, categorical: Tensor | None) -> Tensor:
            assert numeric is not None
            assert categorical is None
            return self.logits.view(1, 2, 1).expand(len(numeric), -1, -1)

    controlled_model = TinyMembers()

    def fake_make(**kwargs: Any) -> nn.Module:
        captured_config.update(kwargs)
        return controlled_model

    real_criterion = nn.BCEWithLogitsLoss

    class RecordingLoss(real_criterion):
        def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
            observed_loss_shapes.append(tuple(logits.shape))
            assert targets.shape == logits.shape
            torch.testing.assert_close(targets[:, 0], targets[:, 1])
            observed_targets.append(targets[:, 0].detach().cpu().numpy().copy())
            return super().forward(logits, targets)

    def fake_log_loss(y_true: np.ndarray, probabilities: np.ndarray, **kwargs: Any) -> float:
        assert y_true.shape == probabilities.shape
        snapshots.append(
            {name: value.detach().clone() for name, value in controlled_model.state_dict().items()}
        )
        return next(scores)

    monkeypatch.setattr(models.TabM, "make", fake_make)
    monkeypatch.setattr(models.nn, "BCEWithLogitsLoss", RecordingLoss)
    monkeypatch.setattr(models, "log_loss", fake_log_loss)
    frame = pd.DataFrame({"rating": [0.0, 1.0, np.nan, 5.0]})
    labels = np.array([0, 1, 1, 1])
    fitted, metadata = fit_tabm(
        frame, labels, frame, labels, seed=5, device="cpu", epochs=5, batch_size=4, patience=1
    )
    assert metadata["epochs_ran"] == 2
    assert metadata["best_epoch"] == 1
    assert metadata["best_validation_log_loss"] == 0.4
    assert captured_config["k"] == 8
    assert captured_config["d_block"] == 128
    assert captured_config["arch_type"] == "tabm"
    assert captured_config["num_embeddings"] is None
    assert observed_loss_shapes == [(4, 2), (4, 2)]
    for targets in observed_targets:
        np.testing.assert_array_equal(np.sort(targets), np.sort(labels))
    assert not torch.equal(snapshots[0]["logits"], snapshots[1]["logits"])
    torch.testing.assert_close(fitted.model.state_dict()["logits"], snapshots[0]["logits"])


@pytest.mark.parametrize(
    ("option", "value"),
    [("epochs", 0), ("batch_size", 0), ("patience", 0), ("k", 0), ("d_block", 0)],
)
def test_invalid_training_options(option: str, value: int) -> None:
    frame = pd.DataFrame({"rating": [0.0, 5.0]})
    with pytest.raises(ValueError, match=option):
        fit_tabm(frame, np.array([0, 1]), frame, np.array([0, 1]), seed=0, **{option: value})


def test_invalid_targets_are_not_silently_inverted_or_coerced() -> None:
    frame = pd.DataFrame({"rating": [0.0, 5.0]})
    with pytest.raises(ValueError, match="only 0/1"):
        fit_tabm(frame, np.array([0, 2]), frame, np.array([0, 1]), seed=0, device="cpu")
