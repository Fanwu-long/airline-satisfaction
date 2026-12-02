"""Train-only preprocessing and the official, ordinary TabM (not TabM-dagger).

Inputs are raw questionnaire features, not features from the competition pipeline.
The caller supplies binary labels with 1 = neutral or dissatisfied (non-satisfaction).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

import numpy as np
import pandas as pd
import torch
from pandas.api.types import is_numeric_dtype
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from tabm import TabM
from torch import Tensor, nn

# These remain categorical even if the caller supplies integer category codes.
_CATEGORICAL_COLUMNS = frozenset({"Gender", "Customer Type", "Type of Travel", "Class"})
_MISSING_CATEGORY = 0
_UNKNOWN_CATEGORY = 1


def _check_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Features must be a pandas DataFrame.")
    if not frame.columns.is_unique:
        raise ValueError("Feature column names must be unique.")
    if not all(isinstance(column, str) for column in frame.columns):
        raise ValueError("Feature column names must be strings.")


def _numeric_values(frame: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    values = frame.loc[:, list(columns)].to_numpy(dtype=np.float64, na_value=np.nan)
    # Treat non-finite numerical inputs as missing; a rating of zero is NOT missing.
    return np.where(np.isfinite(values), values, np.nan)


@dataclass
class _TabMPreprocessor:
    """Statistics and category vocabularies fitted exclusively on training rows."""

    feature_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    numeric_medians: np.ndarray
    scaler: StandardScaler | None
    category_maps: dict[str, dict[Any, int]]

    @classmethod
    def fit(cls, train: pd.DataFrame) -> _TabMPreprocessor:
        _check_frame(train)
        if train.empty:
            raise ValueError("Training data must contain rows and feature columns.")
        categorical = tuple(
            column
            for column in train.columns
            if column in _CATEGORICAL_COLUMNS or not is_numeric_dtype(train[column].dtype)
        )
        numeric = tuple(column for column in train.columns if column not in categorical)
        values = _numeric_values(train, numeric)
        # An entirely missing training feature has no empirical median: use zero,
        # never a statistic from validation/test. This also retains its input slot.
        medians = np.array(
            [
                np.median(column[~np.isnan(column)]) if (~np.isnan(column)).any() else 0.0
                for column in values.T
            ],
            dtype=np.float64,
        )
        scaler = None
        if numeric:
            imputed = np.where(np.isnan(values), medians, values)
            scaler = StandardScaler().fit(imputed)
        category_maps = {
            column: {
                value: index + 2
                for index, value in enumerate(train[column].dropna().unique().tolist())
            }
            for column in categorical
        }
        return cls(tuple(train.columns), numeric, categorical, medians, scaler, category_maps)

    @property
    def cat_cardinalities(self) -> list[int]:
        """Always reserve different slots for missing (0) and unknown (1)."""
        return [len(self.category_maps[column]) + 2 for column in self.categorical_columns]

    def transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        _check_frame(frame)
        # Column order cannot change the meaning of features. Omitted questions are
        # treated as missing; extra columns never become new model inputs.
        aligned = frame.reindex(columns=self.feature_columns)
        values = _numeric_values(aligned, self.numeric_columns)
        if self.scaler is not None and len(frame):
            values = self.scaler.transform(np.where(np.isnan(values), self.numeric_medians, values))
        numeric = np.ascontiguousarray(values, dtype=np.float32)
        categorical = np.empty((len(frame), len(self.categorical_columns)), dtype=np.int64)
        for index, column in enumerate(self.categorical_columns):
            series = aligned[column]
            codes = (
                series.astype(object)
                .map(self.category_maps[column])
                .fillna(_UNKNOWN_CATEGORY)
                .to_numpy(dtype=np.int64, copy=True)
            )
            codes[series.isna().to_numpy()] = _MISSING_CATEGORY
            categorical[:, index] = codes
        return numeric, categorical


def _as_tensors(
    numeric: np.ndarray, categorical: np.ndarray
) -> tuple[Tensor | None, Tensor | None]:
    # Keep full datasets on the CPU, including when training/predicting on CUDA.
    return (
        torch.from_numpy(numeric) if numeric.shape[1] else None,
        torch.from_numpy(categorical) if categorical.shape[1] else None,
    )


def _batch_to_device(
    values: Tensor | None, index: slice | Tensor, device: torch.device
) -> Tensor | None:
    return None if values is None else values[index].to(device)


@torch.inference_mode()
def _predict_in_batches(
    model: nn.Module,
    numeric: Tensor | None,
    categorical: Tensor | None,
    *,
    n_rows: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    probabilities = np.empty(n_rows, dtype=np.float32)
    for start in range(0, n_rows, batch_size):
        index = slice(start, min(start + batch_size, n_rows))
        logits = model(
            _batch_to_device(numeric, index, device),
            _batch_to_device(categorical, index, device),
        ).squeeze(-1)
        # Each member has its own binary prediction: NEVER average the logits.
        probabilities[index] = logits.sigmoid().mean(dim=1).cpu().numpy()
    return probabilities


@dataclass
class FittedTabM:
    """An ordinary TabM plus its immutable-at-inference training preprocessing."""

    model: nn.Module
    preprocessor: _TabMPreprocessor
    device: torch.device
    batch_size: int

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        """Return shape (n_rows,) probabilities of y=1 (non-satisfaction).

        Preprocessing never fits on this frame. Only a single prediction batch is
        copied to the accelerator at a time; the returned array resides on CPU.
        """
        numeric, categorical = _as_tensors(*self.preprocessor.transform(frame))
        return _predict_in_batches(
            self.model,
            numeric,
            categorical,
            n_rows=len(frame),
            device=self.device,
            batch_size=self.batch_size,
        )


def _binary_targets(values: np.ndarray, n_rows: int, name: str) -> np.ndarray:
    targets = np.asarray(values)
    if targets.ndim != 1 or len(targets) != n_rows:
        raise ValueError(f"{name} must be one-dimensional with {n_rows} rows.")
    if not np.isin(targets, [0, 1]).all():
        raise ValueError(f"{name} must contain only 0/1, with 1 meaning non-satisfaction.")
    return np.asarray(targets, dtype=np.float32)


def fit_tabm(
    train: pd.DataFrame,
    y_train: np.ndarray,
    valid: pd.DataFrame,
    y_valid: np.ndarray,
    *,
    seed: int,
    device: str = "cuda",
    epochs: int = 40,
    batch_size: int = 256,
    patience: int = 8,
    k: int = 8,
    d_block: int = 128,
) -> tuple[FittedTabM, dict[str, Any]]:
    """Fit the official pip TabM with validation-log-loss early stopping.

    This is ordinary TabM, explicitly NOT TabM-dagger: there are no numerical
    embeddings. Three blocks, per-member BCEWithLogitsLoss and AdamW are used.
    All preprocessing is fitted on train only. Validation only selects the best
    epoch, whose weights are restored before returning. Epoch numbers are 1-based.
    Labels are already encoded by the caller; no inversion of y is performed.

    API verified against https://github.com/yandex-research/tabm/blob/main/tabm.py.
    No data files, legacy feature builders, teacher models or OGP are used.
    """
    started = time.perf_counter()
    for name, value in {
        "epochs": epochs,
        "batch_size": batch_size,
        "patience": patience,
        "k": k,
        "d_block": d_block,
    }.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    seed = int(seed)
    _check_frame(train)
    _check_frame(valid)
    if train.empty or len(valid) == 0:
        raise ValueError("Training and validation must both contain rows; training needs features.")
    train_targets = _binary_targets(y_train, len(train), "y_train")
    valid_targets = _binary_targets(y_valid, len(valid), "y_valid")

    resolved_device = torch.device(device)
    if resolved_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable; use device='cpu' explicitly."
            )
        if resolved_device.index is None:
            resolved_device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(resolved_device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if resolved_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    shuffle_generator = torch.Generator(device="cpu").manual_seed(seed)

    preprocessor = _TabMPreprocessor.fit(train)
    train_numeric, train_categorical = _as_tensors(*preprocessor.transform(train))
    valid_numeric, valid_categorical = _as_tensors(*preprocessor.transform(valid))
    target_tensor = torch.from_numpy(train_targets)
    tabm_config = {
        "n_num_features": len(preprocessor.numeric_columns),
        "cat_cardinalities": preprocessor.cat_cardinalities,
        "d_out": 1,
        "num_embeddings": None,
        "arch_type": "tabm",
        "n_blocks": 3,
        "d_block": int(d_block),
        "k": int(k),
        "dropout": 0.1,
        "activation": "ReLU",
        "start_scaling_init": "random-signs",
    }
    model = TabM.make(**tabm_config).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    best_validation_log_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    epochs_without_improvement = 0
    epochs_ran = 0
    validation_history: list[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=shuffle_generator)
        for index in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                _batch_to_device(train_numeric, index, resolved_device),
                _batch_to_device(train_categorical, index, resolved_device),
            ).squeeze(-1)
            targets = target_tensor[index].to(resolved_device).unsqueeze(1).expand_as(logits)
            # Mean of BCE losses over ALL (sample, member) pairs, not ensemble BCE.
            loss = criterion(logits, targets)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("TabM training loss became non-finite.")
            loss.backward()
            optimizer.step()
        probabilities = _predict_in_batches(
            model,
            valid_numeric,
            valid_categorical,
            n_rows=len(valid),
            device=resolved_device,
            batch_size=batch_size,
        )
        validation_log_loss = float(log_loss(valid_targets, probabilities, labels=[0, 1]))
        if not np.isfinite(validation_log_loss):
            raise FloatingPointError("TabM validation log loss became non-finite.")
        validation_history.append(validation_log_loss)
        epochs_ran = epoch
        if validation_log_loss < best_validation_log_loss:
            best_validation_log_loss = validation_log_loss
            best_epoch = epoch
            # The checkpoint is on CPU, not a second persistent GPU copy.
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError("TabM training did not produce a finite validation checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    peak_allocated_vram_mb = 0.0
    if resolved_device.type == "cuda":
        torch.cuda.synchronize(resolved_device)
        peak_allocated_vram_mb = torch.cuda.max_memory_allocated(resolved_device) / (1024**2)
    fitted = FittedTabM(model, preprocessor, resolved_device, int(batch_size))
    metadata: dict[str, Any] = {
        "seed": seed,
        "model": "TabM",
        "is_tabm_dagger": False,
        "tabm_config": tabm_config,
        "versions": {
            "tabm": version("tabm"),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": version("scikit-learn"),
            "cuda": torch.version.cuda,
        },
        "positive_label": 1,
        "positive_class": "neutral or dissatisfied",
        "loss": "per_member_BCEWithLogitsLoss",
        "prediction_aggregation": "mean_sigmoid",
        "optimizer": {"name": "AdamW", "lr": 1e-3, "weight_decay": 1e-4},
        "best_epoch": best_epoch,
        "best_validation_log_loss": best_validation_log_loss,
        "epochs_ran": epochs_ran,
        "epochs_requested": int(epochs),
        "patience": int(patience),
        "batch_size": int(batch_size),
        "validation_log_loss_history": validation_history,
        "fit_seconds": time.perf_counter() - started,
        "device": str(resolved_device),
        "device_name": (
            torch.cuda.get_device_name(resolved_device)
            if resolved_device.type == "cuda"
            else str(resolved_device)
        ),
        "peak_allocated_vram_mb": peak_allocated_vram_mb,
        "n_train": len(train),
        "n_valid": len(valid),
        "numeric_columns": list(preprocessor.numeric_columns),
        "categorical_columns": list(preprocessor.categorical_columns),
        "preprocessing_fit_scope": "train_only",
        "numeric_imputation": "training_median; all-missing training columns use 0",
        "numeric_scaling": "StandardScaler",
        "missing_category_index": _MISSING_CATEGORY,
        "unknown_category_index": _UNKNOWN_CATEGORY,
    }
    return fitted, metadata
