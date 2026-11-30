"""Cross-validation utilities."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold


def make_folds(y: np.ndarray, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Return an integer fold id for every row, using stratified K-fold."""

    if len(y) < n_splits:
        raise ValueError(f"need at least {n_splits} rows for {n_splits}-fold CV")
    folds = np.full(len(y), -1, dtype=np.int8)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, valid) in enumerate(splitter.split(np.zeros(len(y)), y)):
        folds[valid] = fold
    if (folds < 0).any():
        raise RuntimeError("internal error: some rows were not assigned to a fold")
    return folds


def fold_slices(folds: np.ndarray):
    """Yield `(fold, train_index, valid_index)`."""

    for fold in range(int(folds.max()) + 1):
        yield fold, np.where(folds != fold)[0], np.where(folds == fold)[0]
