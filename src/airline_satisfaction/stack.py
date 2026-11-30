"""Out-of-fold stacking with leakage guards."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .config import ID_COL, TARGET, default_artifacts_dir, default_data_dir
from .cv import fold_slices, make_folds
from .data import load_competition_data
from .metrics import summary
from .utils import save_json, save_submission

LOGGER = logging.getLogger(__name__)
EPS = 1e-6


def to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


@dataclass
class StackOptions:
    data_dir: Path = field(default_factory=default_data_dir)
    artifacts_dir: Path = field(default_factory=default_artifacts_dir)
    external_oof_dir: Path | None = None
    min_solo_auc: float = 0.950
    max_correlation: float = 0.999
    duplicate_correlation: float = 0.9993
    seed: int = 42
    bootstrap: int = 50


@dataclass
class Member:
    name: str
    oof: np.ndarray
    test: np.ndarray
    solo_auc: float


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _discover_members(
    oof_dir: Path,
    n_train: int,
    n_test: int,
    min_solo_auc: float,
    max_correlation: float,
    duplicate_correlation: float,
    y: np.ndarray,
) -> list[Member]:
    members: list[Member] = []
    skipped: list[dict[str, Any]] = []
    for oof_path in sorted(oof_dir.glob("*_oof.npy")):
        name = oof_path.stem[: -len("_oof")]
        if name == "stack":
            continue
        test_path = oof_dir / f"{name}_test.npy"
        if not test_path.exists():
            skipped.append({"name": name, "reason": "missing test predictions"})
            continue
        oof = np.load(oof_path).astype(float)
        test = np.load(test_path).astype(float)
        if len(oof) != n_train or len(test) != n_test:
            skipped.append({"name": name, "reason": "length mismatch"})
            continue
        solo = float(roc_auc_score(y, oof))
        if solo < min_solo_auc:
            skipped.append({"name": name, "reason": "weak", "solo_auc": solo})
            continue
        corr = max((_safe_corr(oof, m.oof) for m in members), default=0.0)
        if members and corr >= max_correlation:
            skipped.append(
                {"name": name, "reason": "too correlated", "corr": corr, "solo_auc": solo}
            )
            continue
        if any(_safe_corr(oof, m.oof) >= duplicate_correlation for m in members):
            skipped.append({"name": name, "reason": "duplicate", "solo_auc": solo})
            continue
        members.append(Member(name=name, oof=oof, test=test, solo_auc=solo))
        LOGGER.info("include %-24s solo_auc=%.6f", name, solo)
    if skipped:
        LOGGER.info("skipped %d candidates: %s", len(skipped), skipped[:5])
    return members


def _discover_external(external_dir: Path, y: np.ndarray, n_test: int) -> list[Member]:
    """Load an optional external OOF library (e.g. the public Golem library)."""

    members: list[Member] = []
    if not external_dir.exists():
        raise FileNotFoundError(f"external OOF directory not found: {external_dir}")

    pairs: list[tuple[str, Path, Path]] = []
    for oof_path in sorted(external_dir.glob("oof_*.npy")):
        key = oof_path.name[len("oof_") : -len(".npy")]
        test_path = external_dir / f"test_{key}.npy"
        if test_path.exists():
            pairs.append((key, oof_path, test_path))
    for key in ("stack247",):
        oof_path = external_dir / f"{key}_oof.npy"
        test_path = external_dir / f"test_{key}.npy"
        if oof_path.exists() and test_path.exists():
            pairs.append((key, oof_path, test_path))

    for key, oof_path, test_path in pairs:
        oof = np.load(oof_path).astype(float)
        test = np.load(test_path).astype(float)
        if len(oof) != len(y) or len(test) != n_test:
            LOGGER.warning("external %s has wrong length; skipped", key)
            continue
        members.append(
            Member(name=f"ext:{key}", oof=oof, test=test, solo_auc=float(roc_auc_score(y, oof)))
        )
    return members


def stack(options: StackOptions) -> dict[str, Any]:
    """Fit a fold-wise logistic stack and write metrics/submission."""

    options.data_dir = Path(options.data_dir).expanduser().resolve()
    options.artifacts_dir = Path(options.artifacts_dir).expanduser().resolve()
    dataset = load_competition_data(options.data_dir)
    y = dataset.y
    y_path = options.artifacts_dir / "y.npy"
    if y_path.exists():
        saved_y = np.load(y_path).astype(int)
        if len(saved_y) <= len(y):
            y = saved_y

    test_ids_path = options.artifacts_dir / "test_ids.csv"
    if test_ids_path.exists():
        test_ids = pd.read_csv(test_ids_path)[ID_COL]
    else:
        test_ids = dataset.test[ID_COL].reset_index(drop=True)
    n_test = len(test_ids)

    folds_path = options.artifacts_dir / "folds.npy"
    if folds_path.exists():
        folds = np.load(folds_path)
        if len(folds) != len(y):
            raise ValueError("saved folds do not match the training data length")
    else:
        folds = make_folds(y, 5, options.seed)
        np.save(folds_path, folds)

    members = _discover_members(
        options.artifacts_dir / "oof",
        len(y),
        n_test,
        options.min_solo_auc,
        options.max_correlation,
        options.duplicate_correlation,
        y,
    )

    external_members: list[Member] = []
    if options.external_oof_dir is not None:
        external_dir = Path(options.external_oof_dir).expanduser().resolve()
        external_members = _discover_external(external_dir, y, n_test)
        folds_check = external_dir / "folds_seed42.npy"
        if folds_check.exists():
            ext_folds = np.load(folds_check).astype(int)
            match = float((ext_folds == folds).mean()) if len(ext_folds) == len(folds) else 0.0
            LOGGER.info("external fold match: %.4f", match)
            if match < 0.999:
                raise ValueError(
                    "external OOF folds do not match this project's folds; "
                    "stacking would leak. Re-run with the same seed/split."
                )

    for candidate in external_members:
        corr = max((_safe_corr(candidate.oof, m.oof) for m in members), default=0.0)
        if corr >= options.max_correlation:
            LOGGER.info("skip external %s (corr=%.5f)", candidate.name, corr)
            continue
        if any(_safe_corr(candidate.oof, m.oof) >= options.duplicate_correlation for m in members):
            LOGGER.info("skip external %s (duplicate)", candidate.name)
            continue
        members.append(candidate)

    if len(members) < 2:
        raise RuntimeError(
            "need at least two members to stack; train more models first "
            "(e.g. `airline-satisfaction train --model lgbm`)."
        )

    names = [m.name for m in members]
    X_meta = np.column_stack([to_logit(m.oof) for m in members])
    X_test = np.column_stack([to_logit(m.test) for m in members])

    oof = np.zeros(len(y), dtype=float)
    fold_aucs: list[float] = []
    fold_coefs: list[list[float]] = []
    for fold, train_idx, valid_idx in fold_slices(folds):
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, random_state=options.seed)
        clf.fit(X_meta[train_idx], y[train_idx])
        oof[valid_idx] = clf.predict_proba(X_meta[valid_idx])[:, 1]
        fold_aucs.append(float(roc_auc_score(y[valid_idx], oof[valid_idx])))
        fold_coefs.append(clf.coef_[0].tolist())
        LOGGER.info("stack fold %d auc=%.6f", fold + 1, fold_aucs[-1])

    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, random_state=options.seed)
    clf.fit(X_meta, y)
    test_pred = clf.predict_proba(X_test)[:, 1]

    metrics = summary(y, oof, n_boot=options.bootstrap, seed=options.seed)
    metrics.update(
        {
            "model": "stack",
            "members": names,
            "member_solo_auc": {m.name: m.solo_auc for m in members},
            "fold_aucs": fold_aucs,
            "fold_mean": float(np.mean(fold_aucs)),
            "fold_std": float(np.std(fold_aucs)),
            "fold_gap": float(max(fold_aucs) - min(fold_aucs)),
            "coefficients": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0]),
            "fold_coefficients": fold_coefs,
            "n_members": len(members),
        }
    )

    oof_dir = options.artifacts_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    np.save(oof_dir / "stack_oof.npy", oof)
    np.save(oof_dir / "stack_test.npy", test_pred)
    save_json(options.artifacts_dir / "metrics" / "stack.json", metrics)
    sample = dataset.sample
    if set(sample[ID_COL]) != set(test_ids):
        sample = pd.DataFrame({ID_COL: test_ids, TARGET: 0.5})
    save_submission(
        sample,
        test_ids,
        test_pred,
        options.artifacts_dir / "submission_stack.csv",
    )
    LOGGER.info("stack OOF AUC=%.6f with %d members", metrics["auc"], len(members))
    return metrics
