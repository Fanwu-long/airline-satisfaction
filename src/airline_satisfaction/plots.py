"""Publication-quality EDA and model figures."""

from __future__ import annotations

import contextlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

from .config import (
    LOOKUP_PREFIX,
    NUMERIC_COLUMNS,
    RATING_COLUMNS,
    TARGET,
    default_artifacts_dir,
    default_data_dir,
)
from .data import load_competition_data
from .utils import load_json

NAVY = "#0B1F33"
TEAL = "#1B998B"
CORAL = "#F46036"
GOLD = "#F2C14E"
PURPLE = "#6C5B7B"
GREY = "#8A97A6"
PALETTE = [NAVY, TEAL, CORAL, GOLD, PURPLE, GREY]


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.15,
            "grid.linestyle": "-",
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_target_balance(df: pd.DataFrame, path: str | Path) -> Path:
    _style()
    counts = df[TARGET].value_counts().sort_index()
    labels = ["Neutral / dissatisfied", "Satisfied"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})

    bars = axes[0].bar(labels, counts.values, color=[CORAL, TEAL], width=0.62)
    total = counts.sum()
    for bar, value in zip(bars, counts.values, strict=False):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value + total * 0.012,
            f"{value:,}\n({value / total:.1%})",
            ha="center",
            va="bottom",
            fontsize=10,
            color=NAVY,
        )
    axes[0].set_ylim(0, total * 0.62)
    axes[0].set_ylabel("Passengers")
    axes[0].set_title(f"Class balance · n = {total:,}")

    rates = (
        df.groupby(["Customer Type", "Type of Travel"])[TARGET]
        .mean()
        .unstack("Type of Travel")
        .sort_index()
    )
    rates.plot(
        kind="bar",
        ax=axes[1],
        color=[TEAL, CORAL],
        width=0.7,
        edgecolor="white",
    )
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Satisfaction rate")
    axes[1].set_xlabel("")
    axes[1].set_title("Satisfaction rate by customer segment")
    axes[1].tick_params(axis="x", rotation=0)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.2f", padding=2, fontsize=8)
    axes[1].legend(title="", loc="upper left")
    return _save(fig, path)


def plot_service_ratings(df: pd.DataFrame, path: str | Path) -> Path:
    _style()
    fig, axes = plt.subplots(4, 4, figsize=(14, 11), sharey=True)
    axes = axes.ravel()
    base = float(df[TARGET].mean())
    cmap = LinearSegmentedColormap.from_list("service", [CORAL, GOLD, TEAL])

    for ax, col in zip(axes, RATING_COLUMNS, strict=False):
        grouped = df.groupby(col)[TARGET].agg(["mean", "count"])
        grouped = grouped.reindex([0, 1, 2, 3, 4, 5])
        values = grouped["mean"].to_numpy()
        colors = [cmap(v) if not np.isnan(v) else GREY for v in values]
        ax.bar(np.arange(len(values)), values, color=colors, width=0.78)
        ax.axhline(base, color=NAVY, lw=1, ls="--", alpha=0.65)
        ax.set_xticks(np.arange(len(values)))
        ax.set_xticklabels(["0", "1", "2", "3", "4", "5"], fontsize=8)
        ax.set_title(col, fontsize=8.5)
        ax.set_ylim(0, 1.02)
        if ax is axes[0]:
            ax.set_ylabel("Satisfaction rate")

    for ax in axes[len(RATING_COLUMNS) :]:
        ax.axis("off")
    handles = [
        plt.Line2D([0], [0], color=NAVY, lw=1, ls="--", label=f"overall {base:.2f}"),
    ]
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.88, 0.02))
    fig.suptitle(
        "Every service rating is monotone with satisfaction", fontsize=14, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return _save(fig, path)


def plot_numeric_distributions(df: pd.DataFrame, path: str | Path) -> Path:
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    configs = [
        ("Age", "Age", False, 40),
        ("Flight Distance", "Flight distance (log1p)", True, 50),
        ("Departure Delay in Minutes", "Departure delay (log1p)", True, 50),
        ("Arrival Delay in Minutes", "Arrival delay (log1p)", True, 50),
    ]
    for ax, (col, title, log, bins) in zip(axes.ravel(), configs, strict=False):
        values = pd.to_numeric(df[col], errors="coerce")
        if log:
            values = np.log1p(values.clip(lower=0))
        for label, color in [(0, CORAL), (1, TEAL)]:
            subset = values[df[TARGET] == label].dropna()
            ax.hist(subset, bins=bins, density=True, alpha=0.55, color=color, label=f"y={label}")
            ax.axvline(subset.mean(), color=color, lw=1.2, ls="--")
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Density")
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Numeric feature distributions by satisfaction", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, path)


def plot_correlation(df: pd.DataFrame, path: str | Path, sample: int = 120_000) -> Path:
    _style()
    frame = df.sample(min(sample, len(df)), random_state=42)
    cols = [c for c in NUMERIC_COLUMNS + [TARGET] if c in frame.columns]
    corr = frame[cols].apply(pd.to_numeric, errors="coerce").corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(np.ma.array(corr, mask=mask), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    short = [c if len(c) < 24 else c[:21] + "…" for c in cols]
    ax.set_xticklabels(short, rotation=90, fontsize=7)
    ax.set_yticklabels(short, fontsize=7)
    ax.set_title("Correlation structure (lower triangle)")
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    fig.tight_layout()
    return _save(fig, path)


def plot_delay_effect(df: pd.DataFrame, path: str | Path) -> Path:
    _style()
    bins = [-0.1, 0.5, 15, 30, 60, 120, 240, 1e9]
    labels = ["0", "1–15", "16–30", "31–60", "61–120", "121–240", "240+"]
    delay = pd.cut(
        pd.to_numeric(df["Departure Delay in Minutes"], errors="coerce"),
        bins=bins,
        labels=labels,
    )
    grouped = (
        df.assign(delay_bin=delay)
        .groupby(["delay_bin", "Type of Travel"], observed=False)[TARGET]
        .mean()
    )
    rates = grouped.unstack("Type of Travel").reindex(labels)
    counts = delay.value_counts().reindex(labels)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for col, color in zip(rates.columns, [TEAL, CORAL], strict=False):
        axes[0].plot(rates.index, rates[col], marker="o", lw=2, color=color, label=str(col))
    axes[0].axhline(float(df[TARGET].mean()), color=NAVY, ls="--", lw=1, label="overall")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Satisfaction rate")
    axes[0].set_xlabel("Departure delay (minutes)")
    axes[0].set_title("Satisfaction collapses after ~30 min delay")
    axes[0].legend(fontsize=8)
    axes[0].tick_params(axis="x", rotation=25)

    axes[1].bar(
        counts.index, counts.values, color=[TEAL if i < 2 else GOLD for i in range(len(counts))]
    )
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Passengers (log scale)")
    axes[1].set_xlabel("Departure delay (minutes)")
    axes[1].set_title("Most flights depart on time")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return _save(fig, path)


def plot_feature_importance(artifacts_dir: str | Path, path: str | Path, top_n: int = 25) -> Path:
    _style()
    from catboost import CatBoostClassifier

    artifacts = Path(artifacts_dir)
    model_path = artifacts / "models" / "catboost.cbm"
    if not model_path.exists():
        raise FileNotFoundError(f"missing {model_path}")
    model = CatBoostClassifier()
    model.load_model(str(model_path))
    names = list(model.feature_names_)
    importance = model.get_feature_importance()
    frame = pd.DataFrame({"feature": names, "importance": importance}).sort_values(
        "importance", ascending=False
    )
    frame = frame.head(top_n).iloc[::-1]

    def color_for(name: str) -> str:
        if name.startswith(LOOKUP_PREFIX):
            return TEAL
        if name == "ogp_lgb":
            return CORAL
        return NAVY

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    bars = ax.barh(
        frame["feature"], frame["importance"], color=[color_for(n) for n in frame["feature"]]
    )
    ax.set_xlabel("CatBoost importance")
    ax.set_title(f"Top {top_n} features")
    for bar, value in zip(bars, frame["importance"], strict=False):
        ax.text(
            value + frame["importance"].max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}",
            va="center",
            fontsize=7,
        )
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=TEAL, label="original-data rate"),
        plt.Rectangle((0, 0), 1, 1, color=CORAL, label="OGP teacher"),
        plt.Rectangle((0, 0), 1, 1, color=NAVY, label="raw feature"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_model_comparison(metrics_dir: str | Path, path: str | Path) -> Path:
    _style()
    metrics_dir = Path(metrics_dir)
    files = sorted(metrics_dir.glob("*.json"))
    rows = []
    for file in files:
        if file.name in {"all_models.json"}:
            continue
        payload = load_json(file)
        if payload.get("model") in {"lgbm", "catboost", "xgb", "stack"}:
            rows.append(payload)
    if not rows:
        raise FileNotFoundError(f"no model metrics in {metrics_dir}")
    labels = {"lgbm": "LightGBM", "catboost": "CatBoost", "xgb": "XGBoost", "stack": "OOF stack"}
    rows = sorted(rows, key=lambda r: r["auc"])
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    colors = [TEAL if r["model"] == "stack" else NAVY for r in rows]
    bars = ax.bar(
        [labels.get(r["model"], r["model"]) for r in rows],
        [r["auc"] for r in rows],
        color=colors,
        width=0.58,
    )
    low = min(r["auc"] for r in rows) - 0.002
    high = max(r["auc"] for r in rows) + 0.0015
    ax.set_ylim(low, high)
    ax.set_ylabel("Out-of-fold ROC AUC")
    ax.set_title("Model progression (5-fold OOF)")
    for bar, row in zip(bars, rows, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            row["auc"] + 0.0002,
            f"{row['auc']:.5f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    return _save(fig, path)


def _best_single_oof(artifacts_dir: Path, y: np.ndarray) -> tuple[str, np.ndarray, float] | None:
    best: tuple[str, np.ndarray, float] | None = None
    for file in sorted((artifacts_dir / "oof").glob("*_oof.npy")):
        name = file.stem[: -len("_oof")]
        if name == "stack":
            continue
        oof = np.load(file)
        if len(oof) != len(y):
            continue
        score = float(roc_auc_score(y, oof))
        if best is None or score > best[2]:
            best = (name, oof, score)
    return best


def plot_roc_calibration(
    y: np.ndarray,
    artifacts_dir: str | Path,
    path: str | Path,
) -> Path:
    _style()
    artifacts = Path(artifacts_dir)
    series: list[tuple[str, np.ndarray, float]] = []
    best = _best_single_oof(artifacts, y)
    if best is not None:
        series.append((f"best single ({best[0]})", best[1], best[2]))
    stack_path = artifacts / "oof" / "stack_oof.npy"
    if stack_path.exists():
        oof = np.load(stack_path)
        if len(oof) == len(y):
            series.append(("stack", oof, float(roc_auc_score(y, oof))))
    if not series:
        raise FileNotFoundError("no OOF predictions found")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for (name, oof, score), color in zip(series, [NAVY, CORAL], strict=False):
        fpr, tpr, _ = roc_curve(y, oof)
        axes[0].plot(fpr, tpr, lw=2, color=color, label=f"{name} · {score:.5f}")
        frac, mean_pred = calibration_curve(y, oof, n_bins=12, strategy="quantile")
        axes[1].plot(mean_pred, frac, marker="o", lw=1.8, color=color, label=name)
    axes[0].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[1].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    axes[1].set_xlabel("Mean predicted probability")
    axes[1].set_ylabel("Observed satisfaction rate")
    axes[1].set_title("Calibration")
    axes[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_lift(y: np.ndarray, artifacts_dir: str | Path, path: str | Path) -> Path:
    _style()
    oof_path = Path(artifacts_dir) / "oof" / "stack_oof.npy"
    if not oof_path.exists():
        raise FileNotFoundError(f"missing {oof_path}")
    oof = np.load(oof_path)
    deciles = pd.qcut(oof, 10, labels=False, duplicates="drop")
    rates = pd.Series(y).groupby(deciles).mean()
    base = float(np.mean(y))
    lift = rates / base
    fig, ax = plt.subplots(figsize=(8, 4.3))
    bars = ax.bar(
        [f"D{i + 1}" for i in lift.index],
        lift.values,
        color=[TEAL if v >= 1 else GREY for v in lift.values],
    )
    ax.axhline(1.0, color=NAVY, ls="--", lw=1)
    ax.set_ylabel("Satisfaction lift vs base rate")
    ax.set_xlabel("Predicted-satisfaction decile (D1 = lowest)")
    ax.set_title("Lift by decile (stack OOF)")
    for bar, value in zip(bars, lift.values, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.2f}×",
            ha="center",
            fontsize=8,
        )
    fig.tight_layout()
    return _save(fig, path)


def make_all_figures(
    data_dir: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
    out_dir: str | Path = "reports/figures",
) -> list[Path]:
    """Generate the EDA and model figures used in the README/reports."""

    data_dir = Path(data_dir or default_data_dir())
    artifacts_dir = Path(artifacts_dir or default_artifacts_dir())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    dataset = load_competition_data(data_dir)
    df = dataset.train
    paths: list[Path] = [
        plot_target_balance(df, out / "01_target_balance.png"),
        plot_service_ratings(df, out / "02_service_ratings.png"),
        plot_numeric_distributions(df, out / "03_numeric_distributions.png"),
        plot_correlation(df, out / "04_correlation.png"),
        plot_delay_effect(df, out / "05_delay_effect.png"),
    ]

    y = dataset.y
    y_path = artifacts_dir / "y.npy"
    if y_path.exists():
        saved_y = np.load(y_path)
        if len(saved_y) == len(y):
            y = saved_y

    metrics_dir = artifacts_dir / "metrics"
    if metrics_dir.exists() and list(metrics_dir.glob("*.json")):
        paths.append(plot_model_comparison(metrics_dir, out / "06_model_comparison.png"))
    if (artifacts_dir / "models" / "catboost.cbm").exists():
        paths.append(plot_feature_importance(artifacts_dir, out / "07_feature_importance.png"))
    if (artifacts_dir / "oof").exists():
        with contextlib.suppress(FileNotFoundError):
            paths.append(plot_roc_calibration(y, artifacts_dir, out / "08_roc_calibration.png"))
        if (artifacts_dir / "oof" / "stack_oof.npy").exists():
            paths.append(plot_lift(y, artifacts_dir, out / "09_lift.png"))
    return paths
