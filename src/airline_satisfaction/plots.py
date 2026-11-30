"""Publication-quality EDA and model figures."""

from __future__ import annotations

import contextlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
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


def plot_banner(path: str | Path) -> Path:
    """A restrained typographic banner for the README."""

    _style()
    paper = "#F7F5F0"
    ink = "#44515E"
    fig = plt.figure(figsize=(16, 5.2), facecolor=paper)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.plot([0.9, 2.4], [4.55, 4.55], color=TEAL, lw=2.4, solid_capstyle="round")
    ax.text(0.9, 4.22, "KAGGLE PLAYGROUND S6E10", fontsize=9, color=TEAL, fontweight="bold")
    ax.text(
        0.9,
        3.28,
        "Airline Satisfaction",
        fontsize=42,
        color=NAVY,
        fontfamily="DejaVu Serif",
        fontweight="bold",
        va="center",
    )
    ax.text(
        0.9,
        2.55,
        "A leakage-safe tabular pipeline for predicting\npassenger satisfaction from survey and flight data.",
        fontsize=12,
        color=ink,
        va="top",
        linespacing=1.55,
    )
    ax.text(
        15.1,
        3.45,
        "0.96238",
        fontsize=40,
        color=TEAL,
        ha="right",
        va="center",
        fontweight="bold",
    )
    ax.text(15.1, 2.92, "private ROC AUC", fontsize=9, color=ink, ha="right")
    ax.text(15.1, 1.45, "164 / 3,734  ·  top 4.4%", fontsize=10, color=NAVY, ha="right")
    ax.plot([0.9, 15.1], [0.55, 0.55], color=NAVY, lw=0.8, alpha=0.25)
    ax.text(
        0.9,
        0.95,
        "699,635 training rows  ·  21 features  ·  five-fold cross-validation",
        fontsize=9,
        color="#6B7785",
    )
    return _save(fig, path)


def plot_pipeline(path: str | Path) -> Path:
    """A static, printer-friendly view of the modelling pipeline."""

    _style()
    fig, ax = plt.subplots(figsize=(15, 4.6))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.text(
        0.45,
        4.1,
        "From passenger records to a scored record",
        fontsize=15,
        color=NAVY,
        fontweight="bold",
    )
    ax.text(
        0.45, 3.78, "Every stage is shared by training and inference.", fontsize=9, color="#6B7785"
    )

    boxes = [
        ("01", "INPUT", "699,635 competition rows\n129,880 original rows", NAVY, "#EEF2F4"),
        (
            "02",
            "FEATURES",
            "Schema validation\nSmoothed target rates\nOriginal-only teacher",
            "#2E6F6A",
            "#EDF7F5",
        ),
        ("03", "MODELS", "LightGBM\nXGBoost\nCatBoost", TEAL, "#E8F5F2"),
        ("04", "STACK", "Fold-wise logistic\nregression on logits", PURPLE, "#F1EEF4"),
        ("05", "OUTPUT", "Submission CSV\nREST API\nCLI", CORAL, "#FDF0EB"),
    ]
    x0, width, gap = 0.45, 2.7, 0.33
    y, height = 0.85, 2.15
    for index, (number, title, body, edge, fill) in enumerate(boxes):
        x = x0 + index * (width + gap)
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                linewidth=1.2,
                edgecolor=edge,
                facecolor=fill,
            )
        )
        ax.text(x + 0.18, y + height - 0.30, number, fontsize=8, color=edge, fontweight="bold")
        ax.text(x + 0.18, y + height - 0.56, title, fontsize=10, color=edge, fontweight="bold")
        ax.text(x + 0.18, y + 1.02, body, fontsize=8.2, color=NAVY, va="center", linespacing=1.65)
        if index < len(boxes) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + width + 0.04, y + height / 2),
                    (x + width + gap - 0.04, y + height / 2),
                    arrowstyle="-|>",
                    mutation_scale=12,
                    linewidth=1.1,
                    color="#8A97A6",
                )
            )
    ax.text(
        0.45, 0.38, "5-fold stratified CV  ·  seed 42  ·  ROC AUC", fontsize=8.5, color="#6B7785"
    )
    fig.tight_layout()
    return _save(fig, path)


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
    labels = {"lgbm": "LightGBM", "catboost": "CatBoost", "xgb": "XGBoost", "stack": "Stack"}
    rows = sorted(rows, key=lambda r: r["auc"])
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    ys = np.arange(len(rows))
    lowest = min(
        min(r["auc"] for r in rows),
        min(min(r.get("fold_aucs") or [r["auc"]]) for r in rows),
    )
    highest = max(
        max(r["auc"] for r in rows),
        max(max(r.get("fold_aucs") or [r["auc"]]) for r in rows),
    )

    for y, row in zip(ys, rows, strict=False):
        folds = row.get("fold_aucs") or []
        color = TEAL if row["model"] == "stack" else NAVY
        if folds:
            ax.hlines(y, min(folds), max(folds), color=GREY, lw=5, alpha=0.30)
            ax.plot([min(folds), max(folds)], [y, y], color=GREY, lw=1, alpha=0.65)
        ax.scatter(
            row["auc"],
            y,
            s=85,
            color=color,
            edgecolor="white",
            linewidth=1.2,
            zorder=3,
        )
        ax.text(row["auc"] + 0.00003, y + 0.15, f"{row['auc']:.5f}", fontsize=9, color=NAVY)

    ax.set_yticks(ys)
    ax.set_yticklabels([labels.get(r["model"], r["model"]) for r in rows])
    ax.set_xlim(lowest - 0.0007, highest + 0.0005)
    ax.set_ylim(-0.55, len(rows) - 0.35)
    ax.set_xlabel("Out-of-fold ROC AUC (5-fold)")
    ax.set_title("Model comparison", loc="left")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.axvline(0.958691, color=GREY, lw=1, ls=":")
    ax.text(
        0.958691,
        len(rows) - 0.42,
        " raw baseline",
        color=GREY,
        fontsize=8,
        va="top",
    )
    fig.text(
        0.01,
        0.01,
        "Dots: mean OOF AUC. Bars: minimum–maximum fold AUC.",
        fontsize=8,
        color="#6B7785",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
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

    paths: list[Path] = [
        plot_banner(out / "00_banner.png"),
        plot_pipeline(out / "00_pipeline.png"),
    ]

    dataset = load_competition_data(data_dir)
    df = dataset.train
    paths += [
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
