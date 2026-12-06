"""Render v2 stability and method comparison figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY = "#17354D"
TEAL = "#008477"
AMBER = "#B77918"
SLATE = "#526774"
MUTED = "#6B7D88"
LINE = "#D8E3E3"
PAPER = "#FAFBFA"
DIR = Path("research/reviewflow/exp_v2")
OUT = Path("reports/figures/reviewflow")


def stability_figure() -> None:
    payload = json.loads((DIR / "stability.json").read_text(encoding="utf-8"))
    splits = payload["split_seeds"]
    training = payload.get("training_seeds", [])
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    figure.subplots_adjust(left=0.08, right=0.98, top=0.8, bottom=0.18, wspace=0.28)
    labels = [str(row["seed"]) for row in splits]
    axes[0].bar(labels, [row["tau"] for row in splits], color=SLATE)
    axes[0].set_title("Threshold across split seeds", loc="left", fontsize=12)
    axes[0].set_ylabel("tau")
    for axis in axes:
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].tick_params(axis="x", labelrotation=30)
    keys = ["coverage", "accepted_error", "wilson_upper"]
    colors = [TEAL, AMBER, NAVY]
    for index, key in enumerate(keys):
        entry = payload["finite_sample"][key]
        axes[1].errorbar(
            index,
            entry["mean"],
            yerr=[[entry["mean"] - entry["ci95"][0]], [entry["ci95"][1] - entry["mean"]]],
            fmt="o",
            color=colors[index],
            capsize=6,
        )
        axes[1].annotate(
            key,
            (index, entry["mean"]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=9,
            color=colors[index],
        )
    axes[1].set_xticks([])
    axes[1].set_title("Bootstrap 95% intervals on the fixed test split", loc="left", fontsize=12)
    axes[1].set_ylim(0, 0.06)
    if training:
        figure.text(
            0.08,
            0.02,
            "training seeds: " + ", ".join(f"tau {row['tau']}" for row in training),
            fontsize=8.4,
            color=MUTED,
        )
    figure.suptitle(
        "Split and finite-sample uncertainty",
        x=0.08,
        ha="left",
        fontsize=14.5,
        fontweight="bold",
        color=NAVY,
    )
    figure.savefig(OUT / "v2_stability.png", dpi=100, facecolor=PAPER)
    print(OUT / "v2_stability.png")


def comparison_figure() -> None:
    payload = json.loads((DIR / "method_comparison.json").read_text(encoding="utf-8"))
    rows = payload["rows"]
    figure, ax = plt.subplots(figsize=(9.4, 5.4))
    figure.subplots_adjust(left=0.09, right=0.98, top=0.8, bottom=0.2)
    selective = Path("research/reviewflow/exp_v2/selectivenet.json")
    if selective.is_file():
        payload = json.loads(selective.read_text(encoding="utf-8"))
        for row in payload["rows"]:
            rows = list(rows) + [
                {
                    "method": f"SelectiveNet seed {row['seed']}",
                    "target": 0.05,
                    "risk_coverage": row["selection_curve"],
                }
            ]
    published = Path("research/reviewflow/benchmark_results_transformer.json")
    if published.is_file():
        curve = json.loads(published.read_text(encoding="utf-8"))["risk_coverage"]
        rows = list(rows) + [
            {
                "method": "DistilBERT (published)",
                "target": 0.05,
                "risk_coverage": curve,
            }
        ]
    palette = [SLATE, TEAL, AMBER, NAVY, "#9B6A9E", "#5C8A3A"]
    seen = []
    for row in rows:
        curve = row.get("risk_coverage")
        if not curve:
            continue
        name = row["method"] + ("" if row["target"] == 0.05 else f" @ {row['target']:.0%}")
        if name in seen:
            continue
        seen.append(name)
        ax.plot(
            [value * 100 for value in curve["coverage"]],
            [value * 100 for value in curve["risk"]],
            color=palette[(len(seen) - 1) % len(palette)],
            linewidth=2.0,
            label=name,
        )
    ax.axhline(5.0, color=AMBER, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.set_xlabel("coverage (%)")
    ax.set_ylabel("accepted error (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 20)
    ax.grid(axis="y", color=LINE, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8.4, frameon=False)
    ax.set_title(
        "Risk-coverage under each method with its own threshold",
        loc="left",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        pad=22,
    )
    figure.savefig(OUT / "v2_model_comparison.png", dpi=100, facecolor=PAPER)
    print(OUT / "v2_model_comparison.png")


if __name__ == "__main__":
    stability_figure()
    comparison_figure()
