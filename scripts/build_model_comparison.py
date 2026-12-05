"""Compare the two measured baselines without changing either published result."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BRAND = {
    "navy": "#17354D",
    "teal": "#008477",
    "amber": "#B77918",
    "slate": "#526774",
    "muted": "#6B7D88",
    "line": "#D8E3E3",
    "paper": "#FAFBFA",
}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_metrics(data):
    block = data["always_auto"]["test"]
    accuracy = block["accuracy"] if "accuracy" in block else block["temperature"]["accuracy"]
    ece = block["ece"] if "ece" in block else block["temperature"]["ece"]
    routed = data["threshold"]["primary"]["test"]
    held = data["threshold"]["primary"]["held_back_review"]
    return {
        "accuracy": accuracy,
        "ece": ece,
        "tau": routed["tau"],
        "coverage": routed["coverage"],
        "accepted_error": routed["accepted_error"],
        "held_back": held["held_back_count"],
        "budget": [row["confidence_capture"] for row in data["review_budget"]["test"]],
    }


def main():
    results = {
        "TF-IDF + logistic regression": test_metrics(
            load("research/reviewflow/benchmark_results.json")
        ),
        "Fine-tuned DistilBERT": test_metrics(
            load("research/reviewflow/benchmark_results_transformer.json")
        ),
    }
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))
    figure.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.18, wspace=0.28)
    labels = list(results)
    colors = [BRAND["slate"], BRAND["teal"]]
    coverage = [results[name]["coverage"] * 100 for name in labels]
    error = [results[name]["accepted_error"] * 100 for name in labels]
    axes[0].bar(labels, coverage, color=colors)
    for index, value in enumerate(coverage):
        axes[0].text(
            index, value + 1.2, f"{value:.1f}%", ha="center", fontsize=10, color=BRAND["navy"]
        )
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("automatic coverage")
    axes[0].set_title("Accepted without review (5% target)", fontsize=12, loc="left")
    axes[0].text(
        0.0,
        -0.22,
        "accepted error: " + " vs ".join(f"{value:.2f}%" for value in error),
        transform=axes[0].transAxes,
        fontsize=9,
        color=BRAND["muted"],
    )
    budgets = [5, 10, 20, 30]
    for index, name in enumerate(labels):
        values = [value * 100 for value in results[name]["budget"]]
        axes[1].plot(budgets, values, marker="o", color=colors[index], label=name)
    axes[1].set_xlabel("review budget (% of batch)")
    axes[1].set_ylabel("model errors captured (%)")
    axes[1].set_title("Error capture by review budget", fontsize=12, loc="left")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(axis="y", color=BRAND["line"], linewidth=0.8)
    for axis in axes:
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.suptitle(
        "Two baselines measured under the same frozen protocol",
        x=0.07,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color=BRAND["navy"],
    )
    out = Path("reports/figures/reviewflow/model_comparison.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, bbox_inches="tight")
    print(out)
    for name, values in results.items():
        print(name, values)


if __name__ == "__main__":
    main()
