"""Render the v1-versus-v2 threshold comparison from exp_v2/crc_threshold.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

NAVY = "#17354D"
TEAL = "#008477"
AMBER = "#B77918"
SLATE = "#526774"
MUTED = "#6B7D88"
LINE = "#D8E3E3"
PAPER = "#FAFBFA"


def main() -> int:
    payload = json.loads(
        Path("research/reviewflow/exp_v2/crc_threshold.json").read_text(encoding="utf-8")
    )
    figure, ax = plt.subplots(figsize=(9.2, 5.6))
    figure.subplots_adjust(left=0.09, right=0.98, top=0.82, bottom=0.2)
    colors = {"tfidf": SLATE, "distilbert": TEAL}
    labels = {"tfidf": "TF-IDF + LR", "distilbert": "DistilBERT"}
    for name, row in payload["models"].items():
        curve = row["risk_coverage"]
        ax.plot(
            [value * 100 for value in curve["coverage"]],
            [value * 100 for value in curve["risk"]],
            color=colors[name],
            linewidth=2.0,
        ) if False else None
        coverage = [value * 100 for value in curve["coverage"]]
        risk = [value * 100 for value in curve["risk"]]
        ax.plot(coverage, risk, color=colors[name], linewidth=2.0, label=labels[name])
        v1 = row["point_estimate_rule"]["test"]
        v2 = row["wilson_upper_rule"]["test"]
        ax.scatter(
            [v1["coverage"] * 100],
            [v1["accepted_error"] * 100],
            s=70,
            color=AMBER,
            edgecolor="white",
            zorder=5,
        )
        ax.scatter(
            [v2["coverage"] * 100],
            [v2["accepted_error"] * 100],
            s=90,
            marker="D",
            color=colors[name],
            edgecolor="white",
            zorder=6,
        )
        ax.annotate(
            f"v2 tau={row['wilson_upper_rule']['tau']}\nupper {v2['error_wilson95'][1] * 100:.2f}%",
            xy=(v2["coverage"] * 100, v2["accepted_error"] * 100),
            xytext=(-118, 26),
            fontsize=8.6,
            color=NAVY,
            arrowprops={"arrowstyle": "-|>", "color": colors[name], "linewidth": 0.9},
        )
    ax.axhline(5.0, color=AMBER, linewidth=1.1, linestyle=(0, (4, 3)))
    ax.set_xlabel("coverage: share of records accepted without review (%)")
    ax.set_ylabel("accepted error rate (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 22)
    ax.grid(axis="y", color=LINE, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [
        Patch(color=SLATE, label="TF-IDF + LR"),
        Patch(color=TEAL, label="DistilBERT"),
        Patch(color=AMBER, label="v1 point-estimate operating point"),
        Patch(color=NAVY, label="v2 Wilson-bound operating point (diamonds)"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8.6, frameon=False)
    ax.set_title(
        "Selecting the threshold on the interval bound costs about 4 coverage points",
        loc="left",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        pad=26,
    )
    ax.text(
        0,
        1.015,
        "Official 3,080-message test split; threshold selected on the policy split under each rule",
        transform=ax.transAxes,
        fontsize=9,
        color=MUTED,
        va="bottom",
    )
    print("figsize", figure.get_size_inches(), "dpi", figure.dpi)
    out = Path("reports/figures/reviewflow/v2_crc_comparison.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=100, facecolor=PAPER)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
