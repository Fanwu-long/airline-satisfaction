"""Render the ReviewFlow evidence figures from committed aggregate results.

Input: research/reviewflow/benchmark_results.json (aggregates only; no text or raw rows).
Output: reports/figures/reviewflow/*.png. The numbers on the figures are read from the
committed benchmark result, never typed in by hand.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BRAND = {
    "navy": "#17354D",
    "teal": "#008477",
    "teal_light": "#7FD6C6",
    "amber": "#B77918",
    "slate": "#526774",
    "muted": "#6B7D88",
    "grid": "#E4EAEA",
    "paper": "#FAFBFA",
    "line": "#D8E3E3",
}
FONT = "DejaVu Sans"


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": FONT,
            "font.size": 10.5,
            "figure.facecolor": BRAND["paper"],
            "axes.facecolor": BRAND["paper"],
            "savefig.facecolor": BRAND["paper"],
            "text.color": BRAND["navy"],
            "axes.labelcolor": BRAND["slate"],
            "axes.edgecolor": BRAND["line"],
            "xtick.color": BRAND["muted"],
            "ytick.color": BRAND["muted"],
            "axes.grid": False,
            "legend.frameon": False,
            "figure.dpi": 100,
        }
    )


def clean_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(BRAND["line"])
    ax.spines["bottom"].set_color(BRAND["line"])
    ax.grid(axis="y", color=BRAND["grid"], linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)


def title_block(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=14.5, fontweight="bold", pad=26, color=BRAND["navy"])
    ax.text(
        0, 1.015, subtitle, transform=ax.transAxes, fontsize=9.5, color=BRAND["muted"], va="bottom"
    )


def caption(fig, text: str, left: float = 0.085) -> None:
    wrapped = textwrap.fill(text, width=112)
    fig.text(left, 0.02, wrapped, fontsize=8.2, color=BRAND["muted"], ha="left", va="bottom")


def framed_figure(width: float, height: float, *, bottom: float = 0.22):
    figure, ax = plt.subplots(figsize=(width, height))
    figure.subplots_adjust(left=0.085, right=0.98, top=0.80, bottom=bottom)
    return figure, ax


def percent(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def risk_coverage(results: dict, out: Path) -> Path:
    curve = results["risk_coverage"]
    primary = results["threshold"]["primary"]
    test = primary["test"]
    base_error = curve["always_auto_error"]
    coverage = [value * 100 for value in curve["coverage"]]
    risk = [value * 100 for value in curve["risk"]]
    figure, ax = framed_figure(8.6, 5.4)
    ax.plot(coverage, risk, color=BRAND["teal"], linewidth=2.4, label="confidence-ordered routing")
    ax.axhline(
        base_error * 100,
        color=BRAND["slate"],
        linewidth=1.3,
        linestyle=(0, (4, 3)),
        label="random selection (risk = base error)",
    )
    ax.fill_between(coverage, 0, risk, color=BRAND["teal"], alpha=0.07)
    ax.scatter(
        [test["coverage"] * 100],
        [test["accepted_error"] * 100],
        s=110,
        color=BRAND["amber"],
        edgecolor="white",
        linewidth=1.6,
        zorder=5,
        label="frozen threshold on test",
    )
    ax.annotate(
        f"tau = {primary['tau']}\naccepts {percent(test['coverage'])} of records\n"
        f"at {percent(test['accepted_error'])} error",
        xy=(test["coverage"] * 100, test["accepted_error"] * 100),
        xytext=(test["coverage"] * 100 - 34, test["accepted_error"] * 100 + 4.6),
        fontsize=9.5,
        color=BRAND["navy"],
        arrowprops={"arrowstyle": "-|>", "color": BRAND["amber"], "linewidth": 1.2},
        bbox={"boxstyle": "round,pad=0.45", "fc": "white", "ec": BRAND["line"], "lw": 0.9},
    )
    ax.annotate(
        f"always auto: {percent(base_error)} error",
        xy=(100, base_error * 100),
        xytext=(58, base_error * 100 + 5.2),
        fontsize=9.5,
        color=BRAND["slate"],
        arrowprops={"arrowstyle": "-|>", "color": BRAND["slate"], "linewidth": 1.0},
    )
    ax.set_xlabel("coverage: share of records accepted without review")
    ax.set_ylabel("accepted error rate")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, max(28.0, max(risk[:120]) * 1.05))
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.legend(loc="upper left", fontsize=9.5, handlelength=2.4)
    title_block(
        ax,
        "Routing with a stated risk target is measurable",
        "BANKING77 frozen test split, n=3,080; TF-IDF + logistic regression; "
        "threshold selected on a separate policy split",
    )
    caption(
        figure,
        "Confidence ordering is read from calibrated scores. The dashed line is the error rate of a random "
        "subset at the same coverage; below it, routing spends review where errors concentrate.",
    )
    path = out / "risk_coverage.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def review_yield(results: dict, out: Path) -> Path:
    entries = results["review_budget"]["test"]
    budgets = [entry["budget"] * 100 for entry in entries]
    captured = [entry["confidence_capture"] * 100 for entry in entries]
    random_baseline = [entry["random_expected"] * 100 for entry in entries]
    queue_error = [entry["confidence_queue_error_rate"] * 100 for entry in entries]
    residual = [entry["confidence_oracle_residual_error_rate"] * 100 for entry in entries]
    lifts = [entry["confidence_lift_vs_random"] for entry in entries]
    figure, ax = framed_figure(8.6, 5.6, bottom=0.30)
    positions = range(len(budgets))
    width = 0.36
    bars = ax.bar(
        [position - width / 2 for position in positions],
        captured,
        width,
        color=BRAND["teal"],
        label="lowest-confidence queue (ReviewFlow)",
        zorder=3,
    )
    ax.bar(
        [position + width / 2 for position in positions],
        random_baseline,
        width,
        color="#CBD5DB",
        label="random queue (expected)",
        zorder=3,
    )
    for bar, lift in zip(bars, lifts, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.6,
            f"{lift:.1f}x",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=BRAND["teal"],
        )
    ax.scatter(
        positions,
        residual,
        marker="D",
        s=44,
        color=BRAND["amber"],
        zorder=4,
        label="hypothetical perfect-review residual error (upper bound)",
    )
    for position, value in zip(positions, residual, strict=True):
        ax.annotate(
            f"{value:.1f}%",
            xy=(position, value),
            xytext=(0, -16),
            textcoords="offset points",
            ha="center",
            fontsize=8.4,
            color=BRAND["amber"],
        )
    ax.set_xticks(list(positions))
    ax.set_xticklabels(
        [
            f"review {budget:.0f}% of batch\nqueue error rate {error:.0f}%"
            for budget, error in zip(budgets, queue_error, strict=True)
        ]
    )
    ax.set_ylim(-14, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("share of all model errors inside the queue")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.tick_params(axis="x", pad=6, length=0)
    ax.legend(loc="upper left", fontsize=9)
    title_block(
        ax,
        "A small review budget catches a large share of errors",
        "Same frozen test scores; the queue is ranked by ascending confidence and a fixed budget is reviewed",
    )
    caption(
        figure,
        "Bars are measured from model errors only. The diamond line assumes a perfect reviewer who fixes every "
        "queued record: it is an upper bound, not a measured human result, and no reviewer data is used.",
    )
    path = out / "review_yield.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def calibration(results: dict, out: Path) -> Path:
    block = results["always_auto"]["test"]
    raw, calibrated = block["raw"], block["temperature"]
    figure, ax = framed_figure(8.6, 5.4)
    ax.plot([0, 1], [0, 1], color=BRAND["line"], linewidth=1.4, linestyle=(0, (3, 3)))
    ax.text(0.72, 0.76, "perfect calibration", color=BRAND["muted"], fontsize=8.6, rotation=36)

    def series(bins, color, label):
        points = [
            (bin_["mean_confidence"], bin_["accuracy"], bin_["count"])
            for bin_ in bins
            if bin_["count"]
        ]
        sizes = [8 + 3.2 * (point[2] ** 0.5) for point in points]
        ax.plot(
            [point[0] for point in points],
            [point[1] for point in points],
            color=color,
            linewidth=2.2,
            marker="o",
            markersize=0,
            label=label,
            zorder=3,
        )
        ax.scatter(
            [point[0] for point in points],
            [point[1] for point in points],
            s=sizes,
            color=color,
            edgecolor="white",
            linewidth=1.2,
            zorder=4,
        )

    series(raw["bins"], BRAND["amber"], f"raw scores (ECE {percent(raw['ece'])})")
    series(
        calibrated["bins"], BRAND["teal"], f"temperature-scaled (ECE {percent(calibrated['ece'])})"
    )
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("mean predicted confidence in bin")
    ax.set_ylabel("observed accuracy in bin")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.legend(loc="upper left", fontsize=9.5)
    ax.text(
        0.985,
        0.05,
        f"NLL {raw['nll']:.3f} -> {calibrated['nll']:.3f}\n"
        f"Brier {raw['brier']:.3f} -> {calibrated['brier']:.3f}\n"
        f"marker size = bin population",
        ha="right",
        va="bottom",
        fontsize=9,
        color=BRAND["slate"],
        bbox={"boxstyle": "round,pad=0.5", "fc": "white", "ec": BRAND["line"], "lw": 0.9},
    )
    title_block(
        ax,
        "Review decisions need probabilities that mean what they say",
        "Reliability of the frozen test scores before and after one scalar temperature fitted on a held-out split",
    )
    caption(
        figure,
        "Temperature scaling changes no prediction: accuracy is unchanged. It changes how much of the "
        "review budget a given threshold spends, which is why the policy freezes scores before routing.",
    )
    path = out / "calibration.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def _box(ax, x, y, width, height, text, face, edge, fontsize=9.4, weight="normal"):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.1,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=BRAND["navy"],
        weight=weight,
        zorder=3,
    )


def _arrow(ax, start, end, color):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            color=color,
            linewidth=1.4,
            zorder=1,
        )
    )


def workflow_diagram(results: dict, out: Path) -> Path:
    primary = results["threshold"]["primary"]
    test = primary["test"]
    budgets = results["review_budget"]["test"]
    five = budgets[0]
    figure, ax = plt.subplots(figsize=(11.4, 4.9))
    figure.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    stages = [
        (0.010, "1. Any classifier\nor imported scores", 0.165, "#EAF0F6"),
        (0.205, "2. Frozen policy\nthreshold / capacity / audit", 0.185, "#E5F4EE"),
        (0.420, "3. Three explicit states\nauto / queue / pending", 0.185, "#FFF0D4"),
        (0.635, "4. Human decision\napprove / correct / unable", 0.185, "#EAF0F6"),
        (0.850, "5. Local state\ndecisions + events", 0.145, "#E5F4EE"),
    ]
    for x, label, width, face in stages:
        _box(ax, x, 0.46, width, 0.26, label, face, BRAND["line"])
    for index in range(len(stages) - 1):
        start_x = stages[index][0] + stages[index][2] + 0.004
        _arrow(ax, (start_x, 0.59), (stages[index + 1][0] - 0.004, 0.59), BRAND["slate"])
    _arrow(ax, (0.9225, 0.455), (0.9225, 0.30), BRAND["teal"])
    ax.text(
        0.932,
        0.30,
        "CSV / audit JSON export",
        ha="left",
        va="center",
        fontsize=9,
        color=BRAND["teal"],
    )
    _arrow(ax, (0.05, 0.455), (0.05, 0.34), BRAND["amber"])
    ax.text(
        0.062,
        0.34,
        "weak labels and corrections are evidence, not ground truth",
        ha="left",
        va="center",
        fontsize=9,
        color=BRAND["amber"],
    )
    ax.text(
        0.012,
        0.885,
        "ReviewFlow: a routing and review workflow, not a better classifier",
        fontsize=14.5,
        fontweight="bold",
        color=BRAND["navy"],
        ha="left",
    )
    ax.text(
        0.012,
        0.815,
        "The model stays replaceable. The frozen policy decides what may leave automatically, what needs "
        "a person and what stays pending.",
        fontsize=9.5,
        color=BRAND["muted"],
        ha="left",
    )
    ax.text(
        0.012,
        0.155,
        f"Frozen test evidence: {percent(test['coverage'])} of records auto-routed at "
        f"{percent(test['accepted_error'])} accepted error; a {five['budget']:.0%} review budget "
        f"contains {percent(five['confidence_capture'])} of all model errors.",
        fontsize=9.5,
        color=BRAND["slate"],
        ha="left",
    )
    ax.text(
        0.012,
        0.085,
        "No authentication, enterprise access control or tamper-proof audit is supplied. "
        "Reviewer decisions are separate from independent ground truth.",
        fontsize=9,
        color=BRAND["muted"],
        ha="left",
    )
    path = out / "workflow.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def outcome_comparison(results: dict, out: Path) -> Path:
    """One glance: automatic acceptance versus a same-size low-confidence review."""
    test = results["always_auto"]["test"]["temperature"]
    routed = results["threshold"]["primary"]["test"]
    budget = next(row for row in results["review_budget"]["test"] if row["budget"] == 0.2)
    total = test["records"]
    total_errors = test["error_count"]
    accepted = routed["accepted_records"]
    accepted_errors = round(routed["accepted_error"] * accepted)
    reviewed = total - accepted
    queue = budget["queue_size"]
    captured = round(budget["confidence_capture"] * total_errors)
    figure, ax = plt.subplots(figsize=(11.2, 5.6))
    figure.subplots_adjust(left=0.03, right=0.97, top=0.78, bottom=0.16)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.0,
        0.94,
        "Same 3,080 customer messages, two different uses of the model",
        fontsize=16,
        fontweight="bold",
        color=BRAND["navy"],
        ha="left",
    )
    ax.text(
        0.0,
        0.86,
        "Official BANKING77 test split. The threshold and the queue order were frozen before this split was scored.",
        fontsize=10,
        color=BRAND["muted"],
        ha="left",
    )

    def card(x, title, face, lines):
        patch = FancyBboxPatch(
            (x, 0.18),
            0.46,
            0.60,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=face,
            edgecolor=BRAND["line"],
            linewidth=1.1,
        )
        ax.add_patch(patch)
        ax.text(
            x + 0.03, 0.70, title, fontsize=13, fontweight="bold", color=BRAND["navy"], ha="left"
        )
        y = 0.60
        for value, label in lines:
            ax.text(
                x + 0.03, y, value, fontsize=18, fontweight="bold", color=BRAND["navy"], ha="left"
            )
            ax.text(
                x + 0.23,
                y + 0.005,
                label,
                fontsize=10.5,
                color=BRAND["slate"],
                ha="left",
                va="center",
            )
            y -= 0.105

    card(
        0.0,
        "A. Let the confident 87% go automatically",
        "#E5F4EE",
        [
            (f"{accepted:,}", "messages leave without review"),
            (f"{accepted_errors}", f"of those are still wrong ({routed['accepted_error']:.2%})"),
            (f"{reviewed}", "uncertain messages stay for people"),
        ],
    )
    card(
        0.52,
        "B. Spend review on the least confident 20%",
        "#FFF0D4",
        [
            (f"{queue}", "messages a person would open"),
            (f"{captured}", f"of all {total_errors} model errors are in them"),
            (f"{budget['confidence_lift_vs_random']:.1f}x", "more errors than reviewing at random"),
        ],
    )
    figure.text(
        0.03,
        0.045,
        "Panel A is the frozen 5% risk target. Panel B is queue ordering, not a claim that a person fixes every error. "
        "No time saved or staffing cost is measured.",
        fontsize=8.6,
        color=BRAND["muted"],
        ha="left",
    )
    path = out / "outcome_comparison.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def threshold_review(results: dict, out: Path) -> Path:
    """Show staffing for the records the frozen threshold actually holds back."""
    total = results["always_auto"]["test"]["temperature"]["records"]
    review = results["threshold"]["primary"]["held_back_review"]
    held = review["held_back_count"]
    held_errors = review["held_back_error_count"]
    labels = {
        0: "Review none of them",
        100: "Review the least certain quarter",
        200: "Review the least certain half",
        held: "Review every held-back message",
    }
    rows = []
    for row in reversed(review["rows"]):
        size = row["review_size"]
        rows.append(
            (
                labels.get(size, f"Review {size:,}"),
                f"{size:,}",
                f"{row['held_back_errors_captured']:,} / {held_errors:,}",
                f"{row['residual_error_count']:,} / {total:,} = {row['residual_error_rate']:.2%}",
            )
        )
    figure, ax = framed_figure(10.4, 5.5, bottom=0.18)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(
        0,
        1.08,
        "After the threshold: how many held-back messages need a person?",
        fontsize=15,
        fontweight="bold",
        color=BRAND["navy"],
        transform=ax.transAxes,
    )
    ax.text(
        0,
        1.005,
        f"The frozen rule holds back {held:,} of {total:,} test messages. This is not the separate 20% budget.",
        fontsize=9.5,
        color=BRAND["muted"],
        transform=ax.transAxes,
    )
    headers = [
        "Choice",
        "People open",
        "Held-back errors found",
        f"Errors still left in all {total:,}",
    ]
    xs = [0.0, 0.43, 0.60, 0.80]
    for x, header in zip(xs, headers, strict=True):
        ax.text(x, 0.86, header, fontsize=9, fontweight="bold", color=BRAND["slate"])
    for index, row in enumerate(rows):
        y = 0.72 - index * 0.15
        face = "#E5F4EE" if index == 0 else "#FAFBFA"
        ax.add_patch(
            FancyBboxPatch(
                (0, y - 0.045),
                0.98,
                0.12,
                boxstyle="round,pad=0.003,rounding_size=0.008",
                facecolor=face,
                edgecolor=BRAND["line"],
                linewidth=0.8,
            )
        )
        for x, value in zip(xs, row, strict=True):
            ax.text(
                x + 0.015,
                y + 0.012,
                value,
                fontsize=10,
                color=BRAND["navy"],
                fontweight="bold" if index == 0 else "normal",
                va="center",
            )
    caption(
        figure,
        "Counts come from one scoring of the saved model at tau 0.685. Residual error assumes every opened message is corrected; that assumption is not measured with real reviewers. The 2,681 automatic messages still contain 112 errors.",
    )
    path = out / "threshold_review.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def full_test_outcome(results: dict, out: Path) -> Path:
    """Summarise the published 3,080-message test result without adding reviewer data."""
    auto = results["always_auto"]["test"]["temperature"]
    routed = results["threshold"]["primary"]["test"]
    held = results["threshold"]["primary"]["held_back_review"]
    budget = next(row for row in results["review_budget"]["test"] if row["budget"] == 0.2)
    figure, ax = framed_figure(10.6, 5.2, bottom=0.18)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(
        0,
        1.08,
        "Published test split: automatic decisions and review load",
        fontsize=15,
        fontweight="bold",
        color=BRAND["navy"],
        transform=ax.transAxes,
    )
    rows = [
        ("Messages", f"{auto['records']:,}"),
        ("Automatic", f"{routed['accepted_records']:,} ({routed['coverage']:.2%})"),
        ("Held back", f"{held['held_back_count']:,}"),
        (
            "Errors in automatic",
            f"{routed['accepted_error_count']:,} ({routed['accepted_error']:.2%})",
        ),
        ("Errors in held-back", f"{held['held_back_error_count']:,}"),
        ("20% low-confidence capture", f"{budget['confidence_capture']:.2%}"),
    ]
    for index, (label, value) in enumerate(rows):
        y = 0.82 - index * 0.12
        ax.text(0.05, y, label, fontsize=12, color=BRAND["slate"])
        ax.text(0.62, y, value, fontsize=13, fontweight="bold", color=BRAND["navy"])
    caption(
        figure,
        "Counts come from the published model scores for all 3,080 official test messages. No human review is included in this figure.",
    )
    path = out / "full_test_outcome.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("research/reviewflow/benchmark_results.json"),
        help="Committed aggregate benchmark JSON",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("reports/figures/reviewflow"), help="Figure directory"
    )
    args = parser.parse_args(argv)
    configure()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    paths = [
        outcome_comparison(results, args.out),
        threshold_review(results, args.out),
        risk_coverage(results, args.out),
        review_yield(results, args.out),
        calibration(results, args.out),
        workflow_diagram(results, args.out),
        full_test_outcome(results, args.out),
    ]
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    main()
