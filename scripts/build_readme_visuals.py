"""Build README figures from published aggregates and actual fictional-input CLI output.

No training, raw source-survey rows, model files or test selection is involved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from airline_satisfaction.research.cli import inspect_quality

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/figures/readme"
NAVY, TEAL, GREY, AMBER = "#17354D", "#008477", "#A8B6C0", "#B77918"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_evidence() -> dict:
    controlled_path = ROOT / "research/experience_reliability/controlled_results/metrics.json"
    annual_path = ROOT / "research/sfo_transfer/results/metrics.json"
    example_path = ROOT / "examples/reliability_inputs.csv"
    controlled = json.loads(controlled_path.read_text(encoding="utf-8"))
    annual = json.loads(annual_path.read_text(encoding="utf-8"))
    tables = controlled["tables"]

    def performance(arm, condition):
        return next(
            row
            for row in tables["performance"]
            if row["arm"] == arm and row["scenario"] == condition
        )

    augmentation = {}
    for model in ["catboost", "tabm"]:
        plain_clean = performance(model + "_plain", "clean")["log_loss_mean"]
        augmented_clean = performance(model + "_augmented", "clean")["log_loss_mean"]
        plain_missing = performance(model + "_plain", "missing_30pct")["log_loss_mean"]
        augmented_missing = performance(model + "_augmented", "missing_30pct")["log_loss_mean"]
        augmentation[model] = {
            "clean_plain": plain_clean,
            "clean_augmented": augmented_clean,
            "missing30_plain": plain_missing,
            "missing30_augmented": augmented_missing,
            "missing30_nll_reduction_pct": 100
            * (plain_missing - augmented_missing)
            / plain_missing,
            "clean_nll_increase_pct": 100 * (augmented_clean - plain_clean) / plain_clean,
        }
    policies = {}
    for name in ["confidence_only", "quality_and_confidence"]:
        row = next(
            r
            for r in tables["policies"]
            if r["arm"] == "tabm_augmented"
            and r["scenario"] == "missing_30pct"
            and r["policy"] == name
        )
        cost = next(
            r
            for r in tables["costs"]
            if r["arm"] == row["arm"]
            and r["scenario"] == row["scenario"]
            and r["policy"] == name
            and r["review_cost"] == 0.05
        )
        policies[name] = {
            "accepted_fraction": row["coverage_mean"],
            "accepted_error": row["accepted_error_mean"],
            "errors_per_1000": row["accepted_errors_per_1000_mean"],
            "reviews_per_1000": row["reviews_per_1000_mean"],
            "cost_per_record_c005": cost["cost_per_record_mean"],
        }
    coverage = []
    for summary in annual["aggregate"]:
        runs = [r for r in annual["runs"] if r["model"] == summary["model"]]
        coverage.append(
            {
                "model": summary["model"],
                "auc": summary["roc_auc_mean"],
                "overall": summary["lac_coverage_mean"],
                "low_rating": float(
                    np.mean(
                        [
                            r["evaluation"]["conformal"]["lac"]["per_class"]["1"]["coverage"]
                            for r in runs
                        ]
                    )
                ),
            }
        )
    example_result = inspect_quality(pd.read_csv(example_path))
    return {
        "source_sha256": {
            str(path.relative_to(ROOT)).replace("\\", "/"): digest(path)
            for path in [controlled_path, annual_path, example_path]
        },
        "augmentation": augmentation,
        "policies": policies,
        "annual_coverage": coverage,
        "fictional_input_example": example_result.to_dict(orient="records"),
        "scope": "Published three-seed means on fixed held-out data; no new experiment. Input example is hand-written, model-free, not a prediction or risk guarantee.",
    }


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": NAVY,
            "text.color": NAVY,
            "axes.edgecolor": "#CBD5DB",
            "xtick.color": "#526774",
            "ytick.color": "#526774",
            "figure.facecolor": "#FAFBFA",
            "axes.facecolor": "#FAFBFA",
            "savefig.dpi": 180,
        }
    )


def save(fig, name):
    # Catch truncated titles/captions without treating this as subjective visual review.
    from matplotlib.text import Text

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    clipped = []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > bounds.width + 1 or box.y1 > bounds.height + 1:
            clipped.append(text.get_text())
    if clipped:
        raise AssertionError(f"Figure text outside canvas in {name}: {clipped}")
    fig.savefig(OUT / name, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_charts(evidence):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9))
    positions = np.array([0.0, 1.0])
    for ax, condition, title in [
        (axes[0], "clean", "Complete questionnaires"),
        (axes[1], "missing30", "30% service ratings removed"),
    ]:
        plain = [evidence["augmentation"][m][condition + "_plain"] for m in ["catboost", "tabm"]]
        aug = [evidence["augmentation"][m][condition + "_augmented"] for m in ["catboost", "tabm"]]
        for offset, values, color, label in [
            (-0.18, plain, GREY, "Without augmentation"),
            (0.18, aug, TEAL, "With augmentation"),
        ]:
            bars = ax.bar(positions + offset, values, 0.32, color=color, label=label, zorder=3)
            ax.bar_label(bars, labels=[f"{v:.4f}" for v in values], padding=4, fontsize=11)
        ax.set_xticks(positions, ["CatBoost", "TabM"])
        ax.set_ylim(0, 0.31)
        ax.set_ylabel("Negative log likelihood (lower is better)")
        ax.set_title(title, loc="left", pad=16)
        ax.grid(axis="y", alpha=0.17, zorder=0)
    axes[0].legend(frameon=False, loc="upper left", fontsize=10)
    improvements = evidence["augmentation"]
    fig.suptitle(
        "Training for missing answers improves probability quality",
        x=0.06,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.09,
        f"At 30% missingness: NLL down {improvements['catboost']['missing30_nll_reduction_pct']:.1f}% (CatBoost) / {improvements['tabm']['missing30_nll_reduction_pct']:.1f}% (TabM). Complete-data NLL rises slightly.",
        fontsize=11,
        color=TEAL,
    )
    fig.text(
        0.06,
        0.035,
        "Same imputation + missingness indicators. Means of 3 seeds on one fixed 20,000-row holdout. Simulated missingness; not a universal model ranking.",
        fontsize=8.5,
        color="#526774",
    )
    fig.subplots_adjust(top=0.80, bottom=0.26, left=0.065, right=0.98, wspace=0.28)
    save(fig, "missingness_gain.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    names = ["Confidence", "Quality + confidence"]
    policies = [evidence["policies"][p] for p in ["confidence_only", "quality_and_confidence"]]
    specs = [
        ("errors_per_1000", "Automatic errors / 1,000", 23, 1),
        ("reviews_per_1000", "Reviews / 1,000", 1050, 1),
        ("cost_per_record_c005", "Assumed cost / record", 0.06, 4),
    ]
    for ax, (field, title, upper, decimals) in zip(axes, specs, strict=True):
        values = [p[field] for p in policies]
        bars = ax.bar([0, 1], values, width=0.52, color=[TEAL, AMBER], zorder=3)
        ax.bar_label(
            bars, labels=[f"{v:.{decimals}f}" for v in values], padding=5, fontsize=13, color=NAVY
        )
        ax.set_xticks([0, 1], names)
        ax.set_ylim(0, upper)
        ax.grid(axis="y", alpha=0.17, zorder=0)
        ax.set_title(title, loc="left", fontsize=12, pad=15)
    fig.suptitle(
        "Show the cost of refusing a prediction—not just a lower error rate",
        x=0.055,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.055,
        0.08,
        "TabM augmented · 30% simulated missingness · fixed tuning thresholds · same 20,000 test records",
        fontsize=10,
        color="#526774",
    )
    fig.text(
        0.055,
        0.03,
        "Illustrative cost: automatic error = 1, perfect human review = 0.05. Not currency, measured staffing cost, or a policy recommendation.",
        fontsize=8.5,
        color="#526774",
    )
    fig.subplots_adjust(top=0.78, bottom=0.27, left=0.06, right=0.98, wspace=0.35)
    save(fig, "review_tradeoff.png")

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    rows = evidence["annual_coverage"]
    y = np.arange(len(rows))
    for offset, field, color, label in [
        (-0.17, "overall", NAVY, "All respondents"),
        (0.17, "low_rating", AMBER, "Low overall rating class"),
    ]:
        values = [100 * r[field] for r in rows]
        bars = ax.barh(y + offset, values, 0.29, color=color, label=label, zorder=3)
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in values], padding=6, fontsize=11)
    ax.set_yticks(y, ["Logistic regression", "CatBoost", "TabM"])
    ax.invert_yaxis()
    ax.set_xlim(0, 107)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Empirical prediction-set coverage (%)")
    ax.axvline(90, ls="--", color="#77858A", lw=1, zorder=0)
    ax.grid(axis="x", alpha=0.15, zorder=0)
    fig.suptitle(
        "Check who is missed: overall coverage is not class coverage",
        x=0.065,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, -0.35), fontsize=10)
    fig.text(
        0.065,
        0.035,
        "Official SFO 2016 → 2017 · 2,688 valid test responses · 3-seed means · low rating = Q7ALL 1–3. No subgroup or future-year guarantee.",
        fontsize=8.5,
        color="#526774",
    )
    fig.subplots_adjust(top=0.82, bottom=0.26, left=0.17, right=0.97)
    save(fig, "annual_coverage_gap.png")


def make_input_example(evidence, executable: Path | None):
    from playwright.sync_api import sync_playwright

    labels = {
        "complete": "All 14 ratings present",
        "two-unanswered": "Seat comfort + cleanliness missing",
        "digital-outage": "Wi-Fi + booking + boarding missing",
        "answer-already-known": "Overall answer already available",
        "not-applicable-zero": "Wi-Fi = 0 (observed, not missing)",
        "invalid-rating": "Wi-Fi = 8 (outside schema)",
    }
    actions = {
        "eligible_for_research_scoring": ("Eligible for research scoring", "teal"),
        "review_or_recollect": ("Review / recollect", "amber"),
        "use_observed_answer": ("Use observed answer", "navy"),
    }
    rows = []
    for r in evidence["fictional_input_example"]:
        action, color = actions[r["action"]]
        rows.append(
            f'<tr><td>{escape(labels[r["id"]])}</td><td class="number">{r["missing_rating_count"]}</td><td><span class="pill {color}">{action}</span></td></tr>'
        )
    html = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><style>
    *{box-sizing:border-box}body{margin:0;padding:42px 48px;background:#f3f5f3;color:#17354d;font-family:Arial,sans-serif}
    .eyebrow{font-size:13px;letter-spacing:2px;color:#008477;font-weight:bold}h1{font-size:32px;margin:15px 0 8px}p{font-size:16px;color:#536774;line-height:1.55}
    .command{padding:16px 18px;border:1px solid #d8e3e3;border-radius:9px;background:#fff;font-family:Consolas,monospace;font-size:14px;margin:21px 0}
    table{border-collapse:collapse;width:100%;background:white;border:1px solid #d8e3e3}th,td{text-align:left;padding:15px 18px;border-bottom:1px solid #e4eaea;font-size:17px}th{font-size:13px;letter-spacing:1px;color:#627580;background:#f9fbfa}.number{text-align:center;width:150px}
    .pill{display:inline-block;padding:8px 11px;border-radius:6px;font-size:15px;font-weight:bold}.teal{color:#00786c;background:#e5f4ee}.amber{color:#9b6515;background:#fff0d4}.navy{color:#234c68;background:#eaf0f6}
    .footer{font-size:14px;color:#526774;margin:20px 0 0}strong{color:#17354d}</style>
    <div class="eyebrow">ACTUAL CLI OUTPUT · HAND-WRITTEN FICTIONAL INPUTS</div>
    <h1>Know what is missing before trusting a score.</h1>
    <p>One CSV in → explicit input reasons out. No prediction model is loaded.</p>
    <div class="command">experience-reliability inspect-quality --input examples/reliability_inputs.csv</div>
    <table><thead><tr><th>INPUT CONDITION</th><th class="number">MISSING RATINGS</th><th>ACTUAL ACTION</th></tr></thead><tbody>"""
        + "".join(rows)
        + """</tbody></table>
    <p class="footer"><strong>Eligible ≠ predicted or certified reliable.</strong> Passing this completeness/schema rule only allows research scoring.<br>
    If an overall answer is available, use it; do not replace it with a model estimate.</p></html>"""
    )
    work = ROOT / "artifacts/readme-visuals"
    work.mkdir(parents=True, exist_ok=True)
    (work / "input_example.html").write_text(html, encoding="utf-8")
    with sync_playwright() as pw:
        options = {"headless": True}
        if executable:
            options["executable_path"] = str(executable)
        browser = pw.chromium.launch(**options)
        page = browser.new_page(viewport={"width": 1200, "height": 850}, device_scale_factor=1)
        page.set_content(html, wait_until="load")
        sizes = page.evaluate(
            "({w:innerWidth,sw:document.documentElement.scrollWidth,h:document.documentElement.scrollHeight})"
        )
        if sizes["sw"] > sizes["w"]:
            raise AssertionError("Input example overflows its viewport")
        page.screenshot(path=str(OUT / "input_output.png"), full_page=True)
        browser.close()
    return sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", type=Path)
    parser.add_argument("--charts-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    evidence = load_evidence()
    make_charts(evidence)
    if not args.charts_only:
        evidence["input_example_render"] = make_input_example(evidence, args.browser)
    evidence["figure_semantics"] = {
        "missingness_gain.png": "Published model pipeline NLL, before/after augmentation; clean penalty visible; linear zero-origin axes.",
        "review_tradeoff.png": "Same experiment, fixed policies; errors and reviews per total records, not conditional percentages; assumed cost0.05.",
        "annual_coverage_gap.png": "Separate airport-rating task; marginal coverage vs low-rating class; not classifier accuracy.",
        "input_output.png": "Rendered actual input-quality function outputs on hand-written examples, not raw survey data or a prediction app.",
    }
    (OUT / "claims.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "augmentation": evidence["augmentation"],
                "figures": list(evidence["figure_semantics"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
