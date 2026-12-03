"""Recompute pilot metrics and export aggregate-only results and figures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from .pilot import write_json

COLORS = {"catboost": "#183B56", "tabm": "#00877E"}
SCENARIOS = ["clean", "missing_10pct", "missing_30pct", "digital_ratings_outage"]
LABELS = ["Complete", "10% missing", "30% missing", "Digital outage"]


def verify(result: dict, directory: Path) -> tuple[dict, dict]:
    """Recompute metric values and conformal quantities from saved predictions."""
    arrays = {}
    checks = 0
    for run in result["runs"]:
        key = f"{run['model']}_{run['seed']}"
        with np.load(directory / key / "predictions.npz") as saved:
            arrays[key] = {name: saved[name] for name in saved.files}
        prediction = arrays[key]
        y = prediction["y_test"]
        for scenario in SCENARIOS:
            p = prediction[scenario + "_selected"]
            if len(p) != len(y) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
                raise AssertionError(f"Invalid prediction array: {key}/{scenario}")
            metric = run["evaluation"]["scenarios"][scenario]["selected_metrics"]
            independent = {
                "roc_auc": roc_auc_score(y, p),
                "average_precision": average_precision_score(y, p),
                "brier": brier_score_loss(y, p),
                "log_loss": log_loss(y, np.clip(p, 1e-12, 1 - 1e-12)),
                "accuracy_at_0_5": ((p >= 0.5) == y).mean(),
            }
            for name, value in independent.items():
                if not np.isclose(value, metric[name], atol=1e-12):
                    raise AssertionError(f"Metric mismatch: {key}/{scenario}/{name}")
                checks += 1
            for method in ("lac", "aps"):
                for alpha in result["config"]["alphas"]:

                    def scores(probability, selected_method=method):
                        probs = np.column_stack([1 - probability, probability])
                        if selected_method == "lac":
                            return 1 - probs
                        # Independent binary expression. A probability tie gives 1 for both classes.
                        return np.column_stack(
                            [
                                np.where(probs[:, 0] > probs[:, 1], probs[:, 0], 1.0),
                                np.where(probs[:, 1] > probs[:, 0], probs[:, 1], 1.0),
                            ]
                        )

                    cal = scores(prediction["selected_conformal_calibration"])
                    cy = prediction["y_conformal_calibration"]
                    rank = int(np.ceil((len(cy) + 1) * (1 - alpha)))
                    q = (
                        np.sort(cal[np.arange(len(cy)), cy])[rank - 1]
                        if rank <= len(cy)
                        else np.inf
                    )
                    ckey = f"{method}_alpha{alpha}"
                    frozen = run["evaluation"]["conformal_quantiles"][ckey]["quantile"]
                    if not np.isclose(q, frozen, atol=1e-12):
                        raise AssertionError(f"Quantile mismatch: {key}/{ckey}")
                    sets = scores(p) <= q
                    actual = run["evaluation"]["scenarios"][scenario]["conformal"][ckey]
                    if not np.isclose(
                        sets[np.arange(len(y)), y].mean(), actual["coverage"], atol=1e-12
                    ):
                        raise AssertionError(f"Coverage mismatch: {key}/{scenario}/{ckey}")
                    if not np.isclose(sets.sum(1).mean(), actual["mean_set_size"], atol=1e-12):
                        raise AssertionError("Set size mismatch")
                    checks += 3
    return arrays, {
        "passed": True,
        "metric_and_quantile_checks": checks,
        "source": "Recomputed from saved predictions, not copied from aggregate tables.",
    }


def paired_loss_intervals(arrays: dict, seeds: list[int], iterations: int = 500) -> list[dict]:
    """Post-hoc descriptive paired bootstrap of seed-average per-row losses."""
    rng = np.random.default_rng(20261202)
    output = []
    for scenario in SCENARIOS:
        y = arrays[f"catboost_{seeds[0]}"]["y_test"]
        losses = {}
        for model in COLORS:
            for metric in ("nll", "brier"):
                members = []
                for seed in seeds:
                    entry = arrays[f"{model}_{seed}"]
                    np.testing.assert_array_equal(y, entry["y_test"])
                    p = np.clip(entry[scenario + "_selected"], 1e-12, 1 - 1e-12)
                    members.append(
                        -(y * np.log(p) + (1 - y) * np.log1p(-p))
                        if metric == "nll"
                        else (p - y) ** 2
                    )
                losses[model + metric] = np.mean(members, axis=0)
        deltas = {m: losses["tabm" + m] - losses["catboost" + m] for m in ("nll", "brier")}
        boot = {metric: [] for metric in deltas}
        for _ in range(iterations):
            idx = rng.integers(0, len(y), len(y))
            for metric, delta in deltas.items():
                boot[metric].append(float(delta[idx].mean()))
        for metric in deltas:
            output.append(
                {
                    "scenario": scenario,
                    "metric": metric,
                    "tabm_minus_catboost": float(deltas[metric].mean()),
                    "paired_row_bootstrap_95pct": np.quantile(
                        boot[metric], [0.025, 0.975]
                    ).tolist(),
                    "resamples": iterations,
                }
            )
    return output


def compact_results(result: dict, arrays: dict, verification: dict) -> dict:
    runs = []
    for run in result["runs"]:
        ev = run["evaluation"]
        compact = {
            "model": run["model"],
            "seed": run["seed"],
            "fit": run["fit"],
            "selected_calibrator": ev["selected_probability_calibrator"],
            "calibrator_tune_log_loss": ev["calibrator_tune_log_loss"],
            "scenarios": {},
        }
        for name, scenario in ev["scenarios"].items():
            compact["scenarios"][name] = {
                "raw": scenario["raw_metrics"],
                "calibrated": scenario["selected_metrics"],
                "frozen_thresholds": scenario["frozen_thresholds"],
                "conformal": scenario["conformal"],
                "all_calibrator_test_metrics": scenario.get("all_calibrator_test_metrics"),
                "prediction_ms_per_row": scenario["prediction_ms_per_row"],
            }
        runs.append(compact)
    return {
        "protocol": result["protocol"],
        "config": result["config"],
        "data_manifest": result["data_manifest"],
        "environment": result["environment"],
        "aggregate": result["aggregate"],
        "runs": runs,
        "verification": verification,
        "paired_loss_intervals": paired_loss_intervals(arrays, result["config"]["training_seeds"]),
        "uncertainty_note": "Seed SD is optimization variability on one split. Paired-row bootstrap assumes independent test records and is conditional on the split/config, not external validation. Losses are seed-averaged per row; predictions are not ensembled.",
    }


def figures(result: dict, arrays: dict, output: Path) -> list[str]:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "figure.dpi": 130,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "figure.facecolor": "white",
        }
    )
    output.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(result["aggregate"])
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8))
    for model, color in COLORS.items():
        rows = data[data.model == model].set_index("scenario").loc[SCENARIOS]
        for ax, metric, title in [
            (axes[0, 0], "roc_auc_mean", "Ranking: AUROC"),
            (axes[0, 1], "log_loss_mean", "Log loss (lower is better)"),
            (axes[1, 0], "lac_coverage_mean", "Frozen LAC: empirical coverage"),
        ]:
            ax.plot(LABELS, rows[metric], marker="o", color=color, label=model)
            ax.set_title(title, loc="left", fontsize=11)
        errors = [
            np.mean(
                [
                    r["evaluation"]["scenarios"][s]["frozen_thresholds"]["0.9"]["accepted_error"]
                    for r in result["runs"]
                    if r["model"] == model
                ]
            )
            for s in SCENARIOS
        ]
        axes[1, 1].plot(LABELS, errors, marker="o", color=color, label=model)
    axes[1, 0].axhline(0.9, color="#A55542", ls="--", lw=1, label="90% nominal")
    axes[1, 0].set_ylim(0, 1.02)
    axes[0, 0].set_ylim(0.8, 1.01)
    axes[1, 1].set_title("Accepted error: tune-fitted 90% cutoff", loc="left", fontsize=11)
    for ax in axes.ravel():
        ax.legend(frameon=False, fontsize=8)
        ax.tick_params(axis="x", rotation=12)
    fig.suptitle("Survey reliability pilot | frozen models and calibration", fontsize=14)
    fig.text(
        0.01,
        0.015,
        "Three training seeds. Simulated missingness. Native CatBoost NaN vs TabM median imputation: pipeline comparison, not architecture causality.",
        fontsize=8,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(output / "reliability_overview.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    seed = result["config"]["training_seeds"][0]
    for scenario, title, ax in zip(SCENARIOS, LABELS, axes.ravel(), strict=True):
        for model, color in COLORS.items():
            entry = arrays[f"{model}_{seed}"]
            p, y = entry[scenario + "_selected"], entry["y_test"]
            order = np.argsort(-np.maximum(p, 1 - p), kind="stable")
            err = ((p >= 0.5) != y)[order]
            risk = np.cumsum(err) / np.arange(1, len(y) + 1)
            idx = np.linspace(max(0, int(0.05 * len(y))), len(y) - 1, 150).astype(int)
            ax.plot((idx + 1) / len(y), risk[idx], color=color, label=model)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Fraction automatically retained")
        ax.set_ylabel("Error among retained records")
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f"Confidence is not a shift detector | seed {seed} diagnostics", fontsize=14)
    fig.text(
        0.01,
        0.01,
        "Test-confidence sorting is diagnostic; these curves are not deployment policies or conditional guarantees.",
        fontsize=8,
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.96])
    fig.savefig(output / "risk_coverage.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for model, ax in zip(COLORS, axes, strict=True):
        entry = arrays[f"{model}_{seed}"]
        for method, color, label in [
            ("raw", "#8895A3", "Raw"),
            ("selected", COLORS[model], "Selected calibration"),
        ]:
            observed, predicted = calibration_curve(
                entry["y_test"], entry["clean_" + method], n_bins=10, strategy="quantile"
            )
            ax.plot(predicted, observed, marker="o", ms=4, color=color, label=label)
        ax.plot([0, 1], [0, 1], ls="--", color="#999999", lw=1)
        ax.set(xlabel="Mean predicted P(non-satisfied)", ylabel="Observed fraction", title=model)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f"Clean-test calibration | seed {seed} | equal-count plotting bins", fontsize=13)
    fig.tight_layout()
    fig.savefig(output / "calibration.png")
    plt.close(fig)
    return ["reliability_overview.png", "risk_coverage.png", "calibration.png"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("artifacts/reliability_pilot_v1"))
    parser.add_argument("--out", type=Path, default=Path("research/experience_reliability/results"))
    args = parser.parse_args()
    source = args.run / "summary.json"
    result = json.loads(source.read_text(encoding="utf-8"))
    arrays, verification = verify(result, args.run)
    args.out.mkdir(parents=True, exist_ok=True)
    public = compact_results(result, arrays, verification)
    public["raw_summary_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(args.out / "metrics.json", public)
    pd.DataFrame(result["aggregate"]).to_csv(args.out / "comparison.csv", index=False)
    figures(result, arrays, args.out)
    print(json.dumps(verification))
    print("Aggregate report written to", args.out)
    for model in COLORS:
        members = [r for r in result["runs"] if r["model"] == model]
        print(model, "fit_seconds_mean", np.mean([r["fit"]["fit_seconds"] for r in members]))
        for scenario in ("clean", "digital_ratings_outage"):
            values = [
                r["evaluation"]["scenarios"][scenario]["frozen_thresholds"]["0.9"] for r in members
            ]
            print(
                scenario,
                {
                    k: float(np.mean([v[k] for v in values]))
                    for k in ["accepted_fraction", "accepted_error", "review_fraction"]
                },
            )
    print(json.dumps(public["paired_loss_intervals"], indent=2))


if __name__ == "__main__":
    main()
