"""Verify annual SFO predictions against official source rows; export aggregate evidence."""

from __future__ import annotations

import argparse
import copy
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
from .sfo import audit_dataset
from .sfo_run import cluster_loss_intervals
from .sfo_sources import sha256

COLORS = {"logistic": "#7b8994", "catboost": "#183b56", "tabm": "#00877e"}


def _assert_close(actual, expected, name):
    if expected is None:
        if actual is not None:
            raise AssertionError(f"Expected null: {name}")
    elif actual is None or not np.isclose(actual, expected, rtol=1e-10, atol=1e-12):
        raise AssertionError(f"Mismatch: {name}: {actual} vs {expected}")


def verify_sfo(run_dir: Path, result: dict) -> tuple[dict, dict]:
    train, test, splits, audit = audit_dataset(Path(result["config"]["data_dir"]), result["config"])
    if audit != result["data_audit"]:
        raise AssertionError("Source audit differs from frozen result")
    expected_runs = {
        (m, s) for m in result["config"]["models"] for s in result["config"]["training_seeds"]
    }
    if {(r["model"], r["seed"]) for r in result["runs"]} != expected_runs or len(
        result["runs"]
    ) != len(expected_runs):
        raise AssertionError("Incomplete/duplicate model-seed results")
    arrays, checks = {}, 0
    with np.load(run_dir / "private_split_manifest.npz") as manifest:
        for name, ix in splits.items():
            np.testing.assert_array_equal(manifest[name], train.raw.iloc[ix].RESPNUM.to_numpy())
            checks += 1
        np.testing.assert_array_equal(manifest["test_2017_ids"], test.raw.RESPNUM.to_numpy())
        checks += 1
    for run in result["runs"]:
        key = f"{run['model']}_{run['seed']}"
        with np.load(run_dir / key / "predictions.npz") as a:
            arrays[key] = {name: a[name] for name in a.files}
        a = arrays[key]
        for name, expected in [
            ("y", test.y),
            ("groups", test.groups),
            ("weights", test.weights),
            ("respondent_ids", test.raw.RESPNUM.to_numpy()),
        ]:
            np.testing.assert_array_equal(a[name], expected)
            checks += 1
        e = run["evaluation"]
        y, p, w = a["y"], a["selected"], a["weights"]
        for mode in ["raw", "selected"]:
            prob = a[mode]
            if not np.isfinite(prob).all() or not ((prob >= 0) & (prob <= 1)).all():
                raise AssertionError("Invalid probabilities")
            independent = {
                "roc_auc": roc_auc_score(y, prob),
                "average_precision": average_precision_score(y, prob),
                "log_loss": log_loss(y, np.clip(prob, 1e-12, 1 - 1e-12)),
                "brier": brier_score_loss(y, prob),
                "accuracy_at_0_5": ((prob >= 0.5) == y).mean(),
            }
            for name, value in independent.items():
                _assert_close(e[mode + "_metrics"][name], value, key + "/" + mode + "/" + name)
                checks += 1
        for name, value in {
            "roc_auc": roc_auc_score(y, p, sample_weight=w),
            "log_loss": log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), sample_weight=w),
            "brier": brier_score_loss(y, p, sample_weight=w),
        }.items():
            _assert_close(e["weighted_selected_metrics"][name], value, key + "/weighted/" + name)
            checks += 1
        accepted = np.maximum(p, 1 - p) >= e["frozen"]["confidence_threshold"]
        np.testing.assert_array_equal(accepted, a["accepted"])
        wrong = (p >= 0.5) != y
        for name, value in {
            "coverage": accepted.mean(),
            "review_fraction": (~accepted).mean(),
            "accepted_error": wrong[accepted].mean() if accepted.any() else None,
            "accepted_errors_per_all": (wrong & accepted).mean(),
        }.items():
            _assert_close(e["decision"][name], value, key + "/decision/" + name)
            checks += 1
        for method in ["lac", "aps"]:

            def score(prob, score_method=method):
                if score_method == "lac":
                    return np.column_stack([prob, 1 - prob])
                return np.column_stack(
                    [np.where(prob < 0.5, 1 - prob, 1), np.where(prob > 0.5, prob, 1)]
                )

            cy, cp = a["y_conformal"], a["p_conformal"]
            np.testing.assert_array_equal(cy, train.y[splits["conformal_calibration"]])
            cal_score = score(cp)[np.arange(len(cy)), cy]
            rank = int(np.ceil((len(cy) + 1) * 0.9))
            quantile = np.sort(cal_score)[rank - 1] if rank <= len(cy) else np.inf
            _assert_close(
                e["frozen"]["conformal"][method]["quantile"],
                quantile,
                key + "/" + method + "/quantile",
            )
            sets = score(p) <= quantile
            np.testing.assert_array_equal(a["sets_" + method], sets)
            covered = sets[np.arange(len(y)), y]
            for name, value in {
                "coverage": covered.mean(),
                "mean_set_size": sets.sum(1).mean(),
                "singleton_rate": (sets.sum(1) == 1).mean(),
                "weighted_coverage": np.average(covered, weights=w),
            }.items():
                _assert_close(e["conformal"][method][name], value, key + "/" + method + "/" + name)
                checks += 1
            for c in [0, 1]:
                _assert_close(
                    e["conformal"][method]["per_class"][str(c)]["coverage"],
                    covered[y == c].mean(),
                    key + "/class",
                )
                checks += 1
            checks += 3
    # Aggregate rows must be derived from the verified per-seed results, not hand-edited.
    aggregate = result["aggregate"]
    if len(aggregate) != len(result["config"]["models"]) or {r["model"] for r in aggregate} != set(
        result["config"]["models"]
    ):
        raise AssertionError("Missing or duplicate aggregate rows")
    for row in aggregate:
        model = row["model"]
        runs = [r for r in result["runs"] if r["model"] == model]
        _assert_close(row["n_seeds"], len(runs), model + "/n_seeds")
        checks += 1
        for metric in [
            "roc_auc",
            "average_precision",
            "log_loss",
            "brier",
            "ece_15",
            "accuracy_at_0_5",
        ]:
            values = [r["evaluation"]["selected_metrics"][metric] for r in runs]
            for suffix, expected in [
                ("_mean", np.mean(values)),
                ("_seed_std", np.std(values, ddof=1)),
            ]:
                _assert_close(
                    row[metric + suffix], expected, model + "/aggregate/" + metric + suffix
                )
                checks += 1
        for metric in ["roc_auc", "log_loss", "brier"]:
            expected = np.mean([r["evaluation"]["weighted_selected_metrics"][metric] for r in runs])
            _assert_close(row["weighted_" + metric + "_mean"], expected, model + "/weighted_mean")
            checks += 1
        for metric in ["coverage", "accepted_error"]:
            expected = np.mean([r["evaluation"]["decision"][metric] for r in runs])
            _assert_close(row[metric + "_mean"], expected, model + "/decision_mean")
            checks += 1
        _assert_close(
            row["lac_coverage_mean"],
            np.mean([r["evaluation"]["conformal"]["lac"]["coverage"] for r in runs]),
            model + "/lac_mean",
        )
        checks += 1
        probabilities = np.stack(
            [arrays[f"{model}_{seed}"]["selected"] for seed in result["config"]["training_seeds"]]
        )
        regenerated = cluster_loss_intervals(
            test.y,
            probabilities,
            test.groups,
            test.weights,
            iterations=result["config"]["cluster_bootstrap_resamples"],
        )
        for metric, values in regenerated.items():
            reported = row["cluster_intervals"][metric]
            _assert_close(reported["mean"], values["mean"], model + "/bootstrap_mean")
            np.testing.assert_allclose(reported["ci95"], values["ci95"], rtol=1e-12, atol=1e-12)
            _assert_close(reported["clusters"], values["clusters"], model + "/bootstrap_clusters")
            checks += 3
    return arrays, {
        "passed": True,
        "scalar_and_identity_checks": checks,
        "scope": "Reloaded official source hashes, row IDs, RUNID partitions, weights, predictions, metrics, decision masks, conformal quantiles, per-class coverage and aggregate arithmetic; regenerated cluster intervals.",
        "limitations": "Internal consistency only; not a claim of source-independent respondents or future-year guarantees.",
    }


def build_report(run_dir: Path, out: Path):
    source = run_dir / "summary.json"
    result = json.loads(source.read_text(encoding="utf-8"))
    arrays, verification = verify_sfo(run_dir, result)
    public = copy.deepcopy(result)
    public["verification"] = verification
    public["raw_summary_sha256"] = sha256(source)
    # Names in the public SFO report refer to the actual low-rating target, never airline dissatisfaction.
    for r in public["runs"]:
        dec = r["evaluation"]["decision"]
        for old, new in [
            ("missed_non_satisfied_accepted_count", "missed_low_rating_accepted_count"),
            ("missed_non_satisfied_fraction_all", "missed_low_rating_fraction_all"),
        ]:
            dec[new] = dec.pop(old)
    public["notes"] = [
        "Airport overall rating task. Q7ALL<=3 is a research threshold, not an official dissatisfaction category.",
        "Each seed uses the same2016 partition and2017 annual test; logistic regression is deterministic and its repeated seed runs are identical.",
        "Weights are used for secondary evaluation, not training. Codebook does not provide a complete survey-design variance specification.",
        "90% marginal coverage cannot imply90% coverage for the low-rating class. APS variant may be wholly uninformative.",
        "Tuning log_loss uses sklearn endpoint clipping; displayed reporting NLL clips p to1e-12. Chosen calibrators in this run are identity/temperature, not isotonic.",
        "Only two old annual surveys, not prospective business performance; no intervention, causality or universal model ranking.",
    ]
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", public)
    table = []
    for row in result["aggregate"]:
        name = row["model"]
        rr = [r for r in result["runs"] if r["model"] == name]
        flat = {k: v for k, v in row.items() if k != "cluster_intervals"}
        flat["lac_low_rating_coverage_mean"] = float(
            np.mean([r["evaluation"]["conformal"]["lac"]["per_class"]["1"]["coverage"] for r in rr])
        )
        flat["lac_high_rating_coverage_mean"] = float(
            np.mean([r["evaluation"]["conformal"]["lac"]["per_class"]["0"]["coverage"] for r in rr])
        )
        flat["aps_mean_set_size"] = float(
            np.mean([r["evaluation"]["conformal"]["aps"]["mean_set_size"] for r in rr])
        )
        for k, v in row["cluster_intervals"].items():
            flat[k + "_cluster_low"], flat[k + "_cluster_high"] = v["ci95"]
        table.append(flat)
    pd.DataFrame(table).to_csv(out / "comparison.csv", index=False)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.dpi": 170,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    names = [r["model"] for r in table]
    axes[0].bar(names, [r["roc_auc_mean"] for r in table], color=[COLORS[n] for n in names])
    axes[0].set_ylim(0, 1)
    axes[0].set_title("2016 train / 2017 test: AUROC", loc="left")
    for i, r in enumerate(table):
        axes[0].text(i, r["roc_auc_mean"] + 0.015, f"{r['roc_auc_mean']:.3f}", ha="center")
    for i, r in enumerate(table):
        ci = next(a for a in result["aggregate"] if a["model"] == r["model"])["cluster_intervals"][
            "log_loss"
        ]["ci95"]
        axes[1].errorbar(
            r["log_loss_mean"],
            i,
            xerr=[[r["log_loss_mean"] - ci[0]], [ci[1] - r["log_loss_mean"]]],
            fmt="o",
            color=COLORS[r["model"]],
            capsize=3,
        )
    axes[1].set_yticks(range(len(names)), names)
    axes[1].set_title("NLL and RUNID bootstrap interval", loc="left")
    xs = np.arange(len(names))
    axes[2].bar(
        xs - 0.2,
        [r["lac_coverage_mean"] for r in table],
        0.4,
        label="All respondents",
        color="#183b56",
    )
    axes[2].bar(
        xs + 0.2,
        [r["lac_low_rating_coverage_mean"] for r in table],
        0.4,
        label="Low overall rating",
        color="#b87b22",
    )
    axes[2].axhline(0.9, ls="--", lw=1, color="#777777")
    axes[2].set_ylim(0, 1)
    axes[2].set_xticks(xs, names)
    axes[2].set_title("LAC: marginal vs low-rating coverage", loc="left")
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle("Official SFO survey transfer | a separate airport-experience task", fontsize=14)
    fig.text(
        0.01,
        0.01,
        "Three seeds on one annual holdout; no subgroup/future-year coverage guarantee. Logistic repetitions are identical.",
        fontsize=8,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(out / "sfo_transfer.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name in names:
        a = arrays[f"{name}_42"]
        obs, pred = calibration_curve(a["y"], a["selected"], n_bins=10, strategy="quantile")
        ax.plot(pred, obs, marker="o", ms=4, color=COLORS[name], label=name)
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#888888")
    ax.set(
        xlabel="Predicted P(low overall rating)",
        ylabel="Observed fraction",
        title="2017 calibration | seed42 | quantile bins",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "calibration.png")
    plt.close(fig)
    print(json.dumps({"verification": verification, "comparison": table}, indent=2))
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("artifacts/sfo_transfer_v1"))
    parser.add_argument("--out", type=Path, default=Path("research/sfo_transfer/results"))
    args = parser.parse_args()
    build_report(args.run, args.out)


if __name__ == "__main__":
    main()
