"""Verify controlled-v2 artifacts and export aggregate-only, offline evidence.

No training, raw-source access, prediction ensembling, or default winner.
"""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import hashlib
import json
import re
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .reliability import probability_metrics
from .report import verify

ARMS = ("catboost_plain", "catboost_augmented", "tabm_plain", "tabm_augmented")
SCENARIOS = ("clean", "missing_10pct", "missing_30pct", "digital_ratings_outage")
SCENARIO_LABELS = (
    "Original inputs",
    "10% ratings removed",
    "30% ratings removed",
    "Digital outage",
)
POLICIES = ("force_all", "confidence_only", "quality_only", "quality_and_confidence", "review_all")
REVIEW_COSTS = (0.01, 0.05, 0.2, 0.5)
COLORS = ("#17354d", "#547891", "#008477", "#65a89c")
POLICY_FIELDS = (
    "n",
    "accepted_count",
    "coverage",
    "review_fraction",
    "accepted_error",
    "accepted_errors_per_all",
    "missed_non_satisfied_accepted_count",
    "false_positive_accepted_count",
    "missed_non_satisfied_fraction_all",
    "random_at_matched_coverage_expected_error",
    "cost_per_record",
    "random_at_matched_coverage_expected_cost",
)
UNCERTAINTY_NOTE = (
    "Means and sample SD describe training-seed variability on one fixed split, not independent "
    "datasets. SD is null with fewer than two defined seeds; nulls are never zero-filled. "
    "Means use defined values only; every metric includes n_defined. Paired bootstrap resamples "
    "the same test-row positions after averaging each seed's per-record losses, not predictions. "
    "Intervals assume independent records and are conditional on this split/config; they do not "
    "establish external validity or account for all training uncertainty."
)
LIMITATIONS = (
    "Same-source follow-up: no arm or policy is designated the winner. Inspect every scenario, review burden, and cost.",
    "The holdout is new to the pilot, not external, temporal, or cross-airline validation. The same source had historical legacy-teacher label exposure; that teacher is not loaded.",
    "Survey collection provenance and data license remain unresolved. Repository code licensing does not grant rights to the underlying data; no raw records are redistributed here.",
    "Missingness is simulated. Shared train-only imputation and indicators control an important confound, but category handling and optimization remain model-specific.",
    "A completeness gate is a hand-written input rule, not an OOD detector or risk guarantee. Digital outage causes 100% review under quality-gated policies, not restored automatic service.",
    "Cost = accepted errors / total + c * review fraction. Automatic error costs 1 and review is assumed perfect. Costs are hypothetical unitless sensitivity analyses, not measured savings, staffing, currency, or prospective business benefits.",
    "Matched-count confidence sorting uses test confidences (stable ties by row position), not test labels, but is retrospective, not a deployable frozen threshold.",
    "Subgroups are source-reported only: decisions.npz has no group memberships. The raw-input quality rule cannot be independently reconstructed from saved masks. No subgroup fairness or conditional-risk guarantee follows.",
    "Pairing checks identical labels and lengths across arms/seeds and assumes the runner's common row order. Per-run row identifiers are not saved, so identical labels alone cannot prove record identity. Near-duplicates and hidden dependencies may remain.",
    "If the overall survey answer is known, read it instead of predicting it. No deployment or intervention outcome has been evaluated.",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_script(value: object) -> str:
    """Protect HTML script boundaries as well as JSON string boundaries."""
    text = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return text.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def _validate_pair(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y, p = np.asarray(y), np.asarray(p)
    if y.ndim != 1 or not y.size or np.iscomplexobj(y) or not np.isin(y, (0, 1)).all():
        raise ValueError("Labels must be nonempty, one-dimensional, and binary")
    if p.ndim != 1 or p.shape != y.shape or np.iscomplexobj(p):
        raise ValueError("Probabilities must be one-dimensional and match labels")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    return y, p.astype(float, copy=False)


def _recompute_policy(y: np.ndarray, p: np.ndarray, accepted: np.ndarray) -> dict:
    """Independent arithmetic, deliberately not quality.policy_metrics."""
    y, p = _validate_pair(y, p)
    accepted = np.asarray(accepted)
    if accepted.ndim != 1 or accepted.shape != y.shape or accepted.dtype.kind != "b":
        raise ValueError("Acceptance must be a boolean vector matching labels")
    n, k = len(y), int(np.count_nonzero(accepted))
    wrong = (p >= 0.5) != y
    errors = int(np.count_nonzero(wrong & accepted))
    missed = int(np.count_nonzero(accepted & (y == 1) & (p < 0.5)))
    false_positive = int(np.count_nonzero(accepted & (y == 0) & (p >= 0.5)))
    coverage, review = k / n, (n - k) / n
    full_error = float(np.count_nonzero(wrong) / n)
    return {
        "n": n,
        "accepted_count": k,
        "review_count": n - k,
        "accepted_errors": errors,
        "coverage": coverage,
        "review_fraction": review,
        "accepted_error": errors / k if k else None,
        "accepted_errors_per_all": errors / n,
        "accepted_errors_per_1000": 1000 * errors / n,
        "reviews_per_1000": 1000 * review,
        "missed_non_satisfied_accepted_count": missed,
        "false_positive_accepted_count": false_positive,
        "missed_non_satisfied_fraction_all": missed / n,
        "cost_per_record": {str(c): errors / n + c * review for c in REVIEW_COSTS},
        "random_at_matched_coverage_expected_error": full_error,
        "random_at_matched_coverage_expected_cost": {
            str(c): coverage * full_error + c * review for c in REVIEW_COSTS
        },
    }


def _compare(actual: dict, expected: dict, location: str) -> int:
    checks = 0
    for field, value in expected.items():
        name = f"{location}/{field}"
        if field not in actual:
            raise AssertionError(f"Missing reported field: {name}")
        reported = actual[field]
        if isinstance(value, dict):
            if not isinstance(reported, dict):
                raise AssertionError(f"Expected object: {name}")
            checks += _compare(reported, value, name)
            continue
        if value is None:
            valid = reported is None
        elif isinstance(value, bool):
            valid = reported is value
        else:
            valid = (
                reported is not None
                and not isinstance(reported, bool)
                and isinstance(reported, (int, float))
                and np.isfinite(reported)
                and np.isclose(reported, value, rtol=1e-10, atol=1e-12)
            )
        if not valid:
            raise AssertionError(f"Metric mismatch: {name}: {reported!r} != {value!r}")
        checks += 1
    return checks


def _validate_runs(result: dict) -> list[int]:
    seeds = result["config"]["training_seeds"]
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("training_seeds must contain unique integers")
    if set(result["config"]["arms"]) != set(ARMS):
        raise ValueError("Expected the four controlled model arms")
    seen = set()
    for run in result["runs"]:
        key = (run["arm"], run["seed"])
        if key in seen:
            raise ValueError(f"Duplicate arm/seed: {key}")
        seen.add(key)
        if run["arm"] not in ARMS or run["model"] != run["arm"].split("_")[0]:
            raise ValueError(f"Invalid arm/model: {key}")
        for section in ("evaluation", "decisions"):
            if set(run[section]["scenarios"]) != set(SCENARIOS):
                raise ValueError(f"Expected four {section} scenarios: {key}")
    if seen != {(arm, seed) for arm in ARMS for seed in seeds}:
        raise ValueError("Missing or unexpected arm/seed runs; do not report a partial experiment")
    if set(result["config"]["gate"]["review_costs"]) != set(REVIEW_COSTS):
        raise ValueError("Expected review costs 0.01, 0.05, 0.2, 0.5")
    return seeds


def _flatten_metrics(values: dict) -> dict:
    flat = {}
    for field, value in values.items():
        if isinstance(value, dict):
            flat.update({f"{field}_c{cost}": amount for cost, amount in value.items()})
        elif not isinstance(value, (str, bool)):
            flat[field] = value
    return flat


def _aggregate(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    """Seed means and sample SD; preserve undefined metrics and their denominators."""
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in keys), []).append(row)
    output = []
    for group, members in grouped.items():
        entry = dict(zip(keys, group, strict=True))
        entry["n_seeds"] = len(members)
        for field in (k for k in members[0] if k not in (*keys, "seed")):
            values = [row[field] for row in members if row[field] is not None]
            if any(not np.isfinite(v) for v in values):
                raise ValueError(f"Nonfinite metric: {field}")
            entry[field + "_mean"] = float(np.mean(values)) if values else None
            entry[field + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            entry[field + "_n_defined"] = len(values)
        output.append(entry)
    return output


def _verified_tables(result: dict, arrays: dict, run_dir: Path) -> tuple[dict, dict]:
    performance, policies, costs, matched, groups = [], [], [], [], []
    reference_y = None
    quality_by_scenario = {}
    checks = mask_checks = metric_checks = 0
    for run in result["runs"]:
        arm, seed = run["arm"], run["seed"]
        key = f"{arm}_{seed}"
        pred, decisions = arrays[key], run["decisions"]
        y = pred["y_test"]
        if reference_y is None:
            reference_y = y
        np.testing.assert_array_equal(reference_y, y, err_msg="Test label/order mismatch")
        with np.load(run_dir / key / "decisions.npz", allow_pickle=False) as archive:
            masks = {name: archive[name] for name in archive.files}
        np.testing.assert_array_equal(y, masks["y"], err_msg=f"Decision labels: {key}")
        nominal = result["config"]["gate"]["nominal_confidence_coverage"]
        threshold = run["evaluation"]["confidence_cutoffs"][str(nominal)]
        checks += _compare(
            decisions,
            {
                "threshold": threshold,
                "nominal_tune_acceptance": nominal,
                "max_missing_ratings": result["config"]["gate"]["max_missing_ratings"],
            },
            key,
        )
        for scenario in SCENARIOS:
            ident = {"arm": arm, "model": run["model"], "seed": seed, "scenario": scenario}
            p = pred[scenario + "_selected"]
            _validate_pair(y, p)
            perf = {**ident, "n": len(y)}
            for kind in ("selected", "raw"):
                probability = pred[scenario + "_" + kind]
                _validate_pair(y, probability)
                computed = probability_metrics(y, probability)
                metric_checks += _compare(
                    run["evaluation"]["scenarios"][scenario][kind + "_metrics"],
                    computed,
                    f"{key}/{scenario}/{kind}",
                )
                perf.update(
                    {("" if kind == "selected" else "raw_") + k: v for k, v in computed.items()}
                )
            perf["prediction_ms_per_row"] = run["evaluation"]["scenarios"][scenario].get(
                "prediction_ms_per_row"
            )
            performance.append(perf)
            scored = {}
            item = decisions["scenarios"][scenario]
            if set(item["policies"]) != set(POLICIES):
                raise ValueError(f"Expected five policies: {key}/{scenario}")
            for policy in POLICIES:
                values = _recompute_policy(y, p, masks[scenario + "__" + policy])
                scored[policy] = values
                checks += _compare(
                    item["policies"][policy],
                    {k: values[k] for k in POLICY_FIELDS},
                    f"{key}/{scenario}/{policy}",
                )
                policies.append(
                    {
                        **ident,
                        "policy": policy,
                        **{k: v for k, v in values.items() if not isinstance(v, dict)},
                    }
                )
                for cost in REVIEW_COSTS:
                    costs.append(
                        {
                            **ident,
                            "policy": policy,
                            "review_cost": cost,
                            "cost_per_record": values["cost_per_record"][str(cost)],
                            "random_at_matched_coverage_expected_cost": values[
                                "random_at_matched_coverage_expected_cost"
                            ][str(cost)],
                        }
                    )
            scenario_masks = {policy: masks[scenario + "__" + policy] for policy in POLICIES}
            for policy, expected in (
                ("force_all", np.ones(len(y), dtype=bool)),
                ("review_all", np.zeros(len(y), dtype=bool)),
                ("confidence_only", np.maximum(p, 1 - p) >= threshold),
                (
                    "quality_and_confidence",
                    scenario_masks["quality_only"] & scenario_masks["confidence_only"],
                ),
            ):
                np.testing.assert_array_equal(
                    scenario_masks[policy],
                    expected,
                    err_msg=f"Policy mask: {key}/{scenario}/{policy}",
                )
                mask_checks += 1
            quality = scenario_masks["quality_only"]
            if scenario in quality_by_scenario:
                np.testing.assert_array_equal(
                    quality,
                    quality_by_scenario[scenario],
                    err_msg="Quality mask differs across arms/seeds",
                )
                mask_checks += 1
            else:
                quality_by_scenario[scenario] = quality
            if scenario == "digital_ratings_outage":
                if quality.any():
                    raise AssertionError(
                        "Digital outage must cause 100% review under the quality gate"
                    )
                mask_checks += 1
            joint = scored["quality_and_confidence"]
            k = joint["accepted_count"]
            order = np.argsort(-np.maximum(p, 1 - p), kind="stable")
            selected = np.zeros(len(y), dtype=bool)
            selected[order[:k]] = True
            diagnostic = _recompute_policy(y, p, selected)
            checks += _compare(
                item["matched_confidence_diagnostic"],
                {
                    **{field: diagnostic[field] for field in POLICY_FIELDS},
                    "diagnostic_only": True,
                },
                f"{key}/{scenario}/matched_confidence_diagnostic",
            )
            row = {
                **ident,
                "n": len(y),
                "accepted_count": k,
                "coverage": joint["coverage"],
                "review_fraction": joint["review_fraction"],
            }
            for field in ("accepted_error", "accepted_errors", "accepted_errors_per_1000"):
                row["joint_" + field] = joint[field]
                row["matched_" + field] = diagnostic[field]
                row["joint_minus_matched_" + field] = (
                    joint[field] - diagnostic[field] if joint[field] is not None else None
                )
            # Full-error reference is not a conditional error for an empty subset.
            row["random_expected_accepted_error"] = (
                joint["random_at_matched_coverage_expected_error"] if k else None
            )
            row["random_expected_errors_per_1000"] = (
                1000 * joint["coverage"] * joint["random_at_matched_coverage_expected_error"]
            )
            for cost in REVIEW_COSTS:
                row[f"joint_cost_c{cost}"] = joint["cost_per_record"][str(cost)]
                row[f"matched_cost_c{cost}"] = diagnostic["cost_per_record"][str(cost)]
                row[f"random_expected_cost_c{cost}"] = joint[
                    "random_at_matched_coverage_expected_cost"
                ][str(cost)]
            matched.append(row)
            for field, members in item.get("group_decisions", {}).items():
                for value, summary in members.items():
                    groups.append(
                        {
                            **ident,
                            "group_field": field,
                            "group_value": value,
                            **_flatten_metrics(summary),
                        }
                    )
    tables = {
        "performance": _aggregate(performance, ("arm", "model", "scenario")),
        "policies": _aggregate(policies, ("arm", "model", "scenario", "policy")),
        "costs": _aggregate(costs, ("arm", "model", "scenario", "policy", "review_cost")),
        "matched": _aggregate(matched, ("arm", "model", "scenario")),
        "groups_source_reported": _aggregate(
            groups, ("arm", "model", "scenario", "group_field", "group_value")
        ),
    }
    for row in tables["matched"]:
        row["diagnostic_only"] = True
    return tables, {
        "passed": True,
        "decision_scalar_checks": checks,
        "mask_consistency_checks": mask_checks,
        "raw_and_selected_metric_checks": metric_checks,
        "decision_source": "Independent count/error/review/cost arithmetic from saved masks and predictions; matched ranking independently rebuilt.",
        "unverified": [
            "Raw-input quality-mask reconstruction",
            "Subgroup memberships and metrics",
            "Per-run record identity beyond label/order consistency",
            "Prospective costs or business outcomes",
        ],
    }


def paired_loss_intervals(arrays: dict, seeds: list[int], iterations: int = 500) -> list[dict]:
    """Augmented minus plain; seed-average losses, then paired test-row bootstrap."""
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if not seeds:
        raise ValueError("At least one training seed is required")
    rng = np.random.default_rng(20261206)
    output = []
    reference_y = arrays[f"catboost_plain_{seeds[0]}"]["y_test"]
    for model in ("catboost", "tabm"):
        for scenario in SCENARIOS:
            losses = {}
            for mode in ("plain", "augmented"):
                nll, brier = [], []
                for seed in seeds:
                    entry = arrays[f"{model}_{mode}_{seed}"]
                    y, p = _validate_pair(entry["y_test"], entry[scenario + "_selected"])
                    np.testing.assert_array_equal(
                        reference_y, y, err_msg="Paired loss label/order mismatch"
                    )
                    clipped = np.clip(p, 1e-12, 1 - 1e-12)
                    nll.append(-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)))
                    brier.append((p - y) ** 2)
                losses[mode] = np.stack([np.mean(nll, axis=0), np.mean(brier, axis=0)])
            delta = losses["augmented"] - losses["plain"]
            bootstrap = np.empty((iterations, 2))
            for index in range(iterations):
                selected = rng.integers(0, len(reference_y), len(reference_y))
                bootstrap[index] = delta[:, selected].mean(axis=1)
            for index, metric in enumerate(("nll", "brier")):
                low, high = np.quantile(bootstrap[:, index], [0.025, 0.975])
                output.append(
                    {
                        "model": model,
                        "scenario": scenario,
                        "metric": metric,
                        "augmented_minus_plain": float(delta[index].mean()),
                        "paired_row_bootstrap_95pct_low": float(low),
                        "paired_row_bootstrap_95pct_high": float(high),
                        "resamples": iterations,
                        "n_seeds": len(seeds),
                        "n_test": len(reference_y),
                    }
                )
    return output


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "NA" if v is None else v for k, v in row.items()})


def _figures(tables: dict, output: Path) -> list[str]:
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": "#17354d",
        "axes.grid": True,
        "grid.alpha": 0.15,
        "savefig.dpi": 150,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.3))
        for arm, color in zip(ARMS, COLORS, strict=True):
            rows = {r["scenario"]: r for r in tables["performance"] if r["arm"] == arm}
            for ax, metric, title in zip(
                axes,
                ("log_loss", "roc_auc"),
                ("NLL · lower is better", "AUROC · higher is better"),
                strict=True,
            ):
                mean = [rows[s][metric + "_mean"] for s in SCENARIOS]
                std = [rows[s][metric + "_std"] for s in SCENARIOS]
                ax.plot(
                    range(4),
                    mean,
                    marker="o",
                    color=color,
                    ls="--" if arm.endswith("plain") else "-",
                    label=arm.replace("_", " · "),
                )
                defined = [i for i, value in enumerate(std) if value is not None]
                if defined:
                    ax.errorbar(
                        defined,
                        [mean[i] for i in defined],
                        yerr=[std[i] for i in defined],
                        fmt="none",
                        color=color,
                        capsize=3,
                    )
                ax.set_title(title, loc="left", pad=15)
                ax.set_xticks(range(4), SCENARIO_LABELS, rotation=12, ha="right")
        axes[0].set_ylim(bottom=0)
        axes[1].set_ylim(0, 1.025)
        fig.suptitle(
            "Passenger Experience Reliability | controlled performance",
            fontsize=15,
            x=0.04,
            ha="left",
        )
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=4,
            frameon=False,
            bbox_to_anchor=(0.5, 0.09),
            fontsize=9,
        )
        fig.text(
            0.04,
            0.018,
            "Same-source follow-up · simulated missingness · no default winner. Selected calibration; seed means.\nBars: sample SD with ≥2 seeds; otherwise undefined. Review costs elsewhere assume perfect review.",
            fontsize=9,
        )
        fig.tight_layout(rect=(0.02, 0.21, 0.99, 0.92))
        fig.savefig(output / "controlled_performance.png")
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(13.2, 9))
        markers = dict(zip(POLICIES, ("o", "^", "s", "D", "X"), strict=True))
        for scenario, label, ax in zip(SCENARIOS, SCENARIO_LABELS, axes.ravel(), strict=True):
            for arm, color in zip(ARMS, COLORS, strict=True):
                for row in tables["policies"]:
                    if row["arm"] != arm or row["scenario"] != scenario:
                        continue
                    x, y = row["review_fraction_mean"], row["accepted_errors_per_1000_mean"]
                    if x is None or y is None:
                        continue
                    policy = row["policy"]
                    ax.scatter(
                        100 * x,
                        y,
                        marker=markers[policy],
                        s=65,
                        color="#bb821e" if policy == "review_all" else color,
                        alpha=0.85,
                        edgecolors="white",
                        linewidths=0.5,
                    )
            ax.set(
                title=label,
                xlabel="Actual review fraction (%)",
                ylabel="Accepted errors / total × 1,000",
                xlim=(-3, 105),
            )
            ax.set_ylim(bottom=-2)
            ax.annotate(
                "100% review\nconditional accepted error: NA",
                xy=(100, 0),
                xytext=(0.96, 0.82),
                textcoords="axes fraction",
                ha="right",
                fontsize=8,
                color="#94610d",
                arrowprops={"arrowstyle": "-", "color": "#bb821e"},
            )
        arm_legend = [
            Line2D([], [], color=c, marker="o", ls="", label=a.replace("_", " · "))
            for a, c in zip(ARMS, COLORS, strict=True)
        ]
        policy_legend = [
            Line2D(
                [],
                [],
                color="#bb821e" if p == "review_all" else "#52616c",
                marker=m,
                ls="",
                label=p.replace("_", " "),
            )
            for p, m in markers.items()
        ]
        fig.legend(
            handles=arm_legend,
            loc="lower center",
            ncol=4,
            frameon=False,
            bbox_to_anchor=(0.5, 0.115),
            fontsize=9,
        )
        fig.legend(
            handles=policy_legend,
            loc="lower center",
            ncol=5,
            frameon=False,
            bbox_to_anchor=(0.5, 0.08),
            fontsize=9,
        )
        fig.suptitle(
            "Decision trade-offs | errors AND review burden", fontsize=15, x=0.04, ha="left"
        )
        fig.text(
            0.04,
            0.025,
            "Same-source follow-up · simulated missingness · seed means; points may overlap. No default winner.\nZero errors / total at 100% review is not zero conditional error or restored service.\nQuality-gated digital outage and review-all review every record. Costs assume perfect review; outcomes are not measured.",
            fontsize=9,
        )
        fig.tight_layout(rect=(0.02, 0.18, 0.99, 0.94))
        fig.savefig(output / "decision_tradeoffs.png")
        plt.close(fig)
    return ["controlled_performance.png", "decision_tradeoffs.png"]


def _display(value: object) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=True, allow_nan=False)
    return str(value)


def _html_table(rows: list[dict], title: str) -> str:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    header = "".join(f'<th scope="col">{escape(k)}</th>' for k in fields)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(_display(row.get(k)))}</td>" for k in fields) + "</tr>"
        for row in rows
    )
    return (
        f"<details><summary>{escape(title)} <span>{len(rows)} rows · {len(fields)} columns</span></summary>"
        f'<div class="table-scroll" tabindex="0"><table><caption>{escape(title)} — all columns; NA means undefined.</caption><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div></details>'
    )


def _evidence_html(report: dict, images: dict[str, str]) -> str:
    tables = report["tables"]
    table_html = "".join(
        _html_table(tables[name], title)
        for name, title in (
            ("performance", "Model performance"),
            ("policies", "Automatic decisions and review"),
            ("costs", "Hypothetical cost sensitivity"),
            ("matched", "Same-count diagnostic — not a deployment policy"),
            ("groups_source_reported", "Subgroups — source-reported, NOT independently verified"),
        )
    )
    table_html += _html_table(
        report["paired_loss_intervals"], "Paired loss intervals — augmented minus plain"
    )
    table_html += _html_table(report["runs"], "Training and frozen selection metadata")
    limitations = "".join(f"<li>{escape(note)}</li>" for note in report["limitations"])

    def options(values):
        return "".join(
            f'<option value="{escape(v, quote=True)}">{escape(v.replace("_", " "))}</option>'
            for v in values
        )

    provenance = {
        k: report[k]
        for k in (
            "protocol",
            "config",
            "source_hashes",
            "data_manifest",
            "environment",
            "verification",
        )
    }
    substitutions = {
        "@@SCENARIOS@@": options(SCENARIOS),
        "@@ARMS@@": options(ARMS),
        "@@POLICIES@@": options(POLICIES),
        "@@DATA@@": _json_script(
            {"policies": tables["policies"], "costs": tables["costs"], "matched": tables["matched"]}
        ),
        "@@TABLES@@": table_html,
        "@@LIMITATIONS@@": limitations,
        "@@UNCERTAINTY@@": escape(UNCERTAINTY_NOTE),
        "@@PROVENANCE@@": escape(
            json.dumps(provenance, indent=2, ensure_ascii=True, allow_nan=False)
        ),
        "@@NTEST@@": str(report["study"]["test_rows"]),
        "@@NSEEDS@@": str(report["study"]["training_seed_count"]),
        "@@CHECKS@@": str(
            report["verification"]["metric_and_quantile_checks"]
            + report["verification"]["decision_scalar_checks"]
            + report["verification"]["raw_and_selected_metric_checks"]
        ),
        "@@PERFORMANCE_IMAGE@@": images["controlled_performance.png"],
        "@@DECISION_IMAGE@@": images["decision_tradeoffs.png"],
    }
    return re.sub(r"@@[A-Z_]+@@", lambda match: substitutions[match.group()], _HTML_TEMPLATE)


# HTML is inline, dependency-free, and receives only escaped text or script-safe JSON.
_HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>Passenger Experience Reliability</title><style>
:root{--navy:#17354d;--teal:#008477;--amber:#b77918;--ink:#253d4d;--muted:#5b6f7c;--line:#dbe6e8;--paper:#f5f8f8}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.6 system-ui,-apple-system,Segoe UI,sans-serif}
header{background:var(--navy);color:white;padding:52px max(24px,calc((100vw - 1200px)/2)) 42px;border-bottom:5px solid var(--teal)}
.eyebrow{font-size:12px;letter-spacing:.16em;text-transform:uppercase;font-weight:700;color:#9cdbd1}h1{font-size:clamp(30px,4vw,50px);letter-spacing:-.04em;line-height:1.1;max-width:900px;margin:14px 0 18px}header p{max-width:850px;color:#d5e3e9}.tags{display:flex;gap:10px;flex-wrap:wrap}.tag{font-size:12px;border:1px solid #537080;border-radius:20px;padding:4px 12px}.amber{color:#ffdc9a;border-color:#ad8749}
main{max-width:1248px;margin:auto;padding:32px 24px 48px}h2{font-size:24px;letter-spacing:-.02em;margin:0 0 10px}h3{font-size:16px}p{margin:8px 0 14px}.muted{color:var(--muted)}.panel{background:white;border:1px solid var(--line);border-radius:14px;padding:28px;margin-bottom:26px;box-shadow:0 4px 20px #17354d05}.section-label{color:var(--teal);font-size:12px;font-weight:750;letter-spacing:.13em;text-transform:uppercase}.intro{display:grid;grid-template-columns:2fr 1fr;gap:28px}.facts{border-left:3px solid var(--teal);padding-left:20px;align-self:center}.facts strong{color:var(--navy)}
.filters{display:grid;grid-template-columns:1.2fr 1.3fr 1.4fr .85fr;gap:14px;margin:22px 0}label{font-size:12px;color:var(--muted);font-weight:650;display:block}select{width:100%;margin-top:6px;padding:11px 8px;border:1px solid #b9cbd0;border-radius:7px;color:var(--navy);background:white;font:inherit;font-size:14px}select:focus-visible,summary:focus-visible{outline:3px solid #56bfb2;outline-offset:3px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.card{background:#f3f8f7;border:1px solid #deebe7;border-radius:10px;padding:18px}.card:last-child{background:#fcf7ed;border-color:#f2e4c8}.card .label{font-size:12px;font-weight:650;color:var(--muted)}.value{font-size:30px;font-weight:750;color:var(--navy);line-height:1.4;letter-spacing:-.03em}.unit{font-size:11px;color:var(--muted)}.notice{margin-top:18px;padding:14px 18px;background:#fdf8ed;border-left:3px solid var(--amber);font-size:13px}.detail{font-size:13px;color:var(--muted);min-height:26px}.splitbar{height:9px;display:flex;background:#e8eff1;border-radius:8px;overflow:hidden;margin:20px 0 8px}.acceptbar{background:var(--teal);width:0}.reviewbar{background:#d3a452;width:0}.fine{font-size:12px;color:var(--muted)}
figure{margin:20px 0 8px}figure img{display:block;width:100%;height:auto;border-radius:8px;border:1px solid #ecf0f1}figcaption{font-size:12px;color:var(--muted);margin-top:10px}.table-scroll{overflow:auto;max-height:490px;border-top:1px solid var(--line)}table{border-collapse:collapse;font-size:12px;width:100%;font-variant-numeric:tabular-nums}caption{text-align:left;padding:12px;color:var(--muted)}th,td{padding:9px 12px;text-align:left;border-bottom:1px solid #e6edee;white-space:nowrap}th{background:#edf4f4;color:var(--navy);position:sticky;top:0}tr:nth-child(even){background:#fafcfc}details{border:1px solid var(--line);border-radius:8px;margin:12px 0;overflow:hidden}summary{cursor:pointer;padding:14px 16px;font-size:14px;font-weight:650}summary span{color:var(--muted);font-size:11px;margin-left:10px;font-weight:400}pre{overflow:auto;max-height:500px;padding:18px;background:#f5f8f9;font:12px/1.6 ui-monospace,Consolas,monospace;margin:0}.limits li{margin:10px 0;padding-left:4px}.limits{padding-left:22px;font-size:14px}footer{font-size:12px;color:var(--muted);text-align:center;padding:12px}noscript{display:block;padding:16px;background:#fff1ce}
@media(max-width:850px){.intro{grid-template-columns:1fr}.filters,.cards{grid-template-columns:repeat(2,1fr)}.panel{padding:20px}header{padding-top:38px}main{padding:20px 14px}.value{font-size:26px}}@media(max-width:480px){.filters,.cards{grid-template-columns:1fr}.value{font-size:30px}}@media print{header{background:white;color:var(--navy)}header p,.eyebrow{color:var(--ink)}.panel{box-shadow:none}}
</style></head><body>
<header><div class="eyebrow">Same-source follow-up · simulated missingness</div><h1>Passenger Experience Reliability</h1><p>What happens when service ratings disappear? Compare four controlled model arms, then inspect errors in automatic decisions alongside the work sent to review.</p><div class="tags"><span class="tag">4 arms · 4 input conditions</span><span class="tag">Frozen calibration &amp; thresholds</span><span class="tag amber">No default winner</span></div></header>
<main><section class="panel intro"><div><div class="section-label">01 / Read the experiment</div><h2>Accuracy alone is not a review policy.</h2><p>Plain and missingness-augmented CatBoost / TabM share training-only numeric imputation and missingness indicators. All arms use the same holdout and stress conditions. The positive label is neutral or dissatisfied.</p><p class="muted">Quality rules check questionnaire completeness, not prediction correctness. They can reject useful records. Compare the same-count diagnostic below before attributing any benefit to the gate.</p></div><aside class="facts"><p><strong>@@NTEST@@</strong> held-out test rows<br><strong>@@NSEEDS@@</strong> training seeds, not independent datasets<br><strong>@@CHECKS@@</strong> recomputed scalar checks</p><p class="fine">Subgroups and raw-input quality-mask reconstruction are not independently verified. Source and license gaps remain open.</p></aside></section>
<section class="panel"><div class="section-label">02 / Explore a measured decision</div><h2>Choose the condition, arm, and policy.</h2><p class="muted">No arm or policy is preselected or recommended. Values are training-seed means. Costs assume perfect review: they are not measured business benefits.</p>
<div class="filters"><label for="scenario">Input condition<select id="scenario">@@SCENARIOS@@</select></label><label for="arm">Model arm<select id="arm"><option value="">Choose a model arm</option>@@ARMS@@</select></label><label for="policy">Decision policy<select id="policy"><option value="">Choose a policy</option>@@POLICIES@@</select></label><label for="cost">Review cost c<select id="cost"><option value="0.01">0.01</option><option value="0.05" selected>0.05</option><option value="0.2">0.20</option><option value="0.5">0.50</option></select></label></div>
<noscript>Enable local JavaScript for the selectors. Every aggregate value and both figures remain available below without JavaScript.</noscript>
<div aria-live="polite" aria-atomic="true"><div class="cards"><div class="card"><div class="label">Automatically accepted</div><div id="coverage" class="value">Not selected</div><div class="unit">actual percentage of all records</div></div><div class="card"><div class="label">Automatic errors</div><div id="errors" class="value">Not selected</div><div class="unit">accepted errors per 1,000 total records</div></div><div class="card"><div class="label">Review burden</div><div id="reviews" class="value">Not selected</div><div class="unit">reviews per 1,000 total records</div></div><div class="card"><div class="label">Hypothetical cost</div><div id="costvalue" class="value">Not selected</div><div class="unit">error-cost units per record</div></div></div><div class="splitbar" aria-hidden="true"><div class="acceptbar" id="acceptbar"></div><div class="reviewbar" id="reviewbar"></div></div><p class="detail" id="detail">Choose a model arm and policy. Teal = acceptance; amber = review.</p><div class="notice" id="notice">Conditional accepted error is undefined when no records are accepted. NA is never replaced with zero.</div><p class="detail" id="matched-note"></p></div><p class="fine">Cost / record = accepted errors / total + c × review fraction. Automatic error costs 1; every review is assumed correct. No measured human accuracy, capacity, delay, currency, or prospective benefit.</p></section>
<section class="panel"><div class="section-label">03 / Compare without choosing a winner</div><h2>Performance under missing inputs</h2><figure><img alt="Four arms across four scenarios: NLL and AUROC with seed variability where defined." src="data:image/png;base64,@@PERFORMANCE_IMAGE@@"><figcaption>Same-source follow-up, simulated missingness. All four arms and input conditions. No universal model or policy winner is implied.</figcaption></figure><h3>Review is a workload, not a hidden success.</h3><figure><img alt="Actual review fraction versus accepted errors per thousand total records for five policies and four arms." src="data:image/png;base64,@@DECISION_IMAGE@@"><figcaption>Review-all is 100% review. Under digital outage the quality gate also reviews every record. Conditional accepted error is NA, not zero. Costs assume perfect review.</figcaption></figure></section>
<section class="panel"><div class="section-label">04 / Inspect every aggregate column</div><h2>Underlying evidence tables</h2><p class="muted">No row-level records or predictions are embedded. Tables retain every exported column and full numeric precision; scroll horizontally. Same-count confidence ranking is retrospective, not a production policy.</p><p class="fine">@@UNCERTAINTY@@</p>@@TABLES@@</section>
<section class="panel"><div class="section-label">05 / Bound the claim</div><h2>Experiment, source &amp; license limitations</h2><ul class="limits">@@LIMITATIONS@@</ul><details><summary>Config, hashes, environment, and verification scope</summary><pre>@@PROVENANCE@@</pre></details></section><footer>Self-contained evidence · inline CSS / JavaScript / images · no external libraries, network calls, or server</footer></main>
<script type="application/json" id="evidence-data">@@DATA@@</script><script>
"use strict";
const data=JSON.parse(document.getElementById("evidence-data").textContent);
const ids=["scenario","arm","policy","cost"];
const el=id=>document.getElementById(id);
const fmt=(v,d=2)=>v===null||v===undefined?"NA":Number(v).toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d});
const defined=v=>v!==null&&v!==undefined;
function update(){
 const row=data.policies.find(r=>r.scenario===el("scenario").value&&r.arm===el("arm").value&&r.policy===el("policy").value);
 if(!row){for(const id of ["coverage","errors","reviews","costvalue"])el(id).textContent="Not selected";el("detail").textContent="Choose a model arm and policy. Teal = acceptance; amber = review.";el("notice").textContent="Conditional accepted error is undefined when no records are accepted. NA is never replaced with zero.";el("acceptbar").style.width="0%";el("reviewbar").style.width="0%";el("matched-note").textContent="";return;}
 const cost=data.costs.find(r=>r.arm===row.arm&&r.scenario===row.scenario&&r.policy===row.policy&&r.review_cost===Number(el("cost").value));
 el("coverage").textContent=defined(row.coverage_mean)?fmt(100*row.coverage_mean,1)+"%":"NA";
 el("errors").textContent=fmt(row.accepted_errors_per_1000_mean,1);
 el("reviews").textContent=fmt(row.reviews_per_1000_mean,1);
 el("costvalue").textContent=fmt(cost?.cost_per_record_mean,4);
 el("acceptbar").style.width=defined(row.coverage_mean)?(100*row.coverage_mean)+"%":"0%";
 el("reviewbar").style.width=defined(row.review_fraction_mean)?(100*row.review_fraction_mean)+"%":"0%";
 const risk=defined(row.accepted_error_mean)?fmt(100*row.accepted_error_mean,2)+"%":"NA";
 const sd=defined(row.accepted_error_std)?fmt(100*row.accepted_error_std,2)+" percentage points":"NA";
 el("detail").textContent="Actual review: "+fmt(100*row.review_fraction_mean,1)+"%. Conditional accepted error: "+risk+"; seed SD: "+sd+" (defined in "+row.accepted_error_n_defined+" / "+row.n_seeds+" seeds). Mean accepted count: "+fmt(row.accepted_count_mean,1)+" / "+fmt(row.n_mean,0)+".";
 el("notice").textContent=row.review_fraction_mean===1?"100% review: no automatic service restored. Conditional accepted error is NA, not zero. Zero accepted errors per total records means no automatic decisions were made.":"Held-out diagnostics, not a selective-risk guarantee. The confidence cutoff was frozen on tuning predictions; actual acceptance can differ under missingness. Inspect cost sensitivity and the matched-count comparator; the gate is not a recommendation.";
 const matched=data.matched.find(r=>r.arm===row.arm&&r.scenario===row.scenario);
 const pct=v=>defined(v)?fmt(100*v,3)+"%":"NA";
 el("matched-note").textContent=matched?"Same-count diagnostic for quality + confidence: joint conditional error "+pct(matched.joint_accepted_error_mean)+"; top-confidence conditional error "+pct(matched.matched_accepted_error_mean)+" at exactly the joint accepted count within each seed. Retrospective; not a frozen deployment policy.":"";
}
for(const id of ids)el(id).addEventListener("change",update);
update();
</script></body></html>
"""


def build_report(run_dir: Path, out_dir: Path) -> dict:
    """Verify a complete experiment, export eight files, return metrics.json data.

    Aggregation is over training seeds (sample SD, ddof=1). Outputs contain no
    row-level predictions/identifiers. Verification finishes before output creation.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    source = run_dir / "summary.json"
    result = json.loads(source.read_text(encoding="utf-8"))
    seeds = _validate_runs(result)
    adapted = copy.deepcopy(result)
    for run in adapted["runs"]:
        run["model"] = run["arm"]
    arrays, verification = verify(adapted, run_dir)
    tables, decision_verification = _verified_tables(result, arrays, run_dir)
    verification.update(decision_verification)
    intervals = paired_loss_intervals(arrays, seeds)
    files = [
        "metrics.json",
        "performance.csv",
        "policies.csv",
        "costs.csv",
        "matched.csv",
        "controlled_performance.png",
        "decision_tradeoffs.png",
        "evidence.html",
    ]
    artifact_hashes = {}
    for run in result["runs"]:
        key = f"{run['arm']}_{run['seed']}"
        for name in ("predictions.npz", "decisions.npz"):
            artifact_hashes[f"{key}/{name}"] = _sha256(run_dir / key / name)
    report = {
        "schema_version": "controlled-report-v1",
        "protocol": result["protocol"],
        "config": result["config"],
        "data_manifest": result["data_manifest"],
        "environment": result["environment"],
        "source_hashes": {
            "raw_summary_sha256": _sha256(source),
            "config_sha256": result.get("config_sha256"),
            "effective_config_sha256": hashlib.sha256(
                json.dumps(
                    result["config"], sort_keys=True, separators=(",", ":"), allow_nan=False
                ).encode()
            ).hexdigest(),
            "source_train_sha256": result["data_manifest"].get("source_train_sha256"),
            "artifacts_sha256": artifact_hashes,
        },
        "study": {
            "test_rows": len(next(iter(arrays.values()))["y_test"]),
            "training_seed_count": len(seeds),
            "arms": list(ARMS),
            "scenarios": list(SCENARIOS),
        },
        "verification": verification,
        "aggregation": {
            "unit": "training seed on the same test rows",
            "std_ddof": 1,
            "undefined": "null in JSON; NA in CSV/HTML; mean/SD use defined seeds only; n_defined counts them",
        },
        "uncertainty_note": UNCERTAINTY_NOTE,
        "tables": tables,
        "paired_loss_intervals": intervals,
        "runs": [
            {
                "arm": r["arm"],
                "model": r["model"],
                "seed": r["seed"],
                "fit": r["fit"],
                "training_views": r.get("training_views"),
                "selected_calibrator": r["evaluation"]["selected_probability_calibrator"],
                "calibrator_tune_log_loss": r["evaluation"].get("calibrator_tune_log_loss"),
                "confidence_threshold": r["decisions"]["threshold"],
            }
            for r in result["runs"]
        ],
        "limitations": list(LIMITATIONS) + result["data_manifest"].get("limitations", []),
        "files": files,
    }
    serialized = json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(serialized + "\n", encoding="utf-8")
    for name in ("performance", "policies", "costs", "matched"):
        _write_csv(out_dir / (name + ".csv"), tables[name])
    image_names = _figures(tables, out_dir)
    images = {
        name: base64.b64encode((out_dir / name).read_bytes()).decode("ascii")
        for name in image_names
    }
    (out_dir / "evidence.html").write_text(_evidence_html(report, images), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("artifacts/reliability_controlled_v2"))
    parser.add_argument(
        "--out", type=Path, default=Path("research/experience_reliability/controlled_results")
    )
    args = parser.parse_args()
    report = build_report(args.run, args.out)
    print(json.dumps(report["verification"], indent=2))
    print(f"Controlled evidence report written to {args.out}; no default winner.")


if __name__ == "__main__":
    main()
