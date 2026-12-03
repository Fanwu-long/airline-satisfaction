"""Independent research entry point; never loads the legacy competition model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .. import __version__
from .data import FEATURES, LABELS, RATINGS


def inspect_quality(frame: pd.DataFrame, max_missing: int = 2) -> pd.DataFrame:
    """Report a declared input envelope, not a model accuracy or OOD guarantee."""
    if max_missing < 0 or max_missing > len(RATINGS):
        raise ValueError("max_missing must be between zero and the rating count")
    raw = frame.reindex(columns=FEATURES)
    numeric = raw[RATINGS].apply(pd.to_numeric, errors="coerce")
    invalid = (raw[RATINGS].notna() & numeric.isna()) | ((numeric < 0) | (numeric > 5))
    missing = raw[RATINGS].isna()
    ids = frame["id"] if "id" in frame else pd.Series(range(len(frame)), index=frame.index)
    rows = []
    for pos in range(len(frame)):
        absent = list(missing.columns[missing.iloc[pos]])
        invalid_fields = list(invalid.columns[invalid.iloc[pos]])
        observed = None
        if "satisfaction" in frame:
            candidate = frame["satisfaction"].iloc[pos]
            if pd.notna(candidate) and str(candidate).strip():
                observed = str(candidate)
        if observed in LABELS:
            action, reason = "use_observed_answer", "Overall answer is available; do not infer it."
        elif observed is not None:
            action, reason = (
                "check_label_definition",
                "Overall answer exists but does not match this study's label definition.",
            )
        elif invalid_fields:
            action, reason = "review_or_recollect", "Ratings outside declared input schema."
        elif len(absent) > max_missing:
            action, reason = (
                "review_or_recollect",
                "Too many unanswered service questions for the declared envelope.",
            )
        else:
            action, reason = (
                "eligible_for_research_scoring",
                "Input rule passed; this is not a reliability guarantee or a model prediction.",
            )
        rows.append(
            {
                "id": ids.iloc[pos],
                "action": action,
                "missing_rating_count": len(absent),
                "missing_ratings": "; ".join(absent),
                "invalid_ratings": "; ".join(invalid_fields),
                "reason": reason,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "id",
            "action",
            "missing_rating_count",
            "missing_ratings",
            "invalid_ratings",
            "reason",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser(
        "inspect-quality", help="Inspect survey inputs without loading a prediction model"
    )
    inspect.add_argument("--input", required=True, type=Path)
    inspect.add_argument("--output", type=Path)
    inspect.add_argument("--max-missing", default=2, type=int)
    study = sub.add_parser("study", help="Run the controlled study on local source data")
    study.add_argument(
        "--config", type=Path, default=Path("research/experience_reliability/controlled_v2.json")
    )
    study.add_argument("--out", type=Path, default=Path("artifacts/reliability_controlled_v2"))
    study.add_argument("--smoke", action="store_true")
    study.add_argument(
        "--device", choices=["cpu", "cuda"], help="Override protocol device; smoke defaults to CPU"
    )
    report = sub.add_parser(
        "report", help="Verify predictions and rebuild the controlled-study report"
    )
    report.add_argument("--run", type=Path, default=Path("artifacts/reliability_controlled_v2"))
    report.add_argument(
        "--out", type=Path, default=Path("research/experience_reliability/controlled_results")
    )
    fetch = sub.add_parser("fetch-sfo", help="Download or validate official SFO annual surveys")
    fetch.add_argument("--out", type=Path, default=Path("data/external/sfo"))
    fetch.add_argument("--proxy", help="Optional user-configured proxy; not stored in the manifest")
    fetch.add_argument("--offline", action="store_true")
    transfer = sub.add_parser(
        "sfo-study", help="Train on 2016 SFO and evaluate the separate 2017 airport task"
    )
    transfer.add_argument(
        "--config", type=Path, default=Path("research/sfo_transfer/protocol.json")
    )
    transfer.add_argument("--out", type=Path, default=Path("artifacts/sfo_transfer_v1"))
    transfer.add_argument("--device", choices=["cpu", "cuda"], help="Override protocol device")
    sfo_report = sub.add_parser(
        "sfo-report", help="Verify annual source identities and export SFO metrics"
    )
    sfo_report.add_argument("--run", type=Path, default=Path("artifacts/sfo_transfer_v1"))
    sfo_report.add_argument("--out", type=Path, default=Path("research/sfo_transfer/results"))
    synthetic = sub.add_parser(
        "synthetic-suite",
        help="Create explicitly fictional mechanism data; not external validation",
    )
    synthetic.add_argument("--out", type=Path, default=Path("artifacts/synthetic_suite_v1"))
    args = parser.parse_args()
    if args.command == "inspect-quality":
        result = inspect_quality(pd.read_csv(args.input), args.max_missing)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(args.output, index=False)
        print(result.to_string(index=False))
        print(json.dumps({"model_loaded": False, "not_a_prediction": True}))
    elif args.command == "study":
        from .controlled import run

        run(args.config, args.out, args.smoke, args.device)
    elif args.command == "report":
        from .controlled_report import build_report

        build_report(args.run, args.out)
    elif args.command == "fetch-sfo":
        from .sfo_sources import fetch_and_audit

        summary = fetch_and_audit(args.out, proxy=args.proxy, offline=args.offline)
        print(json.dumps(summary, indent=2))
    elif args.command == "sfo-study":
        from .sfo_run import run

        run(args.config, args.out, args.device)
    elif args.command == "sfo-report":
        from .sfo_report import build_report

        build_report(args.run, args.out)
    else:
        from .synthetic_suite import build_suite

        print(json.dumps(build_suite(args.out), indent=2))


if __name__ == "__main__":
    main()
