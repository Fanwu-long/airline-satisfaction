"""Local ReviewFlow prototype commands; stable research commands remain unchanged."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__
from .demo import demo_batch
from .engine import Policy


def load_policy_file(path: Path | None, parser: argparse.ArgumentParser) -> dict | None:
    """Read and validate a policy file at startup, not at first batch submission."""
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        parser.error("Policy file must contain a JSON object")
    try:
        Policy(**payload)
    except (TypeError, ValueError) as error:
        parser.error(f"Policy file is invalid: {error}")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"ReviewFlow {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser(
        "serve", help="Start local-only workbench; state can contain private text"
    )
    serve.add_argument("--db", type=Path, default=Path("artifacts/reviewflow/state.sqlite3"))
    serve.add_argument(
        "--model",
        type=Path,
        help="Explicit trusted local text model directory; never an uploaded pickle",
    )
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--policy", type=Path, help="JSON policy merged into the demo payload")
    serve.add_argument(
        "--token", help="Require this token in X-ReviewFlow-Token for writes; local only"
    )
    demo = sub.add_parser(
        "export-demo", help="Export hand-written messages and illustrative scores"
    )
    demo.add_argument("--out", type=Path, default=Path("artifacts/reviewflow/demo.json"))
    benchmark = sub.add_parser("benchmark", help="Train and evaluate the frozen BANKING77 baseline")
    benchmark.add_argument(
        "--data",
        type=Path,
        default=Path("data/external/banking77"),
        help="Pinned local BANKING77 files; run scripts/fetch_banking77.py first",
    )
    benchmark.add_argument(
        "--manifest",
        type=Path,
        default=Path("research/reviewflow/banking77_sources.json"),
        help="Committed dataset source manifest with SHA256 pins",
    )
    benchmark.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/reviewflow/benchmark"),
        help="Ignored local output directory for aggregates and the model artifact",
    )
    benchmark.add_argument("--summary", type=Path, help="Optional text summary path")
    report = sub.add_parser("report", help="Summarise one local batch without calling it accuracy")
    report.add_argument("--db", type=Path, default=Path("artifacts/reviewflow/state.sqlite3"))
    report.add_argument("--batch", required=True)
    report.add_argument("--out", type=Path)
    replay = sub.add_parser("replay", help="Rebuild and check an exported event history")
    replay.add_argument("--events", type=Path, required=True)
    verify = sub.add_parser("verify", help="Check a benchmark result against its exact fields")
    verify.add_argument(
        "--results", type=Path, default=Path("research/reviewflow/benchmark_results.json")
    )
    args = parser.parse_args()
    if args.command == "serve":
        if not 1024 <= args.port <= 65535:
            parser.error("Use a local nonprivileged port1024..65535")
        import uvicorn

        from .api import create_app

        policy = load_policy_file(args.policy, parser)
        app = create_app(args.db, args.model, policy, args.token)
        print(f"ReviewFlow local prototype: http://127.0.0.1:{args.port}")
        print("No authentication or enterprise controls. Do not expose this port to a network.")
        uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
    elif args.command == "export-demo":
        if args.out.exists():
            raise FileExistsError("Demo file exists; choose a new path")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(demo_batch(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(args.out)
    elif args.command == "benchmark":
        from .benchmark import main as benchmark_main

        forwarded = [
            "--data",
            str(args.data),
            "--manifest",
            str(args.manifest),
            "--out",
            str(args.out),
        ]
        if args.summary:
            forwarded += ["--summary", str(args.summary)]
        benchmark_main(forwarded)
    elif args.command == "report":
        from .reporting import batch_report
        from .store import SQLiteStore

        payload = batch_report(SQLiteStore(args.db), args.batch)
        encoded = json.dumps(payload, ensure_ascii=False, indent=2)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(encoded + "\n", encoding="utf-8")
        print(encoded)
    elif args.command == "replay":
        from .reporting import load_events, replay_events

        print(json.dumps(replay_events(load_events(args.events)), ensure_ascii=False, indent=2))
    elif args.command == "verify":
        from .benchmark import verify_results

        print(json.dumps(verify_results(args.results), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
