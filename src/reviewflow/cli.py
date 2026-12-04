"""Local ReviewFlow prototype commands; stable research commands remain unchanged."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__
from .demo import demo_batch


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
    demo = sub.add_parser(
        "export-demo", help="Export hand-written messages and illustrative scores"
    )
    demo.add_argument("--out", type=Path, default=Path("artifacts/reviewflow/demo.json"))
    benchmark = sub.add_parser(
        "benchmark", help="Download/train the separately documented BANKING77 baseline"
    )
    benchmark.add_argument("benchmark_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "serve":
        if not 1024 <= args.port <= 65535:
            parser.error("Use a local nonprivileged port1024..65535")
        import uvicorn

        from .api import create_app

        app = create_app(args.db, args.model)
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
    else:
        from .benchmark import main as benchmark_main

        benchmark_main(args.benchmark_args)


if __name__ == "__main__":
    main()
