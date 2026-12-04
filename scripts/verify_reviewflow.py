"""Recompute the published ReviewFlow benchmark from pinned inputs.

The published result is research/reviewflow/benchmark_results.json. This command reruns the
benchmark into a temporary directory and compares the deterministic fields. Runtime duration,
generation time and library-version metadata are reported but not treated as numeric drift.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from reviewflow.benchmark import evaluate, protocol_body_digest

IGNORE = {"fit_seconds", "generated_at", "runtime"}


def comparable(value):
    if isinstance(value, dict):
        return {key: comparable(item) for key, item in value.items() if key not in IGNORE}
    if isinstance(value, list):
        return [comparable(item) for item in value]
    return value


def first_difference(expected, actual, path="$"):
    if type(expected) is not type(actual):
        return path, expected, actual
    if isinstance(expected, dict):
        for key in sorted(set(expected) | set(actual)):
            if key not in expected or key not in actual:
                return f"{path}.{key}", expected.get(key), actual.get(key)
            found = first_difference(expected[key], actual[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return f"{path}.length", len(expected), len(actual)
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            found = first_difference(left, right, f"{path}[{index}]")
            if found:
                return found
        return None
    if isinstance(expected, float):
        return None if abs(expected - actual) <= 1e-12 else (path, expected, actual)
    return None if expected == actual else (path, expected, actual)


def git_output(args: list[str]) -> str:
    result = subprocess.run(
        ["git", *args], cwd=Path(__file__).resolve().parents[1], capture_output=True
    )
    if result.returncode != 0:
        raise SystemExit(f"FAIL git {' '.join(args)}")
    return result.stdout.decode("utf-8")


def check_protocol(published: dict) -> None:
    protocol = published["protocol"]
    protocol_path = Path(__file__).resolve().parents[1] / "docs/reviewflow/BENCHMARK_PROTOCOL.md"
    current = protocol_body_digest(protocol_path.read_text(encoding="utf-8"))
    tagged = protocol_body_digest(
        git_output(["show", "protocol-reviewflow-v1:docs/reviewflow/BENCHMARK_PROTOCOL.md"])
    )
    tag_sha = git_output(["rev-parse", "protocol-reviewflow-v1"]).strip()
    if current != protocol["protocol_sha256"] or tagged != protocol["protocol_sha256"]:
        raise SystemExit("FAIL protocol body hash")
    if tag_sha != protocol["protocol_commit"]:
        raise SystemExit("FAIL protocol tag commit")
    print(f"protocol_tag: {tag_sha}")
    print(f"protocol_sha256: {current}")
    print("protocol_check: PASS")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/external/banking77"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("research/reviewflow/banking77_sources.json")
    )
    parser.add_argument(
        "--published", type=Path, default=Path("research/reviewflow/benchmark_results.json")
    )
    args = parser.parse_args()
    required = [args.data / name for name in ("train.csv", "test.csv", "categories.json")]
    if any(not path.is_file() for path in required):
        raise SystemExit(
            "FAIL missing pinned BANKING77 files; run: python scripts/fetch_banking77.py"
        )
    with tempfile.TemporaryDirectory() as directory:
        result, *_ = evaluate(args.data, args.manifest, verbose=False)
        Path(directory, "recomputed.json").write_text(json.dumps(result), encoding="utf-8")
    published = json.loads(args.published.read_text(encoding="utf-8"))
    check_protocol(published)
    difference = first_difference(comparable(published), comparable(result))
    if difference:
        path, expected, actual = difference
        print(f"FAIL {path}")
        print(f"published: {expected}")
        print(f"recomputed: {actual}")
        return 1
    print("PASS")
    print(f"published: {args.published}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
