"""Recompute the published ReviewFlow benchmark from pinned inputs.

The published result is research/reviewflow/benchmark_results.json. This command reruns the
benchmark into a temporary directory and compares the deterministic fields. Runtime duration,
generation time and library-version metadata are reported but not treated as numeric drift.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from reviewflow.benchmark import evaluate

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


def check_protocol(published: dict) -> None:
    protocol_path = Path("docs/reviewflow/BENCHMARK_PROTOCOL.md")
    digest = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    stored = published["protocol"]["protocol_sha256"]
    if digest != stored:
        raise SystemExit(f"FAIL protocol SHA256 published={stored} current={digest}")
    tag = subprocess.run(
        ["git", "rev-parse", "protocol-reviewflow-v1"],
        cwd=Path("."),
        capture_output=True,
        text=True,
    )
    tag_sha = tag.stdout.strip() if tag.returncode == 0 else "not-created"
    print(f"protocol_tag: {tag_sha}")
    print(f"protocol_sha256: {digest}")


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
