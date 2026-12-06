"""Download the pinned CLINC150 files. Raw text stays in ignored data/."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
EXPECTED = {"train": 15000, "test": 4500, "val": 3000}
LABELS = 150


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key, expected in EXPECTED.items():
        if len(payload[key]) != expected:
            raise SystemExit(f"FAIL {key}: expected {expected}, found {len(payload[key])}")
    labels = sorted({row[1] for row in payload["train"]})
    if len(labels) != LABELS:
        raise SystemExit(f"FAIL expected {LABELS} intents, found {len(labels)}")
    return {"train": len(payload["train"]), "test": len(payload["test"]), "labels": len(labels)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/external/clinc150"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = args.out / "data_full.json"
    if not args.check and not target.is_file():
        args.out.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(URL, headers={"User-Agent": "reviewflow-benchmark/0.1"})
        with urllib.request.urlopen(request, timeout=120) as response:
            target.write_bytes(response.read())
    if not target.is_file():
        raise SystemExit("FAIL missing CLINC150 file; run without --check")
    digest = sha256_file(target)
    if digest != SHA256:
        raise SystemExit(f"FAIL sha256 {digest}")
    summary = validate(target)
    manifest = {
        "dataset": "CLINC150",
        "citation": "Larson et al., An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction, EMNLP 2019",
        "license": "CC-BY-3.0",
        "url": URL,
        "sha256": digest,
        "size_bytes": target.stat().st_size,
        "in_scope": summary,
    }
    out = Path("research/reviewflow/exp_v2/clinc150_sources.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
