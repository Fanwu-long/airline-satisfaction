"""Download the pinned BANKING77 files into an ignored local directory.

BANKING77 is released under CC-BY 4.0 (Casanueva et al., ACL 2020). The committed
repository never contains the raw texts: only this pinned downloader, hashes and
aggregate benchmark numbers are published. Set HTTPS_PROXY if the network requires it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

PINNED_COMMIT = "57ec275d8078af65b7731c2a98be812d844a6d6b"
BASE_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    f"{PINNED_COMMIT}/banking_data"
)
FILES = {
    "categories.json": "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63",
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
EXPECTED_ROWS = {"train.csv": 10003, "test.csv": 3080}
EXPECTED_LABELS = 77


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_to(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "reviewflow-benchmark/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status != 200:
            raise RuntimeError(f"Unexpected HTTP status {response.status} for {url}")
        payload = response.read()
    destination.write_bytes(payload)


def validate(root: Path) -> dict:
    labels = json.loads((root / "categories.json").read_text(encoding="utf-8"))
    if not isinstance(labels, list) or len(labels) != EXPECTED_LABELS:
        raise ValueError("categories.json does not contain the 77 BANKING77 intents")
    if len(set(labels)) != len(labels):
        raise ValueError("categories.json contains duplicate intents")
    summary = {"labels": len(labels), "files": {}}
    for name, expected_rows in EXPECTED_ROWS.items():
        with (root / name).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != expected_rows:
            raise ValueError(f"{name}: expected {expected_rows} rows, found {len(rows)}")
        seen = {row["category"] for row in rows}
        if seen != set(labels):
            raise ValueError(f"{name}: category vocabulary differs from categories.json")
        summary["files"][name] = {"rows": len(rows)}
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/external/banking77"))
    parser.add_argument("--check", action="store_true", help="Verify existing files offline")
    parser.add_argument("--manifest-out", type=Path, help="Write the verified manifest here")
    args = parser.parse_args(argv)
    root = args.out
    manifest = {
        "dataset": "BANKING77",
        "citation": "Casanueva et al., Efficient Intent Detection with Dual Sentence Encoders, ACL 2020 NLP4ConvAI",
        "license": "CC-BY-4.0",
        "repository": "https://github.com/PolyAI-LDN/task-specific-datasets",
        "commit": PINNED_COMMIT,
        "base_url": BASE_URL,
        "files": {},
    }
    if not args.check:
        root.mkdir(parents=True, exist_ok=True)
        for name, expected_hash in FILES.items():
            destination = root / name
            if not destination.is_file():
                download_to(f"{BASE_URL}/{name}", destination)
            actual = sha256_file(destination)
            if actual != expected_hash:
                raise SystemExit(f"SHA256 mismatch for {name}: {actual} != {expected_hash}")
    for name, expected_hash in FILES.items():
        destination = root / name
        if not destination.is_file():
            raise SystemExit(f"Missing {destination}; run without --check to download")
        actual = sha256_file(destination)
        if actual != expected_hash:
            raise SystemExit(f"SHA256 mismatch for {name}: {actual} != {expected_hash}")
        manifest["files"][name] = {
            "sha256": actual,
            "size_bytes": destination.stat().st_size,
        }
    summary = validate(root)
    for name, entry in manifest["files"].items():
        rows = summary["files"].get(name, {}).get("rows")
        if rows is not None:
            entry["rows"] = rows
    manifest["label_count"] = summary["labels"]
    encoded = json.dumps(manifest, indent=2, sort_keys=True)
    if args.manifest_out:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    sys.exit(main())
