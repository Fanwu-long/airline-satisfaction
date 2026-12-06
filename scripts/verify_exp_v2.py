"""Verify v2 extension invariants. v1 files and tags must be unchanged."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from reviewflow.benchmark import protocol_body_digest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/reviewflow/EXP_V2_PROTOCOL.md"
RESULT_DIR = ROOT / "research/reviewflow/exp_v2"

V1_FILES = {
    "research/reviewflow/benchmark_results.json": "e391e1966b7c9d31475643b8d6d757112d212934b18b01b4b14841cb4673ebd3",
    "research/reviewflow/benchmark_results_transformer.json": "f0a8b7eaa75a11edfd8eded575ca422da7f1f75fce0589fe3c9bbc4938b56b53",
}
TAGS = {
    "protocol-reviewflow-v1": "6dfde08e0c8481ae9994a10323c6a5574fc8b654",
    "pilot-protocol-v1": "9d96d8c165c763340eb7f24702f43d502acba270",
}
SEEDS = [20260214, 20260215, 20260216, 20260217, 20260218]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return (
        subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True)
        .stdout.decode()
        .strip()
    )


def check_v1() -> None:
    for relative, expected in V1_FILES.items():
        actual = sha256(ROOT / relative)
        if actual != expected:
            raise SystemExit(f"FAIL v1 file changed: {relative}")
    for tag, expected in TAGS.items():
        actual = git("rev-parse", tag)
        if actual != expected:
            raise SystemExit(f"FAIL tag moved: {tag} -> {actual}")
    print("v1_files: PASS")


def check_protocol() -> None:
    text = PROTOCOL.read_text(encoding="utf-8")
    for seed in SEEDS:
        if str(seed) not in text:
            raise SystemExit(f"FAIL protocol missing seed {seed}")
    for token in ("Primary", "Secondary", "Reporting rules", "Outputs"):
        if token not in text:
            raise SystemExit(f"FAIL protocol missing section {token}")
    print(f"protocol_sha256: {sha256(PROTOCOL)}")
    print("protocol_sections: PASS")


def check_clinc() -> None:
    manifest = RESULT_DIR / "clinc150_sources.json"
    if not manifest.is_file():
        raise SystemExit("FAIL missing CLINC150 manifest")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if len(payload.get("sha256", "")) != 64:
        raise SystemExit("FAIL CLINC150 manifest without sha256")
    if payload.get("in_scope", {}).get("labels") != 150:
        raise SystemExit("FAIL CLINC150 manifest label count")
    print("clinc150_manifest: PASS")


def check_results() -> None:
    if not RESULT_DIR.exists():
        raise SystemExit("FAIL exp_v2 directory missing")
    files = sorted(p for p in RESULT_DIR.glob("*.json") if p.name != "clinc150_sources.json")
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "seed" not in json.dumps(payload) and "seeds" not in json.dumps(payload):
            raise SystemExit(f"FAIL result without seed: {path.name}")
        text = json.dumps(payload)
        if "generated_at" not in text or "protocol_sha256" not in text:
            raise SystemExit(f"FAIL result without provenance: {path.name}")
        expected = protocol_body_digest(PROTOCOL.read_text(encoding="utf-8"))
        if payload.get("protocol_sha256") not in (None, expected):
            raise SystemExit(f"FAIL protocol hash mismatch in {path.name}")
    print(f"v2_results: {len(files)} files PASS")


def main() -> int:
    check_v1()
    check_protocol()
    check_clinc()
    check_results()
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
