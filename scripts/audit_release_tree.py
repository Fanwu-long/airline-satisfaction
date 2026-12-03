"""Audit the current Git index for accidental data/model/secret publication.

This checks the release tree, not already-public history. No files are removed or
credentials printed. Run after staging release changes and in CI after checkout.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET = re.compile(
    r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{25,}|KGAT_[A-Za-z0-9]{20,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"
)
BINARY_MODELS = {
    ".cbm",
    ".joblib",
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".safetensors",
    ".npy",
    ".npz",
    ".parquet",
}
FORBIDDEN_PREFIXES = (
    "data/raw/",
    "data/original/",
    "data/external/",
    ".venv",
    "venv/",
    ".kaggle/",
    "submissions/",
)


def audit(paths: list[str]) -> dict:
    issues = []
    total = 0
    for name in paths:
        path = ROOT / name
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if name.startswith(FORBIDDEN_PREFIXES) or suffix in BINARY_MODELS:
            issues.append(f"Private/generated/model path tracked: {name}")
        if name.startswith("artifacts/") and name not in {
            "artifacts/.gitkeep",
            "artifacts/model/README.md",
        }:
            issues.append(f"Generated artifact tracked: {name}")
        size = path.stat().st_size
        total += size
        if size > 5_000_000:
            issues.append(f"Oversized release-tree file: {name}")
        if suffix in {
            ".py",
            ".md",
            ".toml",
            ".yml",
            ".yaml",
            ".json",
            ".csv",
            ".txt",
            ".mjs",
            ".cff",
            ".ipynb",
        }:
            text = path.read_text(encoding="utf-8")
            if SECRET.search(text):
                issues.append(f"Credential/private-key pattern: {name}")
            if suffix == ".ipynb":
                nb = json.loads(text)
                for cell in nb.get("cells", []):
                    if cell.get("outputs") or cell.get("execution_count") is not None:
                        issues.append(f"Notebook execution output retained: {name}")
                    if "df.head(" in "".join(cell.get("source", [])):
                        issues.append(f"Raw-row preview in notebook: {name}")
        # Legacy examples must be plainly identifiable as hand-written demo records.
        if name == "examples/sample_passengers.csv" and not path.read_text(
            encoding="utf-8"
        ).splitlines()[1].startswith("demo-"):
            issues.append("Legacy sample rows must use fictional demo identifiers")
    if issues:
        raise AssertionError("Release audit failed:\n" + "\n".join(issues))
    return {
        "passed": True,
        "tracked_files": len(paths),
        "tree_bytes": total,
        "scope": "Current Git index; not a history rewrite, privacy certification, or dependency security audit.",
    }


def main():
    result = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True)
    paths = [p for p in result.stdout.decode("utf-8").split("\0") if p]
    print(json.dumps(audit(paths), indent=2))


if __name__ == "__main__":
    main()
