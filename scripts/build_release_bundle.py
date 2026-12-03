"""Bundle reviewed offline evidence from the tracked tree, never local survey data."""

from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIXES = ("research/", "docs/", "reports/figures/")
ROOT_FILES = {
    "README.md",
    "README.zh-CN.md",
    "LICENSE",
    "CITATION.cff",
    "CHANGELOG.md",
    "MAINTENANCE.md",
    "SECURITY.md",
    "CONTRIBUTING.md",
}


def main():
    out = ROOT / "artifacts/release-assets"
    out.mkdir(parents=True, exist_ok=True)
    paths = (
        subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True)
        .stdout.decode()
        .split("\0")
    )
    selected = sorted(p for p in paths if p and (p in ROOT_FILES or p.startswith(PREFIXES)))
    archive = out / "passenger-experience-evidence-v2.0.0.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in selected:
            path = ROOT / name
            if path.is_file():
                zf.write(path, arcname=name)
    standalone = out / "evidence.html"
    standalone.write_bytes(
        (ROOT / "research/experience_reliability/controlled_results/evidence.html").read_bytes()
    )
    with zipfile.ZipFile(archive) as zf:
        assert not any(
            n.startswith(("data/", "artifacts/"))
            or Path(n).suffix in {".pkl", ".joblib", ".cbm", ".npz"}
            for n in zf.namelist()
        )
    manifest = {
        "release": "v2.0.0",
        "files": [
            {
                "name": p.name,
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in [archive, standalone]
        ],
        "scope": "Reviewed aggregate evidence only; no raw rows or model bundles. Source repository code is distributed separately.",
    }
    (out / "asset-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
