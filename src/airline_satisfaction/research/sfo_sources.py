"""Fetch and audit public SFO survey files from documented official endpoints.

Uses curl when fetching because some networks reject urllib requests. A proxy can be
supplied explicitly; it is never written to the manifest. No credential or source rows
are published. Existing files are validated, never silently overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SOURCES = {
    "metadata_2016.json": "https://data.sf.gov/api/views/t3vr-buhp",
    "metadata_2017.json": "https://data.sf.gov/api/views/nnh5-5rwz",
    "survey_2016.csv": "https://data.sf.gov/api/views/t3vr-buhp/rows.csv?accessType=DOWNLOAD",
    "survey_2017.csv": "https://data.sf.gov/api/views/nnh5-5rwz/rows.csv?accessType=DOWNLOAD",
    "codebook_2016.pdf": "https://data.sf.gov/api/views/t3vr-buhp/files/848d0ae9-ec15-4b21-aeb9-b354dac09c00?download=true",
    "codebook_2017.pdf": "https://data.sf.gov/download/gzw8-ycea/application/pdf",
}
DATASET_IDS = {2016: "t3vr-buhp", 2017: "nnh5-5rwz"}
# Historical data/codebooks are pinned; live metadata may change independently.
EXPECTED_ASSET_SHA256 = {
    "survey_2016.csv": "731ea430d8ab64c0e1cced851b629f7a2e15b0ed0f5a51632b3947ac8fa19f8c",
    "survey_2017.csv": "171423b74247f1c0144a93104ef19265975be6a78c6665a7319d8efbc7d1493e",
    "codebook_2016.pdf": "faddebdab5bdec6c75e2c736b501bfb92f17a10a74269050ea2fd563c09aa945",
    "codebook_2017.pdf": "7ba89ece6c7126600c69538a39cdc6bf8df76ffe3d71d72e9ecf2a87722d9e6c",
}
Q7_FEATURES = [
    "Q7ART",
    "Q7FOOD",
    "Q7STORE",
    "Q7SIGN",
    "Q7WALKWAYS",
    "Q7SCREENS",
    "Q7INFODOWN",
    "Q7INFOUP",
    "Q7WIFI",
    "Q7ROADS",
    "Q7PARK",
    "Q7AIRTRAIN",
    "Q7LTPARKING",
    "Q7RENTAL",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_file(path: Path) -> dict:
    if path.stat().st_size > 20_000_000 or path.stat().st_size < 100:
        raise ValueError(f"Unexpected file size: {path.name}")
    if path.suffix == ".pdf":
        if not path.read_bytes().startswith(b"%PDF-"):
            raise ValueError(f"Not a PDF: {path.name}")
        return {"kind": "official_codebook_pdf"}
    if path.suffix == ".json":
        m = json.loads(path.read_text(encoding="utf-8"))
        year = int(path.stem[-4:])
        if m.get("id") != DATASET_IDS[year] or str(year) not in m.get("name", ""):
            raise ValueError(f"Metadata id/year mismatch: {path.name}")
        if m.get("licenseId") != "PDDL":
            raise ValueError("Source license changed; review before using the data")
        return {
            "kind": "official_socrata_metadata",
            "id": m["id"],
            "name": m["name"],
            "attribution": m.get("attribution"),
            "licenseId": m["licenseId"],
            "license": m.get("license"),
            "attachments": m.get("metadata", {}).get("attachments", []),
        }
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip().str.lstrip("*")
    required = set([*Q7_FEATURES, "Q7ALL", "RUNID", "RESPNUM", "WEIGHT"])
    if not required.issubset(frame.columns) or len(frame) < 100:
        raise ValueError(f"Unexpected survey schema: {path.name}")
    return {
        "kind": "official_survey_csv",
        "rows": len(frame),
        "columns": len(frame.columns),
        "unique_respondent_ids_within_year": bool(frame.RESPNUM.is_unique),
        "run_groups": int(frame.RUNID.nunique()),
        "shared_rating_fields": Q7_FEATURES,
    }


def inspect_asset(path: Path) -> tuple[dict, str]:
    info = validate_file(path)
    digest = sha256(path)
    expected = EXPECTED_ASSET_SHA256.get(path.name)
    if expected and digest != expected:
        raise ValueError(f"Historical asset hash changed: {path.name}; audit the source version")
    return info, digest


def fetch_and_audit(out: Path, *, proxy: str | None = None, offline: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, url in SOURCES.items():
        path = out / name
        acquired = not path.exists()
        if acquired:
            if offline:
                raise FileNotFoundError(f"Missing cached file: {path}")
            curl = shutil.which("curl.exe") or shutil.which("curl")
            if not curl:
                raise RuntimeError("curl is required for official downloads")
            args = [
                curl,
                "--fail",
                "--location",
                "--max-time",
                "90",
                "--max-filesize",
                "20000000",
                "--silent",
                "--show-error",
            ]
            if proxy:
                args += ["--proxy", proxy]
            # Validate in a temporary directory before publishing the cache entry. The
            # official filename is retained so validate_file can verify type and year.
            with tempfile.TemporaryDirectory(prefix=".sfo-", dir=out) as temporary:
                staged = Path(temporary) / name
                args += [url, "--output", str(staged)]
                result = subprocess.run(args, check=False)
                if result.returncode:
                    raise RuntimeError(f"Public download failed ({result.returncode}): {url}")
                info, digest = inspect_asset(staged)
                # A concurrent writer must not be overwritten, even after validation.
                path.hardlink_to(staged)
        else:
            info, digest = inspect_asset(path)
        entries.append(
            {
                "file": name,
                "official_source_url": url,
                "sha256": digest,
                "bytes": path.stat().st_size,
                "status": "downloaded_this_invocation"
                if acquired
                else "existing_local_file_validated",
                "inspection": info,
            }
        )
    manifest = {
        "origin": "official_sfo_annual_airport_customer_surveys",
        "is_synthetic": False,
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": entries,
        "catalogue_urls": [
            f"https://catalog.data.gov/dataset/{y}-sfo-customer-survey" for y in DATASET_IDS
        ],
        "license_scope": "Official dataset metadata declares PDDL; codebook/source attachments retain their own applicable terms. Not CC0.",
        "limitations": [
            "Airport experience, not the prior airline satisfaction label.",
            "RESPNUM is year-scoped, not a cross-year person identifier.",
            "RUNID is survey administration/distribution session; dependencies may remain.",
            "Download access does not by itself validate a model, sampling design, or future population.",
        ],
    }
    (out / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/external/sfo"))
    parser.add_argument(
        "--proxy", help="Optional user-configured HTTP proxy; never logged in the manifest"
    )
    parser.add_argument("--offline", action="store_true", help="Validate existing files only")
    args = parser.parse_args()
    result = fetch_and_audit(args.out, proxy=args.proxy, offline=args.offline)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
