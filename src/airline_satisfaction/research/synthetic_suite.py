"""Export a small paired synthetic-mechanism suite; not observed passenger data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .data import FEATURES
from .synthetic import TARGET, generate_survey


def build_suite(out: Path) -> dict:
    out = Path(out)
    if out.exists():
        raise FileExistsError("Refusing to overwrite an existing synthetic suite")
    out.mkdir(parents=True, exist_ok=False)
    configs = [
        ("train", 5000, 20261208, "reference", "none"),
        ("validation", 1500, 20261209, "reference", "none"),
    ]
    for regime, seed in [("reference", 20261210), ("shifted", 20261211)]:
        for missingness in ["none", "MCAR", "MAR", "MNAR"]:
            configs.append(
                (f"test_{regime}_{missingness.lower()}", 1500, seed, regime, missingness)
            )
    entries = []
    unique_ids = set()
    for name, count, seed, regime, missingness in configs:
        frame, metadata = generate_survey(count, seed, regime, missingness, 0.30)
        # Audit/oracle/provenance columns are explicitly retained in CSV but NEVER in feature_columns.
        csv_path, meta_path = out / f"{name}.csv", out / f"{name}.json"
        frame.to_csv(csv_path, index=False)
        meta_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
        unique_ids.update(frame.synthetic_id)
        entries.append(
            {
                "name": name,
                "rows": len(frame),
                "seed": seed,
                "regime": regime,
                "missingness": missingness,
                "actual_missing_rate": metadata["actual_rate"],
                "positive_rate": float(frame[TARGET].mean()),
                "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                "metadata_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
            }
        )
    manifest = {
        "suite": "mechanistic-survey-suite-v1",
        "is_synthetic": True,
        "not_external_validation": True,
        "source_data_used": False,
        "llm_labels_used": False,
        "feature_columns": FEATURES,
        "target": TARGET,
        "csv_rows_total_including_paired_versions": sum(e["rows"] for e in entries),
        "unique_simulation_ids": len(unique_ids),
        "files": entries,
        "usage": [
            "Train on train only; tune on validation only.",
            "Four masks share complete features and labels within each test regime; they are paired conditions, not independent cohorts.",
            "Reference/shifted data-generating regimes are hand-specified, not learned from SFO or Kaggle.",
            "Exclude true_probability and all provenance/audit/target columns from model inputs; use exactly feature_columns.",
            "Never merge this suite with official survey validation or call it real passengers.",
        ],
    }
    (out / "suite_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/synthetic_suite_v1"))
    args = parser.parse_args()
    manifest = build_suite(args.out)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
