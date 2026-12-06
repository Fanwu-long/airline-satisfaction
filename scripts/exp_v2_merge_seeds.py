"""Merge per-seed transformer runs into the stability result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

STABILITY = Path("research/reviewflow/exp_v2/stability.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("artifacts/reviewflow/seeds"))
    args = parser.parse_args()
    rows = []
    for path in sorted(args.dir.glob("transformer_seed*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rule = payload["threshold"].get("crc_rule", payload["threshold"]["primary"])
        test = rule["test"]
        budget = payload["review_budget"]["test"][2]
        rows.append(
            {
                "seed": payload["model"].get("seed"),
                "rule": "crc" if "crc_rule" in payload["threshold"] else "point",
                "tau": test["tau"],
                "coverage": test["coverage"],
                "accepted_error": test["accepted_error"],
                "wilson_upper": test["error_wilson95"][1] if test["error_wilson95"] else None,
                "capture_at_20pct": budget["confidence_capture"],
            }
        )
    if not rows:
        raise SystemExit("no seed results found")
    summary = {}
    for key in ("tau", "coverage", "accepted_error", "wilson_upper", "capture_at_20pct"):
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = {
            "mean": round(float(np.mean(values)), 4),
            "sd": round(float(np.std(values, ddof=1)), 4) if len(values) > 1 else 0.0,
            "range": [round(float(np.min(values)), 4), round(float(np.max(values)), 4)],
        }
    payload = json.loads(STABILITY.read_text(encoding="utf-8"))
    payload["training_seeds"] = rows
    payload["training_summary"] = summary
    STABILITY.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"rows": rows, "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
