"""Check local links and a few headline values against generated controlled tables."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = [ROOT / "README.md", ROOT / "README.zh-CN.md"]
    files += list((ROOT / "docs").rglob("*.md"))
    files += list((ROOT / "research").rglob("*.md"))
    files += list((ROOT / "reports/figures/readme").glob("*.md"))
    files += [
        ROOT / "examples/README.md",
        ROOT / "data/README.md",
        ROOT / "notebooks/README.md",
        ROOT / "artifacts/model/README.md",
    ]
    broken = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for target in re.findall(r"[]][(]([^)]+)[)]", text):
            if re.match(r"^(https?://|mailto:|#)", target):
                continue
            target = unquote(target.split("#", 1)[0].strip("<>"))
            sibling = (path.parent / target).resolve()
            base = (
                ROOT
                if path.name in {"RESEARCH.md", "RESEARCH.zh-CN.md"} and not sibling.exists()
                else path.parent
            )
            resolved = (base / target).resolve()
            try:
                resolved.relative_to(ROOT.resolve())
            except ValueError:
                broken.append((str(path.relative_to(ROOT)), target))
                continue
            if not resolved.exists():
                broken.append((str(path.relative_to(ROOT)), target))
    if broken:
        raise AssertionError(f"Broken local documentation links: {broken}")
    public = json.loads(
        (ROOT / "research/experience_reliability/controlled_results/metrics.json").read_text(
            encoding="utf-8"
        )
    )
    for name in ["docs/RESEARCH.md", "docs/RESEARCH.zh-CN.md"]:
        text = (ROOT / name).read_text(encoding="utf-8")
        for arm in public["study"]["arms"]:
            for scenario in ["clean", "missing_30pct"]:
                row = next(
                    r
                    for r in public["tables"]["performance"]
                    if r["arm"] == arm and r["scenario"] == scenario
                )
                assert f"{row['log_loss_mean']:.5f}" in text, (name, arm, scenario)
        costs = public["tables"]["costs"]
        for policy in ["confidence_only", "quality_and_confidence"]:
            row = next(
                r
                for r in costs
                if r["arm"] == "tabm_augmented"
                and r["scenario"] == "missing_30pct"
                and r["policy"] == policy
                and r["review_cost"] == 0.05
            )
            assert f"{row['cost_per_record_mean']:.5f}" in text
    annual = json.loads(
        (ROOT / "research/sfo_transfer/results/metrics.json").read_text(encoding="utf-8")
    )
    for name in ["docs/RESEARCH.md", "docs/RESEARCH.zh-CN.md"]:
        text = (ROOT / name).read_text(encoding="utf-8")
        for row in annual["aggregate"]:
            assert f"{row['roc_auc_mean']:.4f}" in text
            assert f"{row['log_loss_mean']:.5f}" in text
        for model in annual["config"]["models"]:
            runs = [r for r in annual["runs"] if r["model"] == model]
            coverage = sum(
                r["evaluation"]["conformal"]["lac"]["per_class"]["1"]["coverage"] for r in runs
            ) / len(runs)
            assert f"{coverage:.2%}" in text
    print(
        f"Checked {len(files)} markdown files: links resolve; controlled and annual headline values match generated metrics."
    )


if __name__ == "__main__":
    main()
