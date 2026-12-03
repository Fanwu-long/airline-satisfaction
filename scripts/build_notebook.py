"""Build the executed EDA notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "01_eda.ipynb"


def md(text: str) -> str:
    return text.replace("`", chr(96))


def code(text: str) -> str:
    return text.replace("`", chr(96))


nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {"display_name": "Python (airline)", "language": "python", "name": "airline"},
    "language_info": {"name": "python", "version": "3.12"},
}

cells = []
cells.append(
    nbf.v4.new_markdown_cell(
        md(
            """# Airline passenger satisfaction — exploratory analysis

**Kaggle Playground S6E10** · 699,635 training rows · ROC AUC

This notebook is the narrative companion to the `airline_satisfaction` package. It
loads the competition data through the same validated loader used for training and
regenerates the figures in `reports/figures`.

The goal is not to repeat the modelling notebook, but to answer three questions:

1. Which survey dimensions separate satisfied and dissatisfied passengers?
2. How strong is the signal in the raw data, and where does it saturate?
3. Why does the original Invistico dataset add information?
"""
        )
    )
)
cells.append(
    nbf.v4.new_code_cell(
        code(
            """from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

from airline_satisfaction.config import TARGET
from airline_satisfaction.data import load_competition_data
from airline_satisfaction import plots

plt.rcParams["figure.dpi"] = 110

ROOT = Path.cwd().resolve()
if not (ROOT / "data").exists():
    ROOT = ROOT.parent
os.chdir(ROOT)

dataset = load_competition_data("data")
df = dataset.train
print(f"train: {df.shape}  test: {dataset.test.shape}")
print(f"positive rate: {df[TARGET].mean():.4f}")
df.dtypes.astype(str).value_counts().rename("column_count")"""
        )
    )
)
cells.append(
    nbf.v4.new_markdown_cell(
        md(
            """## 1. Class balance and customer segments

The target is moderately imbalanced (44.4% satisfied). The segment view already
shows a large gap: loyal business travellers are much more likely to be satisfied
than disloyal personal travellers.
"""
        )
    )
)
cells.append(
    nbf.v4.new_code_cell(
        code(
            """path = plots.plot_target_balance(df, "reports/figures/01_target_balance.png")
display(Image(path))"""
        )
    )
)
cells.append(
    nbf.v4.new_markdown_cell(
        md(
            """## 2. Every service rating is monotone

The 13 survey ratings are the strongest raw signal. The dashed line is the overall
satisfaction rate; the bars show the rate for each rating value. Ratings of 0–2 are
almost always dissatisfied, while 4–5 are mostly satisfied. The relationship is
strong but not deterministic — this is why the model still has room to improve.
"""
        )
    )
)
cells.append(
    nbf.v4.new_code_cell(
        code(
            """path = plots.plot_service_ratings(df, "reports/figures/02_service_ratings.png")
display(Image(path))"""
        )
    )
)
cells.append(
    nbf.v4.new_markdown_cell(
        md(
            """## 3. Age, distance, and delay

Age and flight distance shift the distribution only slightly. Delay is much more
dramatic: satisfaction falls sharply once departure delay exceeds ~30 minutes, and
long delays are almost entirely dissatisfied.
"""
        )
    )
)
cells.append(
    nbf.v4.new_code_cell(
        code(
            """path = plots.plot_numeric_distributions(df, "reports/figures/03_numeric_distributions.png")
display(Image(path))

path = plots.plot_delay_effect(df, "reports/figures/05_delay_effect.png")
display(Image(path))"""
        )
    )
)
cells.append(
    nbf.v4.new_markdown_cell(
        md(
            """## 4. Correlation structure

The ratings are positively correlated with each other and with satisfaction, but
none is close to a perfect predictor. This is a tabular problem where interactions
and non-linearities matter, which is why gradient-boosted trees are a good fit.
"""
        )
    )
)
cells.append(
    nbf.v4.new_code_cell(
        code(
            """path = plots.plot_correlation(df, "reports/figures/04_correlation.png")
display(Image(path))"""
        )
    )
)
cells.append(
    nbf.v4.new_markdown_cell(
        md(
            """## 5. What the models add

The raw features saturate around **0.9587 OOF AUC**. The two external-data ideas in
this project add the rest:

* `orig_rate__*` — smoothed target rates from the original Invistico survey;
* `ogp_lgb` — predictions of a teacher trained only on that original survey.

Because the original rows are disjoint from the competition rows, both features are
leakage-free with respect to the competition target.
"""
        )
    )
)
cells.append(
    nbf.v4.new_code_cell(
        code(
            """metrics_dir = Path("artifacts/metrics")
rows = []
if metrics_dir.exists():
    for path in sorted(metrics_dir.glob("*.json")):
        if path.name == "all_models.json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "auc" in payload:
            rows.append(
                {
                    "model": payload.get("model", path.stem),
                    "oof_auc": round(payload["auc"], 6),
                    "log_loss": round(payload.get("log_loss", float("nan")), 5),
                    "brier": round(payload.get("brier", float("nan")), 5),
                    "ece": round(payload.get("ece", float("nan")), 5),
                }
            )
results = pd.DataFrame(rows).sort_values("oof_auc", ascending=False)
results"""
        )
    )
)
cells.append(
    nbf.v4.new_code_cell(
        code(
            """if metrics_dir.exists():
    path = plots.plot_model_comparison(metrics_dir, "reports/figures/06_model_comparison.png")
    display(Image(path))"""
        )
    )
)
cells.append(
    nbf.v4.new_markdown_cell(
        md(
            """## 6. Ranking quality and calibration

ROC AUC is the competition metric, so ranking quality is the priority. The
calibration curve is still informative: the stack tracks the diagonal closely, which
means its probabilities can be used as rough risk scores after a light calibration
step.
"""
        )
    )
)
cells.append(
    nbf.v4.new_code_cell(
        code(
            """y = dataset.y
if (Path("artifacts") / "oof").exists():
    try:
        path = plots.plot_roc_calibration(y, "artifacts", "reports/figures/08_roc_calibration.png")
        display(Image(path))
    except FileNotFoundError as exc:
        print(exc)"""
        )
    )
)
cells.append(
    nbf.v4.new_markdown_cell(
        md(
            """## 7. Takeaways

* The survey ratings carry most of the raw signal; delay is the strongest
  non-rating feature.
* The raw table alone plateaus around 0.9587. The external survey adds ~0.002 AUC
  when used as smoothed rates plus a teacher, without touching competition labels.
* CatBoost's native categorical handling of repeated flight distances is worth
  ~0.0006 AUC over a one-hot LightGBM.
* The final gain comes from diversity: a fold-wise stack of LightGBM, XGBoost, and
  CatBoost, then a larger public-OOF stack for the competition submission.

See `docs/methodology.md` and `docs/results.md` for the full protocol and the
rejected experiments.
"""
        )
    )
)

nb["cells"] = cells
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
