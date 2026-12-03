# README visuals and provenance

These illustrations add no new experimental result. Their numbers come from the committed
controlled-study and official annual-study aggregate JSON, or from the actual model-free
checker on hand-written example inputs. [claims.json](claims.json) stores the exact values,
relative-change formula inputs, source SHA256 and figure semantics.

| Figure | What is shown | What it is not |
|---|---|---|
| [input_output.png](input_output.png) | Styled rendering of actual checker actions on six fictional examples | Real respondents, model scores or a live inference service |
| [missingness_gain.png](missingness_gain.png) | Three-seed mean selected-probability NLL, clean and30% masked inputs, both models/arms | Accuracy gain, a newly run experiment or a universal ranking |
| [review_tradeoff.png](review_tradeoff.png) | Errors/reviews per total1,000 and assumed cost for two frozen policies | A claim that the gate wins, measured staffing cost or cost-optimal deployment |
| [annual_coverage_gap.png](annual_coverage_gap.png) | SFO LAC marginal vs low-rating-class empirical coverage | Classifier accuracy or subgroup coverage guaranteed by theory |

Regenerate from the clone root using the research/base numerical environment:

```bash
python scripts/build_readme_visuals.py --charts-only
# Full generation also needs playwright and a compatible installed Chromium:
python scripts/build_readme_visuals.py --browser /path/to/chromium
```

The checker illustration uses Playwright only to render static HTML; it does not invoke a
prediction model. A user-provided executable path is optional; no browser is downloaded by
the script. The numerical manifest is tested against its committed source files. Images
use full zero-origin axes, explicit denominators and captions. Plain/augmented bars share
axis ranges; the clean-data cost remains visible. Aesthetic pixel review remains distinct
from numerical, rendering, image-load and clipping checks.
