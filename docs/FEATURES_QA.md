# Feature explanation and visual update — verification

This documentation-only update adds no training run and changes no frozen scientific protocol,
model choice, calibration or test score. It reorganizes the two READMEs around functions,
input/output examples, measured advantages and prerequisites.

## Figures

- Four new PNGs: actual input-checker actions, missingness-augmentation NLL, review/error/cost
  accounting, and annual marginal-versus-low-rating LAC coverage.
- The input example is hand-written. Its action labels come from inspect_quality, not a
  pretrained model or a real respondent row. Eligibility is not a prediction or guarantee.
- Plot values come from the committed controlled/annual aggregate JSON. Formula inputs and
  source SHA256 are stored in [claims.json](../reports/figures/readme/claims.json).
- Relative mean-NLL reductions at30% simulated missingness are32.6473% and38.6473% (rounded
 32.6%/38.6% in the overview). This is not an accuracy improvement. Both clean-data costs remain.
- Figures use zero-origin axes and explicitly state cohort, metric, denominator and assumptions.
  Automatic text-bounds checks passed. This does not constitute subjective aesthetic review.

## Checks

- Four added tests compare visual claims to current aggregate metrics, actual example actions,
  the relative-change formula and image/publication contracts.
- Local Markdown rendering in real Chromium passed for English and Chinese at1440px and390px:
  all six local figures loaded, alt text was present and the page had no horizontal overflow.
  This is a local rendering approximation, not a pixel-identical reproduction of GitHub's CSS.
- Documentation link/headline-number checks and the existing320 offline explorer combinations
  remain applicable. Full hostedCI results are linked in the publication PR.
- The session cannot consume image pixels, so no manual image/aesthetic approval is claimed.

## Maintenance

Regenerate with [build_readme_visuals.py](../scripts/build_readme_visuals.py); use its
charts-only option when Playwright/Chromium are unavailable. Do not edit a figure's percentage
without regenerating and checking its source manifest. More screenshots are not evidence of
more features: the feature guide explicitly separates immediately available checks, completed
aggregate reports, data-dependent experiments and unimplemented product behaviour.
