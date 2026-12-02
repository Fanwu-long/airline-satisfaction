# Verification record

## Numerical evidence

The report builder recomputed quantities from saved predictions and decision masks:

- 816 probability / conformal metric and quantile checks.
- 5,268 decision scalar checks (counts, accepted errors, coverage, review, costs and matched comparisons).
- 576 raw / selected probability metric checks.
- 248 saved-mask consistency checks.

These checks establish internal numerical consistency, not external model validity.
Raw-input mask reconstruction, subgroup membership, prospective costs and per-run record
identity beyond the runner's common ordering are explicitly outside that verification scope.
The source/split hashes and private manifest support the stated split; row-level identifiers
and predictions remain ignored and are not embedded in the public-style report.

## Code and interface

- 202 tests passed in the local installed environment; one pre-existing Starlette/httpx
  deprecation warning. Ruff source checks and formatting passed.
- The installed experience-reliability command and Python module both execute the
  model-free input-quality examples.
- 29 markdown files passed local-link checks. Both README headline NLL/cost values were
  checked against the generated aggregate tables, rather than typed without comparison.
- The real inline report JavaScript executed with a minimal DOM stub across all 320
  scenario/arm/policy/cost combinations. All displayed cards matched their source values.
  96 combinations with undefined accepted error displayed NA / full-review wording.
- HTML structure checks passed: unique IDs, four selectors, inline alt-tagged figures,
  no external script/style libraries. CSP prohibits connections; the report is not a server
  or an inference demo.

## Presentation checks not completed

The current assistant model does not support image input, so no visual inspection of plots
or typography is claimed. An isolated headless Edge attempt returned no DOM output; no
browser layout or real-browser rendering success is asserted. Selector logic was checked
in Node, not a substitute for a browser visual review. Please open evidence.html locally
before publishing and inspect desktop/mobile layout.

## Publication status

Everything is on the local research branch. No GitHub push or main-branch overwrite was
performed. The new research CI job is configured for a future push, not claimed to have run
on GitHub. The retained legacy main remains unchanged.
