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

## Presentation checks and release update

The initial Edge attempt returned no DOM. The v2 release later completed actual Chromium
checks at 1440px desktop and 390px mobile widths: controls and NA/full-review states worked,
images loaded, there was no horizontal page overflow, JavaScript error or HTTP(S) request.
The release preview is a real aggregate-only capture. Pixel-level aesthetic inspection
is not claimed because the assistant cannot consume images. See [release QA](../../../docs/RELEASE_QA.md).

## Publication status

The scientific run was completed locally before publication. The v2 release candidate is
now tracked through GitHub review and CI, without rewriting legacy history. Refer to the
[release QA](../../../docs/RELEASE_QA.md), release page and Actions for the final publication
state; this study record does not equate a CI result with external research validity.
