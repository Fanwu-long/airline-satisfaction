# Release QA — v2.0.0

## Local checks

- A fresh Python 3.10.22 virtual environment installed the base package plus dev tools,
  with no legacy dependencies or PyTorch. The model-free example and 198 core research
  tests passed; pip check found no broken requirements. TabM is a separate extra.
- The recorded Python 3.14 research environment passed 237 full tests (including legacy/API
  and TabM) with one pre-existing Starlette/httpx warning. Frozen scientific results were
  not replaced by the release smoke run.
- The controlled four-arm smoke completed on CPU in a new ignored directory. Both the
  default module and named research command select research, not the legacy pipeline.
- Real Chromium checks at 1440px and 390px widths passed: images loaded, selectors changed
  values, all-review cases displayed NA, no JavaScript errors or horizontal overflow,
  and no HTTP(S) requests from the offline report.
- The aggregate-only preview is a real browser capture. The assistant cannot inspect
  image pixels in this session; manual aesthetic review is not claimed.
- Notebook outputs and raw-row previews were removed from the current tree. Legacy model
  binaries were untracked, not deleted locally or expunged from public history. The original
  v1.0.0 tag target remains 2b0a806; pre-research snapshot a39253c remains in history.
- Study QA records retain numerical verification. The release audit checks the current
  Git index, not already-public history.

## Hosted verification

CI builds/installs a wheel on Linux/Python 3.10 and Windows/Python 3.14, executes the full
CPU suite on Linux/Python 3.12 with no skipped tests, and builds/runs the non-root CPU Docker
image. Run URLs and outcomes are recorded in the GitHub release after completion;
configuration alone does not prove success.

Candidate [CI run 47080294319](https://github.com/Fanwu-long/airline-satisfaction/actions/runs/47080294319)
has completed the Linux/Python 3.10 wheel/core job, the Linux/Python 3.12 full suite and
the CPU container smoke successfully. Windows/Python 3.14 was still running at this
checkpoint; consult the run for its final status. No local Docker engine was used.
No PyPI publication or hosted inference deployment is part of this release.

## Limits carried into the release

This remains research, not production. Data rights differ from the MIT code license.
Official SFO yearly surveys define another target, and synthetic records are fictional.
Neither study establishes future-year, subgroup, causal-service or business-return
promises. Read the protocols, reports, security policy and maintenance checklist.
