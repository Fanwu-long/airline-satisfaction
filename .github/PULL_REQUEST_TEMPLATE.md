## Summary and scope

<!-- Link the related issue if any. Name the affected track and commit/version. Say
whether protocol, dependencies/environment, results, or presentation changed. -->

## Evidence and verification

<!-- List commands, Python/dependency versions, outcomes, and checks not run. If results
change, link the protocol/config and reviewed before/after aggregates and QA. Distinguish
local tests/smoke, hosted CI, container checks, visual review, and a full rerun. -->

## Review checklist

- [ ] I checked the diff, logs and attachments: no raw data, real survey rows, IDs
      (including RUNID or hashed IDs), private split manifests, per-person predictions,
      secrets, or downloaded weights. New assets have documented rights, if applicable.
- [ ] If research changed, I kept partitions separate and did not tune on test results.
      Any protocol change is explicitly versioned and proposed for review; frozen runs
      were not silently overwritten.
- [ ] I described any dependency change and its compatibility checks for manual review.
