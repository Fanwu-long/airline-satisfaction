# Security and responsible disclosure

This is an offline research repository, not a hosted prediction service. This policy sets
handling expectations; it is not a security audit, a promise of continuous monitoring,
an incident-response SLA, or a guarantee that a model or dependency is safe.

## Scope and version status

Reports about the current research code, dependency exposure, unsafe artifact handling,
or accidental disclosure of data or credentials are relevant. The `2.0.0` research release is the current review target. Historical competition releases, including `v1.0.0`,
and the old snapshot at commit `a39253c` are retained for reference, not an actively
supported production service. No ongoing security-backport commitment is made for them.

See [maintenance policy](<MAINTENANCE.md>) for review boundaries. Python requirements are
defined by [project metadata](<pyproject.toml>); this document does not add a support matrix.

## Report privately

Do not open a public issue containing exploit details, credentials, private paths, survey
rows or person-level predictions. On GitHub, use **Security → Advisories → Report a
vulnerability** if private reporting is available. This policy does not assert that the
setting is enabled or continuously monitored.

If that option is unavailable, use a private contact channel the owner has explicitly
published, if any. Otherwise, open a blank issue only to ask for a private contact route.
Do not include the affected input, detailed reproduction or attachments in that request.
The package metadata's GitHub no-reply address is not a reporting inbox. No reply or
fix deadline is promised. Coordinate disclosure privately before sharing details.

A useful initial report contains:

- the affected commit/version, component and dependency versions;
- a short impact description and whether exposure is local or requires untrusted input;
- minimal reproduction using fictional inputs, with secrets and identifiers removed;
- the locations of affected outputs, described without copying sensitive contents;
- any mitigation already taken, and whether a private evidence exchange is needed.

If a credential has been exposed, revoke or rotate it at its issuer promptly. Deleting a
file or editing an issue does not remove copies in Git history, logs, caches or forks.
Coordinate any further remediation without reposting the exposed value.

## Safe data and artifact handling

- Use anonymized aggregates or hand-written fictional records for debugging. Do not share
  raw experimental data, real survey rows, respondent/survey IDs, RUNID values, hashed
  row identifiers, free-text answers, private split manifests or per-person predictions.
  Removing a name or hashing an ID is not enough to make a questionnaire anonymous.
- Keep downloaded survey data and full run artifacts local in ignored locations. Review
  the staged diff, release archives, notebook outputs, logs and screenshots before upload;
  ignore rules alone do not protect a file that was already tracked.
- Never load an untrusted pickle, joblib file or model checkpoint. Such formats can execute
  code or use unsafe deserialization paths. Source hashes establish identity, not safety
  or authorization. Review provenance and use an isolated environment where appropriate.
- Do not commit tokens, environment secrets, proxy credentials or machine-specific
  private paths. Sanitize command output before including it in a report.
- Do not expose a legacy demo or research command as a public service on the assumption
  that this repository supplies authentication, access control or production hardening.

## Third-party rights and research integrity

The [MIT code license](<LICENSE>) does not grant rights to third-party datasets, attachments,
weights or dependencies. Record their source, version/hash, license and redistribution
permission separately. The airline-survey provenance and redistribution terms remain
unresolved; official SFO dataset metadata declares PDDL 1.0, not CC0, and attachment terms
require their own review. See [data provenance](<data/README.md>) and the
[official source manifest](<research/sfo_transfer/source_manifest.json>).

Independent studies must not import legacy competition teachers or pretrained bundles.
Leakage, calibration/test mixing and incorrect research claims should normally use the
research-question form with aggregate evidence; use private reporting if they also expose
sensitive information. Preserve partition isolation and **never retune based on test
results** while fixing an issue. Corrected results need explicit review and provenance,
not an undocumented replacement of the frozen run.
