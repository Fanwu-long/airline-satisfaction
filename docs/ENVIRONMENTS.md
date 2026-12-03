# Environments and reproducibility

## Supported installation contract

[pyproject.toml](../pyproject.toml) declares Python 3.10–3.14 and major-version dependency
bounds. Use an isolated environment. The repository is a source checkout: commands that
refer to examples, protocols, data or reports run from its root; the wheel contains the
Python library and entry points, not survey data or precomputed report assets.

| Installation | Purpose |
|---|---|
| `pip install -e .` | Input-quality CLI, synthetic generation, CatBoost/basic numerical tools |
| `pip install -e ".[research]"` | Add PyTorch and pinned ordinary TabM adapter |
| `pip install -e ".[dev]"` | Tests, pinned Ruff and wheel build tools |
| `pip install -e ".[legacy,api,notebooks]"` | Explicit historical reproduction, not the new study |

For CPU PyTorch, follow the official installation selector, for example:

```bash
python -m pip install "torch>=2.5,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[research,dev]"
```

Install a CUDA-compatible PyTorch build explicitly for GPU runs. No command installs a
GPU driver, changes system proxy settings or silently falls back to a different device.
Controlled `--smoke` defaults to CPU; `--device cpu` / `--device cuda` overrides are recorded
in the effective run configuration. Full frozen configs default to the recorded CUDA
setting for TabM. Device, library versions and hardware can affect numerical results.

## Three distinct claims

1. **Installation compatibility:** the current package and tests work in a supported runtime.
2. **Protocol reproducibility:** the same sources, splits and declared experimental rules are followed.
3. **Bitwise replay:** every model and output is identical to a past execution.

Passing the first does not establish the third. Dependency upgrades are reviewed manually;
never change a completed run's environment record to match a new installation.

The pilot's [observed environment](../research/experience_reliability/environment.txt) is a
historical snapshot, not a portable install lock. Controlled and annual metric JSON include
their recorded package versions and effective configurations. The release QA identifies
actual local and hosted checks. Source hashes protect file identity; model stochasticity,
CPU/GPU kernels and numerical library changes still matter.

## Outputs and safe reruns

Use a new ignored output directory. Completed experiments refuse summary replacement;
private split manifests and per-record predictions are not release assets. Reports can be
rebuilt from a trusted local run and verified sources. An official historical asset whose
hash changes requires a source/version audit, not removal of the check.

The downloader stages new files, validates type/schema and pinned hashes, then publishes
the cache entry without replacing a concurrent writer. Failed attempts do not leave a
half-downloaded file at the final source path. Existing invalid caches are not deleted
or silently replaced. An optional explicit proxy belongs to the user's network setup and
is not persisted in source manifests.

## Legacy artifact warning

Old pickles/joblib bundles are not shipped in v2's tree. Their old scikit-learn runtime is
not covered by the new dependency bounds. The source remains available via Git history;
use a separate environment, review data rights and never load an untrusted serialized model.
No production compatibility or ongoing security backport is promised for the old demo.
