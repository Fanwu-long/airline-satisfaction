# Official airport surveys: SFO 2016 -> 2017

A separate annual airport-experience task, not the old airline label transplanted to new data.
Official DataSF CSVs, metadata and both questionnaire codebooks have been downloaded and
verified. Earlier403 failures are preserved in the [access history](../experience_reliability/EXTERNAL_DATA_AUDIT.md).

## Read first

- [Results and limitations (中文)](results/REPORT.zh-CN.md)
- [Pre-run protocol](PROTOCOL.md) and [configuration](protocol.json)
- [Source URLs / SHA256 / declared license](source_manifest.json)
- [Data and split audit](data_audit.json)
- [Verified aggregate metrics](results/metrics.json), [comparison table](results/comparison.csv)

## Source and label

DataSF publishes the [2016 survey](https://data.sf.gov/d/t3vr-buhp) and
[2017 survey](https://data.sf.gov/d/nnh5-5rwz), with official annual codebooks.
The dataset metadata declares [PDDL1.0](https://opendatacommons.org/licenses/pddl/1.0/),
not CC0. Retain attribution and provenance; do not infer that every attached third-party
asset necessarily shares dataset rights. Raw files stay in ignored data/external/sfo.

Q7ALL measures SFO Airport as a whole:1=Unacceptable,5=Outstanding; the intermediate
codes have no verbal anchors. The study defines1..3 as low overall rating, not an official
category named dissatisfied. 0/Blank labels and6 not-applicable labels are excluded.
Only the14 shared Q7 component ratings and their distinct blank/not-applicable flags
enter models; no comments, overall subscales, recommendation score, identity or weight.

The 2016 records are partitioned by administration RUNID into fit/tune/probability-calibration/
conformal-calibration. All valid2017 total ratings are held out. Source dates are not
fully comparable, so this is an annual transfer, not a trustworthy day-by-day forecast.
Weights are used for secondary evaluation only; a complete official sampling-variance design
was not supplied. Repeated real people across years cannot be identified by generated record IDs.

## Reproduce

```bash
# No proxy by default; optionally pass your own --proxy URL if required by your network.
python -m airline_satisfaction.research.cli fetch-sfo --out data/external/sfo
python -m airline_satisfaction.research.cli fetch-sfo --offline --out data/external/sfo
python -m airline_satisfaction.research.cli sfo-study --out artifacts/my_sfo_run
python -m airline_satisfaction.research.cli sfo-report --run artifacts/my_sfo_run --out reports/my_sfo_report
```

The download helper never starts a proxy or logs its URL. Existing files are validated, not
silently overwritten. Training validates the fixed CSV hashes. An existing completed output
run is refused; use a new path. Report rebuilding reloads official source rows and verifies
record identity, groups, weights, masks, metrics, quantiles and per-class coverage.

No synthetic record is used in this study. The [synthetic mechanism track](../synthetic_mechanisms/README.md)
is a separate reproducible test fixture, never a replacement for the annual validation.
