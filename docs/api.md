# HTTP API

> **Historical competition-era documentation.** This page describes the retained legacy
> pipeline, not the independent reliability study. Its scores, target direction and
> provenance claims must not be transferred to the new study.
> See [research entry](../research/experience_reliability/README.md) and
> [legacy scope notes](legacy/INDEX.md).

This optional historical service is not the v2 research interface. Install `.[legacy,api]`
and obtain/fit a trusted compatible bundle separately; no model is included in the v2 tree.
Responses shown below are illustrative, not a model score for the hand-written example.
Build a legacy model first:

```bash
airline-satisfaction train --model catboost
airline-satisfaction export
```

Then start the server:

```bash
uvicorn api.main:app --port 8000
```

Interactive documentation is available at <http://127.0.0.1:8000/docs>.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/` | Service name and links |
| GET | `/health` | Liveness and loaded model name |
| GET | `/model` | Model metadata and feature list |
| POST | `/predict` | Score one passenger (JSON) |
| POST | `/predict/batch` | Score up to a few thousand passengers (JSON) |
| POST | `/predict/csv` | Upload a CSV and download predictions |

## Single prediction

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d @docs/example_passenger.json
```

```json
{
  "satisfaction_probability": 0.42,
  "satisfied": false,
  "threshold": 0.5,
  "model": "catboost"
}
```

Field names are the snake_case versions of the competition columns; the full list is
in [the data dictionary](data_dictionary.md). All ratings accept 0–5, delays must be
non-negative, and `travel_class` is one of `Eco`, `Eco Plus`, `Business`.

## Batch JSON

```json
{
  "passengers": [
    {"age": 47, "flight_distance": 1234, "...": "..."},
    {"age": 52, "flight_distance": 3500, "...": "..."}
  ]
}
```

The response contains one prediction object per input record.

## CSV upload

```bash
curl -X POST "http://127.0.0.1:8000/predict/csv" \
  -F "file=@examples/sample_passengers.csv" \
  -o predictions.csv
```

The input must use the competition column names (case-sensitive). The response is a
CSV with `id,satisfaction,prediction`.

## Errors

| Status | Meaning |
| ---: | --- |
| 400 | Invalid CSV, empty file, or missing feature columns |
| 422 | Request body does not match the schema |
| 503 | Model bundle is missing or cannot be loaded |

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `AIRLINE_MODEL_DIR` | `artifacts/model` | Directory containing `feature_builder.joblib`, the model file, and `metadata.json` |
