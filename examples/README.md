# Examples

## Sample input

`sample_passengers.csv` contains five synthetic passenger records using the
canonical competition column names. It does not contain data from Kaggle.

## CLI

```bash
airline-satisfaction predict \
  --input examples/sample_passengers.csv \
  --output reports/predictions/examples.csv \
  --model-dir artifacts/model
```

The output has three columns: `id`, `satisfaction` (probability), and
`prediction` (0/1 at the default 0.5 threshold).

## API

```bash
uvicorn api.main:app --port 8000
```

Single record:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d @docs/example_passenger.json
```

CSV upload:

```bash
curl -X POST "http://127.0.0.1:8000/predict/csv" \
  -F "file=@examples/sample_passengers.csv"
```

## Python

```python
from airline_satisfaction.predict import Predictor

predictor = Predictor("artifacts/model")
probabilities = predictor.predict_frame(df)
```
