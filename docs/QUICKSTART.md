# ReviewFlow quick start

Install only the workbench extra:

```bash
python -m pip install -e ".[reviewflow]"
python -m reviewflow serve
```

Open http://127.0.0.1:8765 and use the hand-written demo. No dataset download or training is required.

To import the committed four-label example from another terminal:

```bash
curl -F "file=@examples/reviewflow_scores.csv" -F "name=Example scores" -F "policy_json={\"confidence_threshold\":0.85,\"review_capacity\":2}" http://127.0.0.1:8765/api/batches/csv
```

The `policy_json` field is the only place a policy applies to an import; `examples/reviewflow_policy.json` shows the file format and is unrelated to the frozen benchmark tau 0.685.

Then review one queued record in the browser and download the decision CSV and event JSON. The event file can be checked with:

```bash
python -m reviewflow replay --events path/to/reviewflow-events.json
```

`replay` rebuilds the recorded state transitions. It does not prove that a person was correct.
