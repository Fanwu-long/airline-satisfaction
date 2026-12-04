from __future__ import annotations

import argparse
import json
import sys

import pytest

from reviewflow import cli


def run_cli(monkeypatch, capsys, argv: list[str], stubs: dict[str, object] | None = None) -> str:
    monkeypatch.setattr(sys, "argv", ["reviewflow", *argv])
    for name, module in (stubs or {}).items():
        module.__dict__[name] = module.__dict__.get(name)
    cli.main()
    return capsys.readouterr().out


def test_replay_subcommand_is_reachable(monkeypatch, capsys, tmp_path):
    events = [
        {"event": "batch_created", "item_id": None, "payload": {"review_capacity": 1}},
        {
            "event": "review_approve",
            "item_id": "a",
            "payload": {
                "previous_revision": 0,
                "revision": 1,
                "predicted_label": "x",
                "final_label": "x",
            },
        },
    ]
    path = tmp_path / "events.json"
    path.write_text(json.dumps(events), encoding="utf-8")
    output = run_cli(monkeypatch, capsys, ["replay", "--events", str(path)])
    assert '"review_capacity": 1' in output


def test_report_subcommand_is_reachable(monkeypatch, capsys, tmp_path):
    from dataclasses import asdict

    from reviewflow.engine import Policy, plan_batch
    from reviewflow.store import SQLiteStore

    db = tmp_path / "state.sqlite3"
    store = SQLiteStore(db)
    labels = ["alpha", "beta"]
    policy = Policy(confidence_threshold=0.8, review_capacity=1)
    records = [{"id": "a", "text": "t", "scores": {"alpha": 0.9, "beta": 0.1}}]
    batch = store.create_batch(
        "cli", labels, {"id": "m"}, asdict(policy), plan_batch(labels, records, policy)
    )
    output = run_cli(monkeypatch, capsys, ["report", "--db", str(db), "--batch", batch["id"]])
    assert batch["id"] in output
    assert "selected_queue_agreement" in output


def test_verify_subcommand_is_reachable(monkeypatch, capsys):
    output = run_cli(monkeypatch, capsys, ["verify"])
    assert '"consistent": true' in output


def test_invalid_policy_file_fails_at_startup(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"confidence_threshold": 1.5}), encoding="utf-8")
    parser = argparse.ArgumentParser()
    with pytest.raises(SystemExit):
        cli.load_policy_file(path, parser)


def test_unknown_policy_field_fails_at_startup(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"unknown_field": 1}), encoding="utf-8")
    parser = argparse.ArgumentParser()
    with pytest.raises(SystemExit):
        cli.load_policy_file(path, parser)
