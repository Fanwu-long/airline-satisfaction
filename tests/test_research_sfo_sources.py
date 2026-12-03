from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from airline_satisfaction.research.sfo_sources import DATASET_IDS, fetch_and_audit, validate_file


def test_metadata_identity_and_license_checked(tmp_path):
    path = tmp_path / "metadata_2017.json"
    payload = {
        "id": DATASET_IDS[2017],
        "name": "2017 SFO Customer Survey",
        "licenseId": "PDDL",
        "description": "fixture " * 20,
        "metadata": {},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert validate_file(path)["id"] == "nnh5-5rwz"
    payload["id"] = "different"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        validate_file(path)
    payload["id"] = DATASET_IDS[2017]
    payload["licenseId"] = "unknown"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="license"):
        validate_file(path)


def test_offline_mode_never_calls_network_and_preserves_bad_cache(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Network command must not run")

    monkeypatch.setattr("airline_satisfaction.research.sfo_sources.subprocess.run", forbidden)
    with pytest.raises(FileNotFoundError):
        fetch_and_audit(tmp_path / "empty", offline=True)
    dest = tmp_path / "bad"
    dest.mkdir()
    path = dest / "metadata_2016.json"
    path.write_text("not a valid cached document", encoding="utf-8")
    with pytest.raises(ValueError):
        fetch_and_audit(dest, offline=True)
    assert path.read_text() == "not a valid cached document"


@pytest.mark.parametrize("exit_code", [0, 28])
def test_interrupted_or_invalid_download_leaves_no_cached_file(tmp_path, monkeypatch, exit_code):
    def download(args, **kwargs):
        target = Path(args[args.index("--output") + 1])
        target.write_bytes(b"not JSON " * 20)
        return SimpleNamespace(returncode=exit_code)

    monkeypatch.setattr("airline_satisfaction.research.sfo_sources.shutil.which", lambda _: "curl")
    monkeypatch.setattr("airline_satisfaction.research.sfo_sources.subprocess.run", download)
    with pytest.raises((ValueError, RuntimeError)):
        fetch_and_audit(tmp_path)
    assert list(tmp_path.iterdir()) == []
