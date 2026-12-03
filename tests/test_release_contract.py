from __future__ import annotations

import json
from pathlib import Path

from airline_satisfaction import __version__

ROOT = Path(__file__).resolve().parents[1]


def test_version_and_frozen_notebook_publication_contract():
    assert f'version = "{__version__}"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    notebook = json.loads((ROOT / "notebooks/01_eda.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        assert not cell.get("outputs")
        assert cell.get("execution_count") is None
        assert "df.head(" not in "".join(cell.get("source", []))


def test_no_legacy_weights_required_by_container():
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert 'ENTRYPOINT ["experience-reliability"]' in docker
    assert "COPY artifacts/model" not in docker
    assert "USER 10001:10001" in docker
