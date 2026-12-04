from pathlib import Path

import numpy as np

from reviewflow.benchmark import protocol_body_digest, temperature_probabilities
from reviewflow.text_model import temperature_probabilities as shared_temperature


def test_protocol_status_line_does_not_change_body_digest():
    original = "Status: old\nBody stays.\n"
    renamed = "Status: new\nBody stays.\n"
    assert protocol_body_digest(original) == protocol_body_digest(renamed)
    assert protocol_body_digest(original) != protocol_body_digest("Status: old\nBody changes.\n")


def test_temperature_paths_match():
    logits = np.array([[3.0, 1.0, -4.0], [80.0, -80.0, 0.0]])
    np.testing.assert_allclose(
        temperature_probabilities(logits, 0.7), shared_temperature(logits, 0.7)
    )


def test_protocol_file_uses_repository_root():
    path = Path(__file__).parents[1] / "docs/reviewflow/BENCHMARK_PROTOCOL.md"
    digest = protocol_body_digest(path.read_text(encoding="utf-8"))
    assert digest == "5e50048576f415b6703476d36941e1e010ec0c6346d00f8cddd94072b804385f"
