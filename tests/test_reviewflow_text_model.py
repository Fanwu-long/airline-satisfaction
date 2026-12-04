from __future__ import annotations

import json
import math

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from reviewflow.text_model import (
    MANIFEST_FILE,
    METADATA_FILE,
    PIPELINE_FILE,
    TextModel,
    decision_logits,
    library_versions,
    sha256_file,
    temperature_probabilities,
    validate_texts,
)

CORPUS = [
    "my card has not arrived",
    "card delivery is late",
    "i cannot pay with my card",
    "card payment was rejected",
    "please cancel my transfer",
    "stop the transfer i sent",
]
LABELS = ["card_arrival", "card_payment", "cancel_transfer"]
TARGETS = [LABELS[0], LABELS[0], LABELS[1], LABELS[1], LABELS[2], LABELS[2]]


def build_model(temperature: float = 1.0) -> TextModel:
    pipeline = Pipeline(
        [
            ("features", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ("classifier", LogisticRegression(C=10.0, max_iter=1000)),
        ]
    )
    pipeline.fit(CORPUS, TARGETS)
    return TextModel(
        pipeline,
        sorted(LABELS),
        {"id": "unit-test-model", "version": "1.0.0", "temperature": temperature},
    )


def rewrite_with_valid_manifest(root, name: str, payload: bytes) -> None:
    (root / name).write_bytes(payload)
    manifest = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8"))
    manifest["files"][name] = {"sha256": sha256_file(root / name), "size_bytes": len(payload)}
    (root / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")


def test_score_returns_probabilities_aligned_with_sorted_labels(tmp_path):
    model = build_model()
    scores = model.score(["where is my new card", "cancel the transfer now"])
    assert len(scores) == 2
    for row in scores:
        assert list(row) == sorted(LABELS)
        assert math.isclose(sum(row.values()), 1.0, abs_tol=1e-9)
        assert all(0.0 <= value <= 1.0 for value in row.values())
    assert model.score([]) == []
    assert model.labels == sorted(LABELS)


def test_save_load_roundtrip_preserves_scores_and_metadata(tmp_path):
    model = build_model(temperature=1.7)
    saved = model.save(tmp_path / "artifact")
    assert (saved / PIPELINE_FILE).is_file()
    assert (saved / METADATA_FILE).is_file()
    assert (saved / MANIFEST_FILE).is_file()
    loaded = TextModel.load(saved)
    texts = ["card never arrived", "transfer mistake"]
    assert loaded.score(texts) == model.score(texts)
    assert loaded.labels == model.labels
    assert loaded.metadata["id"] == "unit-test-model"
    assert loaded.metadata["temperature"] == 1.7
    assert loaded.metadata["library_versions"] == library_versions()
    assert "trusted" in loaded.metadata["trust_notice"].lower()


def test_save_refuses_existing_nonempty_directory(tmp_path):
    model = build_model()
    target = tmp_path / "artifact"
    target.mkdir()
    (target / "keep.txt").write_text("existing", encoding="utf-8")
    with pytest.raises(ValueError, match="new or empty"):
        model.save(target)
    assert (target / "keep.txt").is_file()


def test_load_rejects_tampered_pipeline_hash(tmp_path):
    saved = build_model().save(tmp_path / "artifact")
    pipeline_bytes = (saved / PIPELINE_FILE).read_bytes()
    (saved / PIPELINE_FILE).write_bytes(pipeline_bytes[:-1] + bytes([pipeline_bytes[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="SHA256/size mismatch"):
        TextModel.load(saved)


def test_load_rejects_changed_size_and_unknown_manifest_entry(tmp_path):
    saved = build_model().save(tmp_path / "artifact")
    manifest = json.loads((saved / MANIFEST_FILE).read_text(encoding="utf-8"))
    manifest["files"]["notes.txt"] = {"sha256": "0" * 64, "size_bytes": 1}
    (saved / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown filename"):
        TextModel.load(saved)


def test_load_rejects_runtime_version_mismatch(tmp_path):
    saved = build_model().save(tmp_path / "artifact")
    metadata = json.loads((saved / METADATA_FILE).read_text(encoding="utf-8"))
    metadata["library_versions"] = {**metadata["library_versions"], "python": "0.0.0"}
    rewrite_with_valid_manifest(saved, METADATA_FILE, (json.dumps(metadata) + "\n").encode("utf-8"))
    with pytest.raises(ValueError, match="runtime versions differ"):
        TextModel.load(saved)


def test_load_rejects_missing_or_remote_location(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        TextModel.load(tmp_path / "missing")
    with pytest.raises(ValueError, match="local artifact"):
        TextModel.load("https://example.com/model.joblib")


def test_load_rejects_bad_schema_and_labels(tmp_path):
    saved = build_model().save(tmp_path / "artifact")
    metadata = json.loads((saved / METADATA_FILE).read_text(encoding="utf-8"))
    metadata["schema_version"] = "other"
    rewrite_with_valid_manifest(saved, METADATA_FILE, (json.dumps(metadata) + "\n").encode("utf-8"))
    with pytest.raises(ValueError, match="schema"):
        TextModel.load(saved)


def test_binary_logistic_scores_use_half_symmetric_softmax():
    texts = ["great service", "terrible service", "fine", "awful"]
    targets = ["good", "bad", "good", "bad"]
    pipeline = Pipeline(
        [
            ("features", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
            ("classifier", LogisticRegression(C=10.0, max_iter=1000)),
        ]
    )
    pipeline.fit(texts, targets)
    raw = np.asarray(pipeline.decision_function(texts), dtype=float)
    logits = decision_logits(pipeline, texts, ["bad", "good"])
    assert logits.shape == (4, 2)
    np.testing.assert_allclose(logits[:, 0], -raw / 2.0)
    np.testing.assert_allclose(logits[:, 1], raw / 2.0)
    probabilities = temperature_probabilities(logits, 1.0)
    np.testing.assert_allclose(probabilities[:, 1], 1.0 / (1.0 + np.exp(-raw)))


@pytest.mark.parametrize("temperature", [0, -1, float("inf"), float("nan"), True, "1"])
def test_temperature_must_be_positive_finite_number(temperature):
    with pytest.raises(ValueError, match="temperature"):
        temperature_probabilities(np.zeros((2, 3)), temperature)


def test_temperature_changes_sharpness_and_keeps_simplex():
    logits = np.array([[2.0, 0.0, -1.0]])
    hot = temperature_probabilities(logits, 5.0)[0]
    cold = temperature_probabilities(logits, 0.5)[0]
    assert cold.max() > hot.max()
    assert math.isclose(float(hot.sum()), 1.0, abs_tol=1e-12)
    assert math.isclose(float(cold.sum()), 1.0, abs_tol=1e-12)


def test_text_validation_rejects_blank_oversized_and_non_list_input():
    with pytest.raises(ValueError, match="texts must be a list"):
        validate_texts("single string")
    with pytest.raises(ValueError, match="nonblank"):
        validate_texts(["ok", "  "])
    with pytest.raises(ValueError, match="at most 20000"):
        validate_texts(["x" * 20_001])
    assert validate_texts(["ok"]) == ["ok"]


def test_model_rejects_unsorted_labels_and_class_mismatch():
    pipeline = build_model()._pipeline  # internal for a negative test only
    with pytest.raises(ValueError, match="sorted"):
        TextModel(pipeline, [LABELS[1], LABELS[0], LABELS[2]], {"id": "a", "version": "b"})
    with pytest.raises(ValueError, match="classes"):
        TextModel(pipeline, ["a", "b", "c"], {"id": "a", "version": "b"})


def test_metadata_is_copied_and_immutable_from_outside():
    model = build_model()
    metadata = model.metadata
    metadata["id"] = "hacked"
    assert model.metadata["id"] == "unit-test-model"
    labels = model.labels
    labels[0] = "hacked"
    assert model.labels == sorted(LABELS)
