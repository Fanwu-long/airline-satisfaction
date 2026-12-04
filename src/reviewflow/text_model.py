"""Trusted, explicitly configured local text-model artifacts.

Joblib/pickle can execute code. Hashes detect corruption, not a malicious producer:
only call ``load`` in process for an artifact whose origin you already trust.
There is deliberately no URL loader or browser-upload interface here.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import platform
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.special import softmax

SCHEMA_VERSION = "reviewflow.text-model.v1"
PIPELINE_FILE = "pipeline.joblib"
METADATA_FILE = "metadata.json"
MANIFEST_FILE = "manifest.json"
REQUIRED_FILES = {PIPELINE_FILE, METADATA_FILE}
OPTIONAL_FILES = {"evaluation.json", "evaluation_scores.npz"}
MAX_TEXT_CHARS = 20_000
MAX_BATCH_SIZE = 10_000
MAX_JSON_BYTES = 2_000_000
TRUST_NOTICE = (
    "Trusted local joblib only: loading may execute code. SHA256 verifies file integrity, "
    "not publisher identity, authenticity, or safety. Never load an uploaded or untrusted artifact."
)


def library_versions() -> dict[str, str]:
    """Exact versions are recorded and checked before unpickling."""
    return {
        "python": platform.python_version(),
        **{
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "scikit-learn", "joblib")
        },
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")


def _read_json(path: Path) -> dict:
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError(f"Artifact JSON is too large: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Artifact JSON must be an object: {path.name}")
    return value


def _validate_labels(labels: object) -> list[str]:
    if not isinstance(labels, list) or not 2 <= len(labels) <= 500:
        raise ValueError("labels must contain 2..500 strings")
    if any(not isinstance(label, str) or not label.strip() or len(label) > 200 for label in labels):
        raise ValueError("labels must be nonblank strings of at most 200 characters")
    if len(set(labels)) != len(labels) or labels != sorted(labels):
        raise ValueError("labels must be unique and sorted")
    return list(labels)


def validate_texts(texts: object) -> list[str]:
    if not isinstance(texts, list) or len(texts) > MAX_BATCH_SIZE:
        raise ValueError(f"texts must be a list of at most {MAX_BATCH_SIZE} strings")
    for index, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_CHARS:
            raise ValueError(
                f"texts[{index}] must be nonblank text of at most {MAX_TEXT_CHARS} characters"
            )
    return texts


def decision_logits(pipeline: Any, texts: list[str], labels: list[str]) -> np.ndarray:
    """Return class-aligned logits, including sklearn's binary special case."""
    values = np.asarray(pipeline.decision_function(texts), dtype=float)
    if len(labels) == 2 and values.shape == (len(texts),):
        # sigmoid(z) == softmax([-z/2, z/2])[1], not softmax([-z, z]).
        values = np.column_stack((-values / 2.0, values / 2.0))
    if values.shape != (len(texts), len(labels)) or not np.all(np.isfinite(values)):
        raise ValueError("Pipeline produced invalid class-aligned logits")
    return values


def temperature_probabilities(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError("temperature must be a positive finite number")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a positive finite number")
    values = np.asarray(logits, dtype=float)
    if values.ndim != 2 or values.shape[1] < 2 or not np.all(np.isfinite(values)):
        raise ValueError("logits must be a finite two-dimensional multiclass array")
    # Keep the benchmark and workbench on the same clipped temperature scale.
    scaled = np.clip(values, -60.0, 60.0) / temperature
    if not np.all(np.isfinite(scaled)):
        raise ValueError("Temperature scaling overflowed")
    return softmax(scaled, axis=1)


class TextModel:
    """Local TF-IDF classifier adapter; labels and scores share sorted order."""

    def __init__(self, pipeline: Any, labels: list[str], metadata: dict):
        self._labels = _validate_labels(labels)
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        for name in ("id", "version"):
            value = metadata.get(name)
            if not isinstance(value, str) or not value.strip() or len(value) > 200:
                raise ValueError(
                    f"metadata.{name} must be a nonblank string of at most 200 characters"
                )
        temperature = metadata.get("temperature", 1.0)
        temperature_probabilities(np.zeros((1, len(labels))), temperature)
        if not callable(getattr(pipeline, "decision_function", None)):
            raise ValueError("Pipeline must expose decision_function")
        classes = list(getattr(pipeline, "classes_", []))
        if classes != self._labels:
            raise ValueError("Pipeline classes do not match the sorted artifact labels")
        self._pipeline = pipeline
        self._temperature = float(temperature)
        self._metadata = copy.deepcopy(metadata)
        self._metadata.update(
            schema_version=SCHEMA_VERSION,
            labels=self._labels.copy(),
            temperature=self._temperature,
        )

    @property
    def labels(self) -> list[str]:
        return self._labels.copy()

    @property
    def metadata(self) -> dict:
        return copy.deepcopy(self._metadata)

    def score(self, texts: list[str]) -> list[dict[str, float]]:
        validate_texts(texts)
        if not texts:
            return []
        logits = decision_logits(self._pipeline, texts, self._labels)
        scores = temperature_probabilities(logits, self._temperature)
        return [dict(zip(self._labels, map(float, row), strict=True)) for row in scores]

    def save(self, path: Path, *, attachments: dict[str, bytes] | None = None) -> Path:
        """Save locally; callers must keep derived vocabulary/scores in ignored artifacts.

        Existing nonempty directories are refused. The final manifest is written last;
        incomplete writes cannot be loaded as a complete artifact.
        """
        path = Path(path).expanduser().resolve()
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise ValueError("Artifact output must be a new or empty directory")
        attachments = attachments or {}
        if not isinstance(attachments, dict) or not set(attachments) <= OPTIONAL_FILES:
            raise ValueError("Unknown artifact attachment")
        if any(not isinstance(value, bytes) for value in attachments.values()):
            raise ValueError("Artifact attachments must be bytes")
        metadata = self.metadata
        metadata["library_versions"] = library_versions()
        metadata["trust_notice"] = TRUST_NOTICE
        encoded_metadata = json_bytes(metadata)
        if len(encoded_metadata) > MAX_JSON_BYTES:
            raise ValueError("Artifact metadata is too large")
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._pipeline, path / PIPELINE_FILE, compress=3)
        (path / METADATA_FILE).write_bytes(encoded_metadata)
        for name, payload in attachments.items():
            (path / name).write_bytes(payload)
        files = {
            name: {"sha256": sha256_file(path / name), "size_bytes": (path / name).stat().st_size}
            for name in sorted(REQUIRED_FILES | set(attachments))
        }
        (path / MANIFEST_FILE).write_bytes(
            json_bytes(
                {"schema_version": SCHEMA_VERSION, "files": files, "trust_notice": TRUST_NOTICE}
            )
        )
        return path

    @classmethod
    def load(cls, path: Path) -> TextModel:
        """Load only a trusted directory explicitly chosen by the in-process caller.

        Exact runtime versions and every declared hash are checked *before* joblib.load.
        An attacker able to replace both manifest and pickle can still execute code.
        This is not an authenticity check, sandbox, upload parser, or remote loader.
        """
        if "://" in str(path):
            raise ValueError("Only explicitly configured local artifact directories are supported")
        path = Path(path).expanduser().resolve()
        if not path.is_dir():
            raise ValueError("Model artifact directory does not exist")
        manifest_path = path / MANIFEST_FILE
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise ValueError("Missing regular artifact manifest")
        manifest = _read_json(manifest_path)
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported artifact manifest schema")
        files = manifest.get("files")
        if not isinstance(files, dict) or not files.keys() >= REQUIRED_FILES:
            raise ValueError("Artifact manifest is missing required files")
        if not set(files) <= REQUIRED_FILES | OPTIONAL_FILES:
            raise ValueError("Artifact manifest contains an unknown filename")
        for name, entry in files.items():
            file_path = path / name
            if not file_path.is_file() or file_path.is_symlink() or not isinstance(entry, dict):
                raise ValueError(f"Missing regular artifact file: {name}")
            expected = entry.get("sha256")
            if (
                not isinstance(expected, str)
                or len(expected) != 64
                or any(char not in "0123456789abcdef" for char in expected)
                or type(entry.get("size_bytes")) is not int
                or file_path.stat().st_size != entry["size_bytes"]
                or sha256_file(file_path) != expected
            ):
                raise ValueError(f"Artifact SHA256/size mismatch: {name}")
        metadata = _read_json(path / METADATA_FILE)
        if metadata.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported artifact metadata schema")
        if metadata.get("library_versions") != library_versions():
            raise ValueError(
                "Artifact runtime versions differ; use the recorded trusted training environment"
            )
        labels = _validate_labels(metadata.get("labels"))
        temperature_probabilities(np.zeros((1, len(labels))), metadata.get("temperature"))
        # Never move this before manifest/hash/schema/version validation.
        pipeline = joblib.load(path / PIPELINE_FILE)
        return cls(pipeline, labels, metadata)
