"""Strict, model-agnostic routing with a finite, explicit review budget."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _string(value: object, name: str, *, maximum: int | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    if maximum is not None and len(value) > maximum:
        raise ValueError(f"{name} exceeds {maximum} characters")
    return value


def _identifier(value: object) -> str:
    identifier = _string(value, "record id", maximum=200)
    if "/" in identifier or any(ord(char) < 32 or ord(char) == 127 for char in identifier):
        raise ValueError("record id must not contain slash or control characters")
    return identifier


def _labels(labels: object) -> list[str]:
    if not isinstance(labels, list) or not 2 <= len(labels) <= 500:
        raise ValueError("labels must be a list of 2..500 unique nonempty strings")
    result = [_string(label, "label") for label in labels]
    if len(set(result)) != len(result):
        raise ValueError("labels must be unique")
    return result


@dataclass(frozen=True)
class Policy:
    confidence_threshold: float = 0.85
    review_capacity: int = 20
    audit_fraction: float = 0
    audit_seed: int = 42
    policy_version: str = "manual-v1"

    def __post_init__(self) -> None:
        threshold = _number(self.confidence_threshold, "confidence_threshold")
        fraction = _number(self.audit_fraction, "audit_fraction")
        if not 0 <= threshold <= 1 or not 0 <= fraction <= 1:
            raise ValueError("confidence_threshold and audit_fraction must be in [0, 1]")
        _integer(self.review_capacity, "review_capacity")
        if isinstance(self.audit_seed, bool) or not isinstance(self.audit_seed, int):
            raise ValueError("audit_seed must be an integer")
        _string(self.policy_version, "policy_version", maximum=200)


def _audit_selected(record_id: str, policy: Policy) -> bool:
    # Hash per ID rather than process-randomised hash() or input-order dependent RNG.
    key = f"{policy.audit_seed}:{record_id}".encode()
    uniform = int.from_bytes(hashlib.sha256(key).digest(), "big") / (1 << 256)
    return policy.audit_fraction == 1 or uniform < policy.audit_fraction


def plan_batch(labels: list[str], records: list[dict], policy: Policy) -> list[dict]:
    """Validate the whole batch and return new rows, without mutating inputs.

    Exact top ties always require review. Audit selection is stable by seed and ID;
    candidates are ranked by confidence then ID, independent of upload order.
    Exhausted capacity leaves a pending backlog, never a forced model decision.
    """
    vocabulary = _labels(labels)
    if not isinstance(policy, Policy):
        raise ValueError("policy must be a Policy")
    if not isinstance(records, list) or not 1 <= len(records) <= 10000:
        raise ValueError("records must be a list containing 1..10000 rows")
    seen: set[str] = set()
    planned: list[dict] = []
    candidates: list[dict] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("each record must be an object")
        record_id = _identifier(record.get("id"))
        if record_id in seen:
            raise ValueError("record ids must be unique")
        seen.add(record_id)
        text = record.get("text", "")
        if not isinstance(text, str) or len(text) > 20000:
            raise ValueError("record text must be a string of at most 20000 characters")
        raw_scores = record.get("scores")
        if not isinstance(raw_scores, dict) or set(raw_scores) != set(vocabulary):
            raise ValueError("scores must contain exactly the label vocabulary")
        scores = {label: _number(raw_scores[label], "score") for label in vocabulary}
        if any(score < 0 or score > 1 for score in scores.values()):
            raise ValueError("scores must be in [0, 1]")
        if abs(math.fsum(scores.values()) - 1.0) > 1e-6:
            raise ValueError("scores must sum to 1 within 1e-6; no renormalisation is performed")
        ordered = sorted(vocabulary, key=lambda label: -scores[label])
        predicted = ordered[0]
        confidence = scores[predicted]
        margin = confidence - scores[ordered[1]]
        audit = False
        if margin <= 1e-12:
            reason = "ambiguous_top_tie"
        elif confidence < policy.confidence_threshold:
            reason = "uncertain"
        elif _audit_selected(record_id, policy):
            reason, audit = "random_audit", True
        else:
            reason = "confidence"
        automatic = reason == "confidence"
        item = {
            "id": record_id,
            "text": text,
            "scores": scores,
            "predicted_label": predicted,
            "confidence": confidence,
            "margin": margin,
            "status": "auto_routed" if automatic else "pending",
            "routing_reason": reason,
            "final_label": predicted if automatic else None,
            "decision_source": "model" if automatic else None,
            "audit_selected": audit,
            "review_rank": None,
            "revision": 0,
        }
        planned.append(item)
        if not automatic:
            candidates.append(item)
    for rank, item in enumerate(
        sorted(candidates, key=lambda row: (row["confidence"], row["id"])), start=1
    ):
        item["review_rank"] = rank
        if rank <= policy.review_capacity:
            item["status"] = "review_queued"
    return planned
