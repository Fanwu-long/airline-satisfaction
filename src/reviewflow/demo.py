"""Hand-written messages and illustrative scores; never benchmark predictions."""

from __future__ import annotations


def demo_batch() -> dict:
    labels = ["card_arrival", "card_not_working", "cancel_transfer", "balance_query"]
    messages = [
        (
            "demo-001",
            "My new card is on its way; where can I check the delivery date?",
            [0.93, 0.03, 0.02, 0.02],
        ),
        (
            "demo-002",
            "The terminal refused my card and I am not sure what happened.",
            [0.08, 0.52, 0.12, 0.28],
        ),
        (
            "demo-003",
            "Please help me stop the transfer I submitted by mistake.",
            [0.02, 0.02, 0.94, 0.02],
        ),
        (
            "demo-004",
            "I do not recognise what I see on the balance screen.",
            [0.10, 0.15, 0.25, 0.50],
        ),
        (
            "demo-005",
            "I need help with a card or transfer issue; I cannot tell which one.",
            [0.25, 0.25, 0.25, 0.25],
        ),
        ("demo-006", "How much is currently available in my account?", [0.02, 0.03, 0.02, 0.93]),
    ]
    return {
        "name": "Fictional score demo / 手写演示",
        "labels": labels,
        "model": {
            "id": "fictional-demo",
            "version": "manual-scores-v1",
            "mode": "illustrative_scores",
            "notice": "Hand-written texts and illustrative probabilities. Not real users or trained-model performance.",
        },
        "records": [
            {"id": identifier, "text": text, "scores": dict(zip(labels, probs, strict=True))}
            for identifier, text, probs in messages
        ],
        "policy": {
            "confidence_threshold": 0.85,
            "review_capacity": 2,
            "audit_fraction": 0,
            "audit_seed": 42,
            "policy_version": "demo-v1",
        },
    }
