"""Agreement and decision metrics for reviewed records.

These helpers take recorded decisions, whether they came from a controlled pilot or from a
clearly labelled simulation. They never assume the decisions are ground truth.
"""

from __future__ import annotations

import statistics
from collections import Counter

ACTIONS = ("approve", "correct", "unable")


def pairwise_agreement(assignments: list[list[str]]) -> float | None:
    """Mean agreement over rater pairs, counting only items every rater judged."""
    if not assignments:
        return None
    complete = [row for row in assignments if len(row) >= 2]
    if not complete:
        return None
    agreement = []
    for row in complete:
        for left in range(len(row)):
            for right in range(left + 1, len(row)):
                agreement.append(1.0 if row[left] == row[right] else 0.0)
    return sum(agreement) / len(agreement)


def fleiss_kappa(assignments: list[list[str]], categories=ACTIONS) -> float | None:
    """Fleiss' kappa for a fixed number of raters on every item.

    Returns None when the rating matrix is empty, the raters per item differ, or the
    expected agreement is exactly 1 (which makes kappa undefined).
    """
    if not assignments:
        return None
    counts_per_item = {len(row) for row in assignments}
    if len(counts_per_item) != 1:
        raise ValueError("Fleiss' kappa requires the same number of raters per item")
    raters = counts_per_item.pop()
    if raters < 2 or len(assignments) < 2:
        return None
    category_counts = Counter()
    agreement_sum = 0.0
    for row in assignments:
        counts = Counter(row)
        unknown = set(counts) - set(categories)
        if unknown:
            raise ValueError(f"Unknown action labels: {sorted(unknown)}")
        category_counts.update(counts)
        agreement_sum += sum(count * (count - 1) for count in counts.values()) / (
            raters * (raters - 1)
        )
    observed = agreement_sum / len(assignments)
    total = sum(category_counts.values())
    expected = sum((count / total) ** 2 for count in category_counts.values())
    if abs(1.0 - expected) < 1e-12:
        return None
    return (observed - expected) / (1.0 - expected)


def summarize_decisions(rows: list[dict]) -> dict:
    """Summaries use the denominators fixed in the pilot protocol."""
    reviewed = [row for row in rows if row["action"] in ("approve", "correct")]
    unable = [row for row in rows if row["action"] == "unable"]
    corrected = [row for row in reviewed if row["action"] == "correct"]
    seconds = [
        row["decision_seconds"]
        for row in rows
        if row.get("decision_seconds") is not None and row["decision_seconds"] <= 300
    ]
    long_gaps = sum(
        1
        for row in rows
        if row.get("decision_seconds") is not None and row["decision_seconds"] > 300
    )
    return {
        "records": len(rows),
        "reviewed": len(reviewed),
        "unable": len(unable),
        "corrected": len(corrected),
        "correction_rate": len(corrected) / len(reviewed) if reviewed else None,
        "unable_rate": len(unable) / (len(reviewed) + len(unable)) if reviewed or unable else None,
        "queue_agreement": (len(reviewed) - len(corrected)) / len(reviewed) if reviewed else None,
        "median_decision_seconds": statistics.median(seconds) if seconds else None,
        "long_gaps_excluded": long_gaps,
        "agreement_note": "Queue agreement is measured on the reviewed queue, not model accuracy.",
    }
