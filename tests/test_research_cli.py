import pandas as pd

from airline_satisfaction.research.cli import inspect_quality
from airline_satisfaction.research.data import RATINGS


def test_quality_inspection_never_replaces_observed_overall_answer():
    frame = pd.DataFrame(
        [
            {**dict.fromkeys(RATINGS, 4), "id": "a", "satisfaction": "satisfied"},
            {**dict.fromkeys(RATINGS, 4), "id": "b", "satisfaction": None},
        ]
    )
    out = inspect_quality(frame)
    assert out.loc[0, "action"] == "use_observed_answer"
    assert out.loc[1, "action"] == "eligible_for_research_scoring"
    assert "probability" not in out


def test_quality_inspection_missing_zero_and_invalid_are_distinct():
    frame = pd.DataFrame(
        [dict.fromkeys(RATINGS, 0), dict.fromkeys(RATINGS, None), dict.fromkeys(RATINGS, 6)]
    )
    out = inspect_quality(frame)
    assert out.loc[0, "missing_rating_count"] == 0
    assert out.loc[0, "action"] == "eligible_for_research_scoring"
    assert out.loc[1, "missing_rating_count"] == 14
    assert out.loc[1, "action"] == "review_or_recollect"
    assert out.loc[2, "invalid_ratings"]
    assert out.loc[2, "action"] == "review_or_recollect"
