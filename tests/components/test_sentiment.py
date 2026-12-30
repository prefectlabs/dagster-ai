import pytest
from pydantic import ValidationError

from dagster_ai import AI, SentimentComponent, Unresolved

pytestmark = pytest.mark.usefixtures("example_provider")

REVIEWS = [{"review": t} for t in ["Fast and easy!", None, "It keeps crashing."]]


def sentiment(**options):
    return SentimentComponent(**(SentimentComponent.example | options))


def test_labels_each_row_and_keeps_nulls(run_component):
    rows, meta = run_component(sentiment(confidence_column="confidence"), AI(), REVIEWS)
    assert [(r["tone"], r["confidence"]) for r in rows] == [
        ("positive", 0.95),
        (None, None),
        ("negative", 0.8),
    ]
    assert meta["ai/operations"] == "sentiment"
    assert meta["ai/null_inputs"] == 1


def test_score_mode_writes_a_centered_rating(run_component):
    rows, _ = run_component(sentiment(mode="score"), AI(), REVIEWS[:1])
    assert rows[0]["tone"] == 0.75


def test_low_confidence_needs_a_nullable_column(run_component):
    options = dict(min_confidence=0.9)
    with pytest.raises(Unresolved):
        run_component(sentiment(**options), AI(), REVIEWS)
    rows, _ = run_component(sentiment(**options, nullable=True), AI(), REVIEWS)
    assert [r["tone"] for r in rows] == ["positive", None, None]


def test_unknown_mode_is_rejected():
    with pytest.raises(ValidationError):
        sentiment(mode="stars")
