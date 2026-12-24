"""A sentiment call has a fixed vocabulary or a signed scale."""

import dagster as dg
import pytest

from dagster_ai import (
    AI,
    ConfigurationError,
    DecisionAdapter,
    DecisionInput,
    InvalidResponse,
    Reply,
    Unresolved,
    ops,
    sentiment,
)


@pytest.fixture
def client():
    requests = []

    class Classifier(DecisionAdapter):
        capabilities = frozenset({"classify"})

        def invoke(self, request):
            requests.append(request)
            value = request.state.get("text", "neutral")
            return Reply(key=request.key, value=value, confidence=0.9)

    class Scorer(DecisionAdapter):
        capabilities = frozenset({"score"})

        def invoke(self, request):
            requests.append(request)
            value = float(request.state["text"])
            probabilities = (
                {"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.5, "4": 0.5} if value == 3.5 else None
            )
            return Reply(key=request.key, value=value, confidence=0.8, probabilities=probabilities)

    class Client(AI):
        def adapters(self):
            return {"judge": Classifier("v1"), "rater": Scorer("v1")}

    return Client(models=["judge", "rater"]), requests


def test_modes_set_the_model_question_and_valid_answers(client):
    ai, calls = client
    assert ai.sentiment("neutral") == "neutral"
    assert calls[0].operation == "classify"
    assert calls[0].options == ("negative", "neutral", "positive")
    answer = ai.sentiment("positive", mode="binary", instructions="Focus on setup.", details=True)
    assert answer.value == "positive" and answer.model == "judge"
    assert calls[1].options == ("negative", "positive")
    assert "Focus on setup." in calls[1].question
    with pytest.raises(InvalidResponse):
        ai.sentiment("neutral", mode="binary")
    with pytest.raises(ConfigurationError, match="mode"):
        ai.sentiment("negative", mode="unknown")
    assert ai.stats.calls == 3


def test_per_row_questions_cannot_replace_the_sentiment_rubric(client):
    ai, calls = client
    row = DecisionInput(
        identity="change",
        field="sign",
        revision="1",
        question="Is the number positive?",
        evidence={"value": -20},
    )
    with pytest.raises(ConfigurationError, match="DecisionInput"):
        ai.sentiment.map([row])
    assert not calls


def test_score_centers_the_rubric_and_preserves_cached_confidence(client):
    ai, calls = client
    scores = ai.sentiment.map(["0", "1", "2", "3", "3.5", "4"], mode="score").outputs()
    assert scores == [-1.0, -0.5, 0.0, 0.5, 0.75, 1.0]
    assert all(r.operation == "score" for r in calls)
    assert calls[0].options == ("very negative", "negative", "neutral", "positive", "very positive")
    answer = ai.sentiment("3.5", mode="score", details=True)
    assert answer.cached and answer.model == "rater" and answer.value == 0.75
    assert answer.confidence == 0.8
    assert answer.probabilities == dict.fromkeys(calls[0].options, 0.0) | {
        "positive": 0.5,
        "very positive": 0.5,
    }
    assert ai.sentiment("2", mode="score", details=True).resolved
    uncertain = ai.sentiment("2", mode="score", details=True, min_confidence=0.9)
    assert uncertain.value is None and uncertain.reason == "low confidence"
    with pytest.raises(Unresolved):
        ai.sentiment("2", mode="score", min_confidence=0.9)
    assert len(calls) == 6
    invalid = ai.sentiment("5", mode="score", details=True, on_error="record")
    assert invalid.value is None and invalid.error == "InvalidResponse"


def test_binding_uses_sentiment_and_checks_the_mode(client):
    ai, _ = client
    pinned = type(ai)(operation_models={"sentiment": "judge", "classify": "rater"})
    assert pinned.sentiment("negative") == "negative"
    with pytest.raises(ConfigurationError, match="missing score capability"):
        pinned.sentiment("2", mode="score")
    assert pinned.sentiment("2", mode="score", model="rater") == 0.0


def test_record_permissions_follow_the_public_operation(client):
    ai, _ = client
    row = {"review": "Fine."}
    assert (
        type(ai)(models=ai.models, field_inputs={"sentiment": ["review"]}).sentiment(row)
        == "neutral"
    )
    with pytest.raises(ConfigurationError, match="field_inputs"):
        type(ai)(models=ai.models, field_inputs={"sentiment": ["summary"]}).sentiment(row)


def test_standalone_and_dagster_assets(example_provider):
    @dg.asset
    def reviews():
        return {42: "Fast and easy!", 7: "It keeps crashing."}

    labels = AI.asset.sentiment.map(reviews, name="labels")
    run = dg.materialize_to_memory([reviews, labels], resources={"ai": AI()})
    result = run.output_for_node("labels")
    assert result == {42: "positive", 7: "negative"}
    assert result == sentiment.map(reviews()) == ops.sentiment.map(reviews())
    metadata = run.asset_materializations_for_node("labels")[0].metadata
    assert metadata["ai/operations"].value == "sentiment"
    assert metadata["ai/inputs"].value == metadata["ai/model_calls"].value == 2
