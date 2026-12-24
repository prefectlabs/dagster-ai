"""Three-way decisions, including Marvin-style Boolean and object classification."""

from enum import Enum

import dagster as dg
import pytest
from pydantic import BaseModel, Field

from dagster_ai import (
    AI,
    ConfigurationError,
    DecisionAdapter,
    InvalidResponse,
    Reply,
    TransientError,
    Unresolved,
    classify,
    decide,
)

pytestmark = pytest.mark.usefixtures("test_bindings")


MODEL = "fixture:decisions-v1"
QUESTION = "Did the speaker commit to the work?"
MESSAGES = ["No.", "I'm unsure.", "I’ll do it."]


class Probabilities(DecisionAdapter):
    def invoke(self, request):
        text = request.state["text"]
        if text == "timeout":
            raise TransientError("timeout")
        if text == "abstain":
            return Reply(key=request.key, value=None)
        if request.operation == "classify":
            return Reply(key=request.key, value=request.options[0], confidence=float(text))
        return Reply(key=request.key, value=float(text))


class Client(AI):
    def adapters(self):
        return {"local": Probabilities("v1")}


def test_boolean_classification_uses_the_same_decisions_and_cache():
    ai = AI(decision_model=MODEL)
    assert ai.classify.map(
        iter(MESSAGES), bool, instructions=QUESTION, nullable=True
    ).outputs() == [
        False,
        None,
        True,
    ]
    assert ai.decide.map(MESSAGES, QUESTION, nullable=True).outputs() == [False, None, True]
    assert ai.stats.calls == ai.stats.hits == 3
    assert ai.stats.generations == 0
    assert all(t["operation"] == "decide" for t in ai.trace)


def test_standalone_and_client_return_the_same_three_python_values():
    opts = dict(nullable=True, decision_model=MODEL)
    assert classify.map(MESSAGES, bool, question=QUESTION, **opts).outputs() == [False, None, True]
    assert decide.map(MESSAGES, QUESTION, **opts).outputs() == [False, None, True]
    assert classify("No", bool, question=QUESTION, **opts) is False
    assert decide("unsure", QUESTION, **opts) is None


@pytest.mark.parametrize(
    "p,expected",
    [
        ("0", False),
        ("0.1", False),
        ("0.10001", None),
        ("0.5", None),
        ("0.89999", None),
        ("0.9", True),
        ("1", True),
        ("abstain", None),
    ],
)
def test_inclusive_probability_cutoffs(p, expected):
    ai = Client(decision_model="local")
    assert ai.decide(p, QUESTION, nullable=True) is expected
    detail = ai.classify(p, bool, question=QUESTION, details=True)
    assert detail.value is expected and detail.resolved == (expected is not None)
    assert detail.cached
    if expected is None:
        with pytest.raises(Unresolved):
            ai.decide(p, QUESTION)


def test_threshold_precision_does_not_expand_the_no_range():
    ai = Client(decision_model="local")
    assert ai.decide("0.1", QUESTION, nullable=True) is False
    assert ai.decide("0.1", QUESTION, threshold=0.9000000000001, nullable=True) is None
    assert ai.stats.calls == 1


def test_tighten_threshold_and_retry_without_regenerating():
    ai = Client(decision_model="local")
    assert ai.decide("0.92", QUESTION) is True
    assert ai.classify("0.92", bool, question=QUESTION, threshold=0.95, nullable=True) is None
    assert ai.stats.calls == 1
    assert (
        ai.decide(
            "0.92", QUESTION, threshold=0.95, nullable=True, retry_uncertain=True, fallback=MODEL
        )
        is False
    )
    assert ai.stats.calls == 2 and ai.stats.generations == 0


class Team(Enum):
    BILLING = "billing"
    SUPPORT = "support"


def test_categorical_confidence_is_independent_of_boolean_threshold():
    ai = Client(decision_model="local")
    choices = [{"name": "billing"}, {"name": "support"}]
    matched, held = ai.classify.map(
        ["0.8", "0.7999"], choices, key=lambda item: item["name"], min_confidence=0.8, nullable=True
    ).outputs()
    assert matched is choices[0] and held is None
    assert ai.classify("0.8", Team, min_confidence=0.8, nullable=True) is Team.BILLING
    assert ai.classify("0.8", Team, min_confidence=0.9, nullable=True) is None
    assert ai.stats.calls == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"question": QUESTION, "key": str},
        {"question": QUESTION, "min_confidence": 0.8},
        {"question": QUESTION, "model": "fixture:text-v1"},
        {"question": QUESTION, "fallback": "fixture:text-v1"},
        {"question": QUESTION, "threshold": 0.8},
        {"question": QUESTION, "threshold": True},
        {"question": QUESTION, "threshold": "high"},
        {"question": QUESTION, "nullable": "false"},
    ],
)
def test_invalid_boolean_classification_fails_before_dispatch(kwargs):
    ai = AI(decision_model=MODEL, llm="fixture:text-v1")
    with pytest.raises(ConfigurationError):
        ai.classify("Yes", bool, **kwargs)
    assert ai.stats.calls == 0


@pytest.mark.parametrize(
    "value, error", [("1.1", InvalidResponse), ("-1", InvalidResponse), ("timeout", TransientError)]
)
def test_nullable_does_not_swallow_execution_errors(value, error):
    with pytest.raises(error):
        Client(decision_model="local").decide(value, QUESTION, nullable=True)


def test_nullable_record_boolean_matches_direct_boolean():
    class Review(BaseModel):
        accepted: bool | None = Field(description=QUESTION)

    ai = AI(decision_model=MODEL)
    reviews = ai.cast.map(MESSAGES, Review).outputs()
    assert [r.accepted for r in reviews] == [False, None, True]
    assert ai.stats.generations == 0


def test_ternary_results_materialize_and_report_uncertainty():
    @dg.asset
    def approvals(ai: AI):
        return ai.decide.map(MESSAGES, QUESTION, nullable=True).outputs()

    result = dg.materialize_to_memory([approvals], resources={"ai": AI(decision_model=MODEL)})
    assert result.output_for_node("approvals") == [False, None, True]
    meta = result.asset_materializations_for_node("approvals")[0].metadata
    assert meta["ai/unresolved"].value == 1
    assert meta["ai/decisions"].value == 3
    assert meta["ai/generation_calls"].value == meta["ai/errors"].value == 0
