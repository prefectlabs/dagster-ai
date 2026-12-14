"""Boolean decisions use structured evidence and one budget per client."""

from dataclasses import dataclass, field, replace

import pytest
from pydantic import BaseModel, ConfigDict, Field, computed_field

from dagster_ai import (
    AI,
    BudgetExceeded,
    ConfigurationError,
    DecisionAdapter,
    Reply,
    Source,
    decide,
)

QUESTION = "Is it a meal?"
MODEL = "fixture:decisions-v1"


class Purchase(BaseModel):
    model_config = ConfigDict(extra="allow")
    item: str
    count: int
    private: str = Field(default="private", exclude=True)

    @computed_field
    @property
    def owner(self) -> str:
        return "private"


@dataclass
class Order:
    item: str
    count: int
    secret: str = field(default="private", repr=False)


@pytest.fixture
def judge():
    calls = []

    class Judge(DecisionAdapter):
        def invoke(self, request):
            calls.append(request)
            return Reply(key=request.key, value=request.state.get("item") != "pen", tokens=0)

    class Client(AI):
        def adapters(self):
            return {"judge": Judge("v1", 0)}

    return Client(decision_model="judge"), calls


@pytest.mark.parametrize(
    "record",
    [
        {"item": "tea", "count": 2},
        Purchase(item="tea", count=2, extra="private"),
        Order("tea", 2),
    ],
)
def test_one_record_is_one_structured_request(judge, record):
    ai, calls = judge
    assert ai.decide(record, QUESTION) is True
    (request,) = calls
    assert request.state == {"item": "tea", "count": 2}
    assert request.question == QUESTION
    assert ai.decide.map([record], QUESTION) == [True]
    assert ai.decide.map([], QUESTION) == []
    assert ai.stats.calls == ai.stats.hits == 1


def test_record_identity_uses_json_content_and_preserves_positions(judge):
    ai, calls = judge
    first = Purchase(item="tea", count=2)
    same = {"count": 2, "item": "tea"}
    other = {"item": "pen", "options": [True, {"price": 0.5}, None]}
    assert ai.decide.map([first, other, same], QUESTION) == [True, False, True]
    assert len(calls) == 2 and other in [c.state for c in calls]
    assert ai.decide.map([same, first], QUESTION) == [True, True]
    assert ai.decide(replace(Order("tea", 2), count=3), QUESTION)
    assert len(calls) == 3


def test_module_record_shapes():
    row = {"evidence": "yes"}
    assert decide(row, QUESTION, decision_model=MODEL) is True
    assert decide.map([row], QUESTION, decision_model=MODEL) == [True]
    assert decide.map([], QUESTION, decision_model=MODEL) == []
    assert decide.map([Purchase(item="pen", count=1)], QUESTION, decision_model=MODEL) == [False]


@pytest.mark.parametrize("scalar", [True, 0, 1.5])
def test_numeric_evidence_retains_its_type(judge, scalar):
    ai, calls = judge
    assert ai.decide(scalar, QUESTION)
    assert calls[0].state == {"value": scalar}
    assert type(calls[0].state["value"]) is type(scalar)


@pytest.mark.parametrize(
    "invalid", [None, b"bytes", object(), float("nan"), {1: True}, {"x": [object()]}, Order]
)
def test_unsupported_evidence_never_dispatches(judge, invalid):
    ai, calls = judge
    with pytest.raises(ConfigurationError):
        ai.decide(invalid, QUESTION)
    assert not calls


def test_text_and_source_keep_their_original_scope(judge):
    ai, calls = judge
    source = Source(id="local-id", account="one", version="v1", text="tea")
    assert ai.decide.map(iter(["tea", source]), QUESTION) == [True, True]
    assert [c.state for c in calls] == [{"text": "tea"}] * 2
    assert calls[0].key != calls[1].key
    with pytest.raises(ConfigurationError):
        ai.for_partition("two").decide(source, QUESTION)
    with pytest.raises(ConfigurationError):
        ai.for_partition("two").decide({"nested": {"account": "one"}}, QUESTION)
    with pytest.raises(BudgetExceeded):
        ai.with_limits(max_bytes=4).decide({"item": "something"}, QUESTION)
