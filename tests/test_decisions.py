"""Boolean decisions use structured evidence and one budget per client."""

from dataclasses import dataclass, field, replace

import pytest
from pydantic import BaseModel, ConfigDict, Field, RootModel, computed_field

from dagster_ai import (
    AI,
    BudgetExceeded,
    ConfigurationError,
    DecisionAdapter,
    Reply,
    Source,
    decide,
)

pytestmark = pytest.mark.usefixtures("test_bindings")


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


class ScopedModel(BaseModel):
    account: str = Field(exclude=True)
    item: str


@dataclass
class ScopedOrder:
    account: str = field(repr=False)
    item: str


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
    assert ai.decide.map([record], QUESTION).outputs() == [True]
    assert ai.decide.map([], QUESTION).outputs() == []
    assert ai.stats.calls == ai.stats.hits == 1


def test_record_identity_uses_json_content_and_preserves_positions(judge):
    ai, calls = judge
    first = Purchase(item="tea", count=2)
    same = {"count": 2, "item": "tea"}
    other = {"item": "pen", "options": [True, {"price": 0.5}, None]}
    assert ai.decide.map([first, other, same], QUESTION).outputs() == [True, False, True]
    assert len(calls) == 2 and other in [c.state for c in calls]
    assert ai.decide.map([same, first], QUESTION).outputs() == [True, True]
    assert ai.decide(replace(Order("tea", 2), count=3), QUESTION)
    assert len(calls) == 3


def test_mapping_roots_retain_fields_and_cache_identity(judge):
    ai, calls = judge
    root = RootModel[dict[str, str]]
    rows = [root({"item": "tea"}), root({"item": "pen"})]
    assert ai.decide.map(rows, QUESTION).outputs() == [True, False]
    assert sorted(c.state["item"] for c in calls) == ["pen", "tea"]
    assert ai.decide({"item": "pen"}, QUESTION) is False
    assert ai.stats.hits == 1


def test_non_mapping_root_requires_an_explicit_conversion(judge):
    ai, calls = judge
    with pytest.raises(ConfigurationError, match="mapping"):
        ai.decide(RootModel[list[str]](["tea"]), QUESTION)
    assert not calls


@pytest.mark.parametrize("record", [ScopedModel, ScopedOrder])
def test_excluded_accounts_are_checked_before_serialization(judge, record):
    ai, calls = judge
    scoped = ai.for_partition("alpha")
    local = record(account="alpha", item="tea")
    foreign = record(account="beta", item="tea")
    with pytest.raises(ConfigurationError, match="account mismatch"):
        scoped.decide.map([local, foreign], QUESTION)
    assert not calls
    assert scoped.decide(local, QUESTION)
    assert calls[0].state == {"item": "tea"}
    with pytest.raises(ConfigurationError, match="account mismatch"):
        scoped.decide(foreign, QUESTION)
    assert scoped.stats.hits == 0


def test_one_decision_cannot_combine_accounts(judge):
    ai, calls = judge
    rows = [{"item": "tea", "account": "alpha"}, ScopedOrder("beta", "pen")]
    with pytest.raises(ConfigurationError, match="account mismatch"):
        ai.decide(rows, QUESTION)
    assert not calls
    assert ai.decide.map(rows, QUESTION).outputs() == [True, False]


def test_an_excluded_account_still_partitions_predictions(judge):
    ai, calls = judge
    rows = [ScopedOrder("alpha", "tea"), ScopedOrder("beta", "tea")]
    assert ai.decide.map(rows, QUESTION).outputs() == [True, True]
    assert [r.state for r in calls] == [{"item": "tea"}] * 2
    assert calls[0].key != calls[1].key
    assert ai.decide(rows[1], QUESTION, details=True).cached


def test_nested_model_accounts_are_checked_before_context_serialization(judge):
    ai, calls = judge
    local = ai.for_partition("alpha")
    with pytest.raises(ConfigurationError, match="account mismatch"):
        local.prompt(
            {"order": ScopedModel(account="beta", item="tea")}, bool, instructions=QUESTION
        )
    assert not calls


def test_module_record_shapes():
    row = {"evidence": "yes"}
    assert decide(row, QUESTION, decision_model=MODEL) is True
    assert decide.map([row], QUESTION, decision_model=MODEL).outputs() == [True]
    assert decide.map([], QUESTION, decision_model=MODEL).outputs() == []
    assert decide.map(
        [Purchase(item="pen", count=1)], QUESTION, decision_model=MODEL
    ).outputs() == [False]


@pytest.mark.parametrize("scalar", [True, 0, 1.5])
def test_numeric_evidence_retains_its_type(judge, scalar):
    ai, calls = judge
    assert ai.decide(scalar, QUESTION)
    assert calls[0].state == {"value": scalar}
    assert type(calls[0].state["value"]) is type(scalar)


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        b"bytes",
        object(),
        float("nan"),
        {1: True},
        RootModel[dict[int, str]]({1: "a"}),
        {"x": [object()]},
        Order,
    ],
)
def test_unsupported_evidence_never_dispatches(judge, invalid):
    ai, calls = judge
    with pytest.raises(ConfigurationError):
        ai.decide(invalid, QUESTION)
    assert not calls


def test_text_and_source_keep_their_original_scope(judge):
    ai, calls = judge
    source = Source(id="local-id", account="one", version="v1", text="tea")
    assert ai.decide.map(iter(["tea", source]), QUESTION).outputs() == [True, True]
    assert [c.state for c in calls] == [{"text": "tea"}] * 2
    assert calls[0].key != calls[1].key
    with pytest.raises(ConfigurationError):
        ai.for_partition("two").decide(source, QUESTION)
    with pytest.raises(ConfigurationError):
        ai.for_partition("two").decide({"nested": {"account": "one"}}, QUESTION)
    with pytest.raises(BudgetExceeded):
        ai.with_limits(max_bytes=4).decide({"item": "something"}, QUESTION)
