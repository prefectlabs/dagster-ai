import json
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Field

from dagster_ai import (
    AI,
    Citation,
    ConfigurationError,
    DecisionAdapter,
    Generator,
    InvalidResponse,
    Reply,
    Source,
    Unresolved,
    cast,
    classify,
    decide,
    extract,
    label,
    score,
    summarize,
)
from dagster_ai.types import Rubric

pytestmark = pytest.mark.usefixtures("test_bindings")


MODEL = "fixture:decisions-v1"
WRITER = "fixture:text-v1"


@dataclass
class Location:
    city: str
    state: str


class Charge(BaseModel):
    amount: float


class Team(Enum):
    BILLING = "billing"
    SUPPORT = "support"


def test_marvin_cardinality():
    ai = AI(llm=WRITER)
    assert cast("NYC", Location, llm=WRITER) == Location("New York", "New York")
    assert ai.cast("three hundred dollars", float) == 300.0
    assert (
        ai.cast.map(["NYC", "NYC"], instructions="City and state").outputs()
        == ["New York, New York"] * 2
    )
    assert summarize.map(["One. Two.", "Three. Four."], llm=WRITER).outputs() == ["One.", "Three."]
    assert ai.summarize("One. Two.") == "One."
    with pytest.raises(InvalidResponse, match="exactly one"):
        ai.cast("no match", int)
    with pytest.raises(ConfigurationError):
        ai.cast("ambiguous", str)
    with pytest.raises(ConfigurationError):
        ai.extract("ambiguous")
    with pytest.raises(ConfigurationError):
        AI().summarize("no model")
    with pytest.raises(ConfigurationError):
        AI(llm=WRITER, generator="fixture:tasks-v1").extract("1", int)


def test_implicit_evidence_and_map():
    sources = [
        Source(id=str(i), version="1", text=s)
        for i, s in enumerate(["2 charges of $80 and $15", "no charges", "refund $30"])
    ]
    ai = AI(llm=WRITER)
    options = {"instructions": "Only monetary amounts"}
    groups = ai.extract.map(iter(sources), float, **options).outputs()
    assert groups == [[80.0, 15.0], [], [30.0]]
    assert ai.extract(sources, float, **options) == [80.0, 15.0, 30.0]
    assert ai.stats.calls == ai.stats.hits == 3
    assert extract.map(sources, float, llm=WRITER, **options).outputs() == groups
    assert extract("support@example.com", instructions="email addresses", llm=WRITER) == [
        "support@example.com"
    ]
    entry, empty, last = ai.manifest(float)
    assert empty["records"] == empty["citations"] == []
    assert Citation(**entry["citations"][1][0]).verify(sources[0])
    assert len(last["citations"]) == 1
    assert ai.extract(sources, Charge, **options)[0].model_dump() == {"amount": 80.0}
    assert ai.extract.map([], Charge).outputs() == []
    with pytest.raises(Unresolved):
        ai.extract("two costs $10 and $10", float, **options)
    assert ai.manifest(float)[1] == empty
    assert ai.extract.map(["bad"], float).outputs() == [[]]


def test_instructions_reach_the_generator_and_cache():
    ai = AI(llm=WRITER)
    text = "2 charges of $80 and $15"
    assert ai.extract(text, int, instructions="All numbers") == [2, 80, 15]
    assert ai.extract(text, int, instructions="Only monetary amounts") == [80, 15]
    assert "monetary" in ai.plan(int, instructions="Only monetary amounts")[0]["question"]
    assert ai.stats.calls == 2 and ai.stats.hits == 0
    assert ai.trace[0]["key"] != ai.trace[1]["key"]
    assert ai.summarize("One. Two.", instructions="Be brief") == "One."
    assert ai.summarize("One. Two.", instructions="Be verbose") == "One."
    assert ai.stats.calls == 4


def test_return_supplied_objects_even_on_cache_hits():
    ai = AI(decision_model=MODEL)
    teams = [{"team": "billing", "private": "secret"}, {"team": "support", "private": "hidden"}]
    assert ai.classify("billing", teams, key=lambda t: t["team"]) is teams[0]
    updated = [{"team": t["team"], "private": "new"} for t in teams]
    result = ai.classify("billing", updated, key=lambda t: t["team"], details=True)
    assert result.value is updated[0] and result.cached and ai.stats.calls == 1
    assert "secret" not in str(ai.trace)
    assert ai.label.map(["billing", "none"], teams, key=lambda t: t["team"]).outputs() == [
        [teams[0]],
        [],
    ]
    assert classify("billing", Team, decision_model=MODEL) is Team.BILLING
    assert label("support", Team, decision_model=MODEL) == [Team.SUPPORT]
    assert ai.classify("support", Literal["billing", "support"]) == "support"
    with pytest.raises(ConfigurationError):
        ai.classify("billing", teams, key=lambda t: "same")


def test_closed_casts_and_overrides():
    class Routing(BaseModel):
        team: Team = Field(description="Owning team")
        topics: list[Team] = Field(description="Relevant topics")
        promised: bool = Field(description="Promised?")

    ai = AI(llm=WRITER, decision_model=MODEL, embedding_model="fixture:tickets-v1")
    assert ai.cast("I’ll check", bool, instructions="Promised?") is True
    assert ai.cast("billing", Team) is Team.BILLING
    assert ai.cast("billing", list[Team]) == [Team.BILLING]
    row = ai.cast("billing", Routing)
    assert row == Routing(team=Team.BILLING, topics=[Team.BILLING], promised=False)
    assert ai.stats.generations == 0
    assert ai.classify("billing", Team, model="fixture:local-routing-v3") is Team.BILLING
    assert len(ai.embed("invoice", model="fixture:hash-v1").values) == 256
    assert ai.embed("invoice").dimensions == 4
    assert AI(llm="fixture:tasks-v1").cast("NYC", Location, model=WRITER).city == "New York"
    with pytest.raises(ConfigurationError):
        ai.cast("billing", Routing, field_models={"Routing.promised": WRITER})
    with pytest.raises(ConfigurationError):
        ai.cast("billing", Team, model=WRITER)
    with pytest.raises(ConfigurationError):
        ai.extract("billing", bool)
    assert ai.stats.generations == 0


def test_confidence_threshold_reuses_the_distribution():
    ai = AI(decision_model=MODEL)
    choices = ["billing", "support"]
    args = ("unsure billing", choices)
    result = ai.classify(*args, details=True)
    assert result.value == "billing" and result.confidence == 0.0
    assert result.probabilities == {"billing": 0.5, "support": 0.5} and result.p_yes is None
    review = ai.classify(*args, details=True, min_confidence=0.8)
    assert review.cached and not review.resolved and review.reason == "low confidence"
    with pytest.raises(Unresolved):
        ai.classify(*args, min_confidence=0.8, fallback="fixture:local-routing-v3")
    assert ai.stats.calls == 1
    retried = ai.classify(
        *args,
        details=True,
        min_confidence=0.8,
        retry_uncertain=True,
        fallback="fixture:local-routing-v3",
    )
    assert retried.model == "fixture:local-routing-v3" and retried.value == "billing"
    assert ai.stats.calls == 2 and ai.stats.generations == 0
    with pytest.raises(ConfigurationError):
        ai.classify(*args, retry_uncertain=True, fallback=WRITER)
    with pytest.raises(ConfigurationError):
        AI(decision_model=MODEL, min_confidence=0.8).classify(*args, min_confidence=0.7)
    no = decide("no", "Agreed?", details=True, decision_model=MODEL)
    assert no.value is False and no.resolved and no.p_yes == 0.02 and no.confidence is None
    empty = ai.label("no", ["billing", "other"], details=True)
    assert empty.value == [] and empty.resolved and empty.p_yes == {"billing": 0.02, "other": 0.02}
    assert ai.decide("unsure", "Agreed?", details=True).value is None


def test_missing_confidence_and_score_contract():
    class TestDecision(DecisionAdapter):
        capabilities = frozenset({"classify", "score"})

        def invoke(self, r):
            return Reply(key=r.key, value=4 if r.operation == "score" else "billing")

    class Client(AI):
        def adapters(self):
            return {"d": TestDecision("v1")}

    ai = Client(decision_model="d", min_confidence=0.5)
    result = ai.classify("billing", ["billing", "other"], details=True)
    assert not result.resolved and result.reason == "missing confidence"
    with pytest.raises(InvalidResponse):
        ai.score("billing", ["low", "high"])
    with pytest.raises(ConfigurationError):
        ai.score("billing", ["low"])
    with pytest.raises(ConfigurationError):
        ai.score("billing", ["low", "high"], fallback=WRITER)


def test_rubric_score_never_generated():
    class Reviewed(BaseModel):
        severity: Annotated[float, Rubric("routine", "degraded", "outage")] = Field(
            description="Customer impact"
        )

    ai = AI(llm=WRITER, decision_model=MODEL)
    assert score("outage", ["routine", "degraded", "outage"], decision_model=MODEL) == 2.0
    result = ai.score.map(
        ["hello", "outage"], ["routine", "degraded", "outage"], details=True
    ).outputs()
    assert [d.value for d in result] == [0.0, 2.0]
    assert result[1].probabilities == {"0": 0.0, "1": 0.0, "2": 1.0}
    assert ai.cast("outage", Reviewed).severity == 2.0
    assert ai.stats.generations == 0
    with pytest.raises(ConfigurationError):
        ai.cast("outage", Reviewed, field_models={"Reviewed.severity": WRITER})


def test_nested_cast_separates_model_roles_and_supplies_prompt():
    captured = []

    class Writer(Generator):
        def invoke(self, req):
            captured.append(req)
            return Reply(key=req.key, value=[{"details": {"text": "billing"}}])

    class Client(AI):
        def adapters(self):
            return {"writer": Writer("v1")}

    class Details(BaseModel):
        text: str
        owner: Team = Field(description="Owning team")
        urgent: bool = Field(description="Urgent?")
        tags: list[Team] = Field(description="Relevant teams")

    class Row(BaseModel):
        details: Details

    ai = Client(llm="writer", decision_model=MODEL)
    row = ai.cast("billing", Row, instructions="Use the ticket body")
    assert row.details.owner is Team.BILLING and row.details.tags == [Team.BILLING]
    assert row.details.urgent is False and ai.stats.calls == 4
    assert "ticket body" in captured[0].question
    assert all(k not in json.dumps(captured[0].schema) for k in ["owner", "urgent", "tags"])


def test_field_fallback_requires_opt_in_for_low_confidence():
    class Routed(BaseModel):
        team: Team | None = Field(description="Owning team")

    source = "unsure billing"
    config = dict(
        decision_model=MODEL,
        min_confidence=0.80,
        fallbacks={"Routed.team": "fixture:local-routing-v3"},
    )
    first = AI(**config)
    assert first.cast(source, Routed).team is None
    assert first.stats.calls == 1
    second = AI(**config, retry_uncertain=True)
    assert second.cast(source, Routed).team is Team.BILLING
    assert second.stats.calls == 2 and second.stats.generations == 0


def test_cast_list_preserves_batch_boundaries_and_order():
    ai = AI(llm=WRITER)
    assert ai.cast("one, TWO, three", list[int]) == [1, 2, 3]
    assert ai.cast.map(["two, one", "three"], list[int]).outputs() == [[2, 1], [3]]
    assert ai.cast.map([], list[float]).outputs() == []
    assert ai.stats.generations == 3


def test_cast_uses_decisions_for_affirmation_and_optional_values():
    ai = AI(decision_model=MODEL)
    assert ai.cast.map(["yes", "no"], bool).outputs() == [True, False]
    assert ai.cast("unsure", bool | None) is None
    assert ai.cast("billing", Team | None) == Team.BILLING
    assert ai.cast("unsure billing", Team | None, min_confidence=0.9) is None
    assert ai.stats.generations == 0


@pytest.mark.parametrize("target", [list, list[bool], list[Team] | None, int | None])
def test_unsupported_casts_fail_before_dispatch(target):
    ai = AI(llm=WRITER, decision_model=MODEL)
    with pytest.raises(ConfigurationError):
        ai.cast("one", target)
    assert ai.stats.calls == 0


def test_rubric_is_a_field_type_with_a_compatible_direct_import():
    import dagster_ai
    from dagster_ai import Rubric as previous

    assert previous is Rubric
    assert "Rubric" not in dagster_ai.__all__
