from typing import Literal

import pytest
from pydantic import BaseModel, Field

from dagster_ai import AI, Adapter, ConfigurationError, DecisionInput, Generator, Reply, Source

pytestmark = pytest.mark.usefixtures("test_bindings")


FIRST = "fixture:local-routing-v3"
SECOND = "fixture:local-routing-v4"
DECIDE = "fixture:decisions-v1"
SPECIAL = "fixture:specialists-v1"
CLAIRIC = "cloudflare:@cf/cloudflare/clairic"
JEV = "typesafe:jev-1.14.0"


@pytest.mark.parametrize("order", [[FIRST, SECOND], [SECOND, FIRST]])
def test_priority_is_user_order(order):
    ai = AI(models=["fixture:hash-v1", *order, DECIDE])
    assert ai.classify("security", ["security", "other"], details=True).model == order[0]
    assert ai.label("security", ["security"], details=True).model == DECIDE
    assert ai.embed("security").model == "fixture:hash-v1"


def test_hierarchy_direct():
    ai = AI(decision_model=FIRST, models=[SECOND, DECIDE], operation_models={"classify": DECIDE})
    assert ai.classify("security", ["security", "other"], details=True).model == DECIDE
    assert (
        ai.classify("security", ["security", "other"], details=True, model=SECOND).model == SECOND
    )
    assert (
        AI(decision_model=FIRST, models=[SECOND]).classify("x", ["other"], details=True).model
        == FIRST
    )


def test_per_field_priority():
    class Routed(BaseModel):
        route: Literal["security", "other"] = Field(description="Team?")

    ai = AI(
        models=[SECOND], operation_models={"classify": SECOND}, field_models={"Routed.route": FIRST}
    )
    assert ai.plan(Routed, casting=True, decision_model=DECIDE)[0]["model"] == FIRST
    assert (
        ai.plan(Routed, casting=True, decision_model=DECIDE, field_models={"Routed.route": SECOND})[
            0
        ]["model"]
        == SECOND
    )
    assert (
        AI(models=[FIRST], operation_models={"classify": SECOND}).plan(
            Routed, casting=True, decision_model=DECIDE
        )[0]["model"]
        == DECIDE
    )


def test_mapped_questions_use_field_models_before_selecting_a_default():
    item = DecisionInput(
        identity="row",
        field="Ticket.confirmed",
        question="Confirmed?",
        evidence={"text": "yes"},
        revision="1",
    )
    ai = AI(field_models={"Ticket.confirmed": DECIDE})
    assert ai.decide.map([item], details=True)[0].output.model == DECIDE


def test_field_specific_cast_groups_are_disjoint():
    class Invoice(BaseModel):
        vendor: str
        total: float
        paid: bool = Field(description="Paid?")

    class One(Generator):
        def invoke(self, request):
            return Reply(key=request.key, value=[{"total": 40.0}], tokens=0)

    class Two(Adapter):
        capabilities = frozenset({"fields"})

        def invoke(self, request):
            return Reply(key=request.key, value=[{"vendor": "Acme"}], tokens=0)

    class Client(AI):
        def adapters(self):
            return {"writer": One("1"), "reader": Two("2")}

    ai = Client(models=[DECIDE], field_models={"Invoice.vendor": "reader"})
    plan = ai.plan(Invoice, casting=True, model="writer")
    assert [p["operation"] for p in plan] == ["fields", "generate", "decide"]
    assert "vendor" not in str(plan[1]["schema"]) and "paid" not in str(plan[0]["schema"])
    assert ai.cast("Acme $40", Invoice, model="writer") == Invoice(
        vendor="Acme", total=40, paid=False
    )
    assert (
        ai.cast.map(["Acme $40", "Acme $40"], Invoice, model="writer").outputs()
        == [Invoice(vendor="Acme", total=40, paid=False)] * 2
    )
    with pytest.raises(ConfigurationError, match="unknown decision"):
        ai.extract("Acme $40", Invoice, model="writer")


def test_summarize_and_cast_have_distinct_defaults():
    ai = AI(
        llm="fixture:tasks-v1", operation_models={"summarize": "fixture:text-v1", "cast": SPECIAL}
    )
    assert ai.summarize("Open. Closed.") == "Open."
    with pytest.raises(ConfigurationError):
        ai.cast("three hundred dollars", float)


def test_first_model_incompatible_with_schema():
    class Parent(BaseModel):
        child: Source

    ai = AI(models=[CLAIRIC, "test"], allowed_models=[CLAIRIC, "test"], allow_external=True)
    assert ai.plan(Parent, casting=True)[0]["model"] == "test"
    assert ai.plan(str, casting=True, instructions="name")[0]["model"] == CLAIRIC
    with pytest.raises(ConfigurationError, match="flat record"):
        ai.plan(Parent, casting=True, model=CLAIRIC)


def test_model_list_cannot_expand_access_policy():
    ai = AI(models=["perplexity:pplx-decider-v1.3", SPECIAL], allowed_models=[SPECIAL])
    with pytest.raises(ConfigurationError, match="not in allowed_models"):
        ai.locate("Net 30", "terms")
    assert not ai.trace


def test_unsuitable_override_cannot_fall_through():
    ai = AI(models=[SPECIAL], operation_models={"locate": FIRST})
    with pytest.raises(ConfigurationError, match="text spans"):
        ai.locate("Net 30", "terms")
    assert not ai.trace


def test_allowlist_is_not_a_pool():
    with pytest.raises(ConfigurationError, match="operation_models"):
        AI(allowed_models=[SPECIAL]).locate("test", "test")


def test_bindings_survive_partitioning():
    ai = AI(models=[SECOND, FIRST], operation_models={"label": DECIDE})
    ai.get_resource_definition()
    other = ai.for_partition("a").with_limits(max_requests=1)
    assert other.models == [SECOND, FIRST] and other.operation_models == {"label": DECIDE}


def test_no_credentials_no_fallback(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "test")
    ai = AI(models=[CLAIRIC, SPECIAL], allow_external=True, allowed_models=[CLAIRIC, SPECIAL])
    with pytest.raises(ConfigurationError, match="CLOUDFLARE_API_TOKEN"):
        ai.estimate("invoice", "days", bounds=(0, 40))
    assert ai.stats.calls == 0


def test_jev_cannot_embed():
    ai = AI(
        models=[JEV, "fixture:tickets-v1"],
        allowed_models=[JEV, "fixture:tickets-v1"],
        allow_external=True,
    )
    assert ai.embed("billing").dimensions == 4
    with pytest.raises(ConfigurationError, match="embedding"):
        ai.embed("billing", model=JEV)


def test_discovery_finds_example_writer():
    ids = [JEV, CLAIRIC, "openai:gpt-4o-mini"]
    ai = AI(models=ids, allowed_models=ids, allow_external=True)
    assert ai.plan(float)[0]["model"] == ids[-1]


def test_operation_typo_fails_closed():
    with pytest.raises(ConfigurationError, match="unknown operation"):
        AI(operation_models={"lable": DECIDE}, models=[DECIDE]).label("billing", ["billing"])


def test_rejects_unordered_candidates():
    with pytest.raises(ValueError, match="priority order"):
        AI(models={FIRST, SECOND})


def test_schema_compatibility_is_specific_to_the_adapter():
    class BatchReader(Adapter):
        capabilities = frozenset({"fields"})

        def invoke(self, request):
            return Reply(key=request.key, value=[{"value": [1, 2]}], tokens=0)

    class Client(AI):
        def adapters(self):
            return {"reader": BatchReader("v1")}

    ai = Client(models=[CLAIRIC, "reader"])
    assert ai.cast("one and two", list[int]) == [1, 2]
    assert ai.stats.requests == {"reader": 1}


def test_unknown_decision_id_cannot_claim_compatibility():
    name = "cloudflare-decisions:@cf/cloudflare/clairic"
    ai = AI(models=[name, DECIDE], allow_external=True, allowed_models=[name, DECIDE])
    assert ai.classify("billing", ["billing", "other"], details=True).model == DECIDE
    with pytest.raises(ConfigurationError, match="cast or estimate"):
        ai.decide("ok", "Confirmed?", model=name)


def test_boolean_prompt_does_not_inherit_cast_override():
    ai = AI(models=[DECIDE], operation_models={"cast": CLAIRIC})
    assert ai.prompt("Is this affirmative?", context="yes", result_type=bool) is True
    assert ai.stats.requests == {DECIDE: 1}


def test_redaction_only_considers_local_decision_models():
    ai = AI(models=[JEV, DECIDE])
    assert ai.redact("Keep", question="Private?") == "Keep"
    assert ai.stats.requests == {DECIDE: 1}
    with pytest.raises(ConfigurationError, match="local"):
        ai.redact("Keep", question="Private?", model=JEV)


def test_pinned_chat_model_cannot_embed():
    name = "openai:gpt-6.1-terra"
    ai = AI(allowed_models=[name])
    with pytest.raises(ConfigurationError, match="embedding"):
        ai.embed("x", model=name)
    assert ai.stats.calls == 0
