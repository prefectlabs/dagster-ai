"""A plan reports the inference a call needs. Running it stays within that number."""

import sqlite3
import threading
from dataclasses import replace
from typing import Literal

import dagster as dg
import pytest
from pydantic import BaseModel

from dagster_ai import (
    AI,
    BudgetExceeded,
    CacheError,
    ConfigurationError,
    DecisionAdapter,
    Embedder,
    Generator,
    Reply,
    Source,
    StructuredGenerator,
)

CHOICES = ["billing", "security"]
SENT = []
LOCK = threading.Lock()


def record(request):
    with LOCK:
        SENT.append(request)


class Model(DecisionAdapter):
    """Reports a cost of $0.02 per answer unless the binding declares its own price."""

    def invoke(self, request):
        record(request)
        text = str(request.state)
        value = next((c for c in request.options if c in text), request.options[-1])
        confidence = 0.5 if "unsure" in text and self.revision != "backup" else 0.95
        return Reply(key=request.key, value=value, confidence=confidence, cost=0.02)


class Writer(Generator):
    def invoke(self, request):
        record(request)
        title = request.state["text"]
        return Reply(key=request.key, value=[{"title": title}], cost=0.1)


class Vectors(Embedder):
    def batch_key(self, request, identity):
        return "all"

    def batch_limit(self, request):
        return 4

    def combine(self, requests):
        return replace(requests[0], state={"texts": [r.state["text"] for r in requests]})

    def invoke(self, request):
        record(request)
        if "texts" not in request.state:
            return Reply(key=request.key, value=[1.0], cost=0.01)
        rows = request.state["texts"]
        return Reply(key=request.key, value=[[1.0]] * len(rows), cost=0.01 * len(rows))


class Client(AI):
    def adapters(self):
        return {
            "model": Model("1"),
            "flat": Model("flat", 0.5),
            "backup": Model("backup"),
            "writer": Writer("1"),
            "vectors": Vectors("1"),
            "agent": StructuredGenerator("test"),
        }


class Memory:
    def __init__(self):
        self.entries = {}
        self.reads = []

    def get_many(self, scope, keys):
        self.reads.append(list(keys))
        return {key: self.entries.get(key) for key in keys}

    def set_many(self, scope, entries):
        self.entries.update(entries)


class Ticket(BaseModel):
    title: str
    team: Literal["billing", "security"]


@pytest.fixture(autouse=True)
def sent():
    SENT.clear()
    return SENT


@pytest.fixture
def cache():
    return Memory()


@pytest.fixture
def ai(cache):
    return client(cache)


def client(cache=None, **settings):
    defaults = dict(decision_model="model", llm="writer", embedding_model="vectors")
    return Client(cache=cache, **{**defaults, **settings})


def counts(measured):
    return measured.distinct, measured.cached, measured.outstanding


# Counts


def test_planning_sends_no_requests(ai, sent):
    ai.preflight(ai.classify.map, ["billing 1", "billing 2"], CHOICES)
    assert sent == []


def test_counts_hits_misses_and_duplicates(ai):
    ai.classify.map(["billing 1", "billing 2"], CHOICES)
    rows = ["billing 1", "billing 2", "billing 3", "billing 3"]
    plan = ai.preflight(ai.classify.map, rows, CHOICES)
    assert plan.inputs == 4
    assert counts(plan) == (3, 2, 1)


@pytest.mark.parametrize("storage", ["memory", "sqlite", "custom"])
def test_every_kind_of_cache_is_read(storage, cache, tmp_path):
    settings = {
        "memory": {},
        "sqlite": {"cache_path": str(tmp_path / "cache.sqlite")},
        "custom": {"cache": cache},
    }[storage]
    ai = client(**settings)
    ai.classify("billing", CHOICES)
    assert counts(ai.preflight(ai.classify, "billing", CHOICES)) == (1, 1, 0)


def test_lookup_is_one_bulk_read(ai, cache):
    ai.preflight(ai.classify.map, [f"billing {i}" for i in range(20)], CHOICES)
    assert [len(keys) for keys in cache.reads] == [20]


def test_changed_schema_needs_new_predictions(ai):
    class Before(BaseModel):
        title: str

    class After(BaseModel):
        title: str | None

    ai.cast("An invoice", Before)
    assert counts(ai.preflight(ai.cast, "An invoice", Before)) == (1, 1, 0)
    assert counts(ai.preflight(ai.cast, "An invoice", After)) == (1, 0, 1)


def test_changed_instructions_need_new_predictions(ai):
    ai.classify("billing", CHOICES)
    plan = ai.preflight(ai.classify, "billing", CHOICES, instructions="Prefer security")
    assert plan.outstanding == 1


def test_batching_separates_predictions_from_requests(ai, sent):
    rows = [f"text {i}" for i in range(10)]
    plan = ai.preflight(ai.embed.map, rows)
    assert (plan.outstanding, plan.requests) == (10, 3)
    plan.run()
    assert len(sent) == 3


def test_uncertain_cached_answer_needs_its_fallback(ai, sent):
    ai.classify("unsure billing", CHOICES)
    sent.clear()
    plan = ai.preflight(
        ai.classify,
        "unsure billing",
        CHOICES,
        fallback="backup",
        min_confidence=0.9,
        retry_uncertain=True,
    )
    assert counts(plan) == (1, 0, 1)
    plan.run()
    assert len(sent) == plan.requests == 1


def test_possible_fallbacks_stay_out_of_the_request_count(ai):
    plan = ai.preflight(ai.classify, "billing", CHOICES, fallback="backup")
    assert (plan.outstanding, plan.requests) == (1, 1)


def test_samples_are_always_outstanding(ai):
    class Title(BaseModel):
        title: str

    ai.sample(Title, n=1, context="An invoice")
    assert ai.preflight(ai.sample, Title, n=1, context="An invoice").outstanding == 1


def test_empty_map_needs_nothing(ai):
    plan = ai.preflight(ai.classify.map, [], CHOICES)
    assert (plan.inputs, plan.outstanding, plan.complete) == (0, 0, True)


# Cost


def test_declared_price_needs_no_history(ai):
    plan = ai.preflight(ai.classify.map, ["billing 1", "billing 2"], CHOICES, model="flat")
    assert plan.estimated_cost == 1.0


def test_cost_uses_the_recorded_price_of_cached_answers(ai):
    ai.classify("billing 1", CHOICES)
    rows = [f"billing {i}" for i in range(1, 5)]
    assert ai.preflight(ai.classify.map, rows, CHOICES).estimated_cost == pytest.approx(0.06)


def test_cost_of_a_batch_is_shared_by_its_members(ai):
    ai.embed.map(["a", "b"])
    plan = ai.preflight(ai.embed.map, ["a", "b", "c", "d", "e"])
    assert plan.estimated_cost == pytest.approx(0.03)


def test_cost_is_unknown_without_a_price(ai):
    assert ai.preflight(ai.classify, "billing", CHOICES).estimated_cost is None


def test_cached_answers_cost_nothing(ai):
    ai.classify("billing", CHOICES)
    assert ai.preflight(ai.classify, "billing", CHOICES).estimated_cost == 0


# Stages


def test_missing_answers_leave_later_stages_unknown(ai):
    plan = ai.preflight(ai.cast.map, ["billing 1", "billing 2"], Ticket, instructions="Sort")
    assert not plan.complete
    assert [stage.outstanding for stage in plan.stages] == [2]


def test_cached_answers_reveal_the_next_stage(ai, sent):
    ai.cast("billing 1", Ticket, instructions="Sort")
    sent.clear()
    # The record is cached. Only the question behind its decision field changes.
    plan = ai.preflight(
        ai.cast, "billing 1", Ticket, instructions="Sort", questions={"Ticket.team": "Who?"}
    )
    assert [stage.outstanding for stage in plan.stages] == [0, 1]
    assert plan.complete and sent == []


def test_fully_cached_record_is_complete(ai):
    ai.cast("billing 1", Ticket, instructions="Sort")
    plan = ai.preflight(ai.cast, "billing 1", Ticket, instructions="Sort")
    assert plan.complete and counts(plan) == (2, 2, 0)


def test_long_candidate_list_is_incomplete(ai):
    names = ["billing", "security", "sales", "support"]
    plan = ai.preflight(ai.match, "billing", names, group_size=2)
    assert not plan.complete and plan.outstanding == 2


def test_partly_cached_first_stage_stops_there(ai):
    ai.cast("billing 1", Ticket, instructions="Sort")
    plan = ai.preflight(ai.cast.map, ["billing 1", "billing 2"], Ticket, instructions="Sort")
    assert counts(plan) == (2, 1, 1) and not plan.complete


# Running a plan


def test_run_returns_the_operation_result(ai):
    rows = ["billing", "security", "billing"]
    assert ai.preflight(ai.classify.map, rows, CHOICES).run() == ai.classify.map(rows, CHOICES)


def test_run_looks_up_only_the_misses(ai, cache):
    ai.classify("billing 1", CHOICES)
    plan = ai.preflight(ai.classify.map, ["billing 1", "billing 2"], CHOICES)
    cache.reads.clear()
    plan.run()
    assert [len(keys) for keys in cache.reads] == [1]


def test_eviction_after_planning_adds_no_inference(ai, cache, sent):
    ai.classify.map(["billing 1", "billing 2"], CHOICES)
    plan = ai.preflight(ai.classify.map, ["billing 1", "billing 2", "billing 3"], CHOICES)
    cache.entries.clear()
    sent.clear()
    plan.run()
    assert len(sent) == 1


def test_unused_fallback_is_never_looked_up(ai, cache, sent):
    ai.classify("billing", CHOICES)
    plan = ai.preflight(
        ai.classify,
        "billing",
        CHOICES,
        fallback="backup",
        min_confidence=0.9,
        retry_uncertain=True,
    )
    assert plan.complete and plan.outstanding == 0
    cache.reads.clear()
    sent.clear()

    def offline(scope, keys):
        cache.reads.append(keys)
        raise ConnectionError

    cache.get_many = offline
    assert plan.run() == "billing"
    assert cache.reads == sent == []


def test_answers_stored_after_planning_are_reused(ai, sent):
    plan = ai.preflight(ai.classify, "billing", CHOICES)
    ai.classify("billing", CHOICES)
    plan.run()
    assert len(sent) == 1


def test_changed_inputs_cannot_exceed_the_plan(ai, sent):
    rows = ["billing 1"]
    plan = ai.preflight(ai.classify.map, rows, CHOICES)
    rows.append("billing 2")
    with pytest.raises(BudgetExceeded, match="2 new predictions needed, 1 left"):
        plan.run()
    assert sent == []


def test_incomplete_plan_needs_an_explicit_limit(ai, sent):
    plan = ai.preflight(ai.cast, "billing", Ticket, instructions="Sort")
    with pytest.raises(ConfigurationError, match="max_predictions"):
        plan.run()
    assert sent == []


def test_incomplete_plan_runs_within_its_limit(ai):
    plan = ai.preflight(ai.cast, "billing", Ticket, instructions="Sort")
    assert plan.run(max_predictions=2) == Ticket(title="billing", team="billing")


def test_unapproved_stage_stops_before_sending(ai, sent):
    def plan():
        return ai.preflight(ai.cast, "billing", Ticket, instructions="Sort")

    first = plan()
    with pytest.raises(BudgetExceeded):
        first.run(max_predictions=first.outstanding)
    assert len(sent) == 1
    assert [stage.outstanding for stage in plan().stages] == [0, 1]


def test_streams_survive_planning(ai):
    plan = ai.preflight(ai.classify.map, (x for x in ["billing", "security"]), CHOICES)
    assert plan.run().outputs() == ["billing", "security"]


def test_streams_respect_the_row_limit():
    def forever():
        while True:
            yield "billing"

    ai = client(max_rows=2)
    with pytest.raises(BudgetExceeded):
        ai.preflight(ai.classify.map, forever(), CHOICES)


def test_results_do_not_alter_the_plan(ai):
    ai.embed("text")
    plan = ai.preflight(ai.embed, "text")
    plan.run().values.append(2.0)
    assert plan.run().values == [1.0]


# The limit on a client


def test_max_predictions_rejects_the_whole_stage(sent):
    ai = client(max_predictions=1)
    with pytest.raises(BudgetExceeded, match="2 new predictions needed, 1 left"):
        ai.classify.map(["billing 1", "billing 2"], CHOICES)
    assert sent == []


def test_max_predictions_ignores_cached_answers(cache):
    client(cache).classify("billing", CHOICES)
    assert client(cache, max_predictions=0).classify("billing", CHOICES) == "billing"


def test_max_predictions_accumulates_across_calls():
    ai = client(max_predictions=1)
    ai.classify("billing 1", CHOICES)
    with pytest.raises(BudgetExceeded, match="1 new predictions needed, 0 left"):
        ai.classify("billing 2", CHOICES)


def test_max_predictions_counts_a_batch_by_member(sent):
    with pytest.raises(BudgetExceeded):
        client(max_predictions=3).embed.map(["a", "b", "c", "d"])
    assert sent == []


def test_max_predictions_covers_agents():
    ai = client(llm="agent", max_predictions=1)
    with pytest.raises(BudgetExceeded):
        ai.prompt.map(["a", "b"], instructions="Look it up", tools=[])


def test_client_limit_still_applies_to_a_plan(cache):
    ai = client(cache, max_predictions=1)
    plan = ai.preflight(ai.classify.map, ["billing 1", "billing 2"], CHOICES)
    with pytest.raises(BudgetExceeded):
        plan.run()


# Side effects and errors


def test_planning_leaves_the_client_unchanged(tmp_path):
    path = tmp_path / "cache.sqlite"
    ai = client(cache_path=str(path))
    ai.cast("billing", Ticket, instructions="Sort")

    def state():
        with sqlite3.connect(path) as db:
            return ai.stats.hits, len(ai.trace), db.execute("SELECT * FROM entries").fetchall()

    before = state()
    ai.preflight(ai.cast, "billing", Ticket, instructions="Sort")
    assert state() == before


def test_planning_leaves_asset_metadata_unchanged(ai):
    @dg.asset
    def team(ai: dg.ResourceParam[AI]):
        return ai.preflight(ai.classify, "billing", CHOICES).outstanding

    run = dg.materialize_to_memory([team], resources={"ai": ai})
    (event,) = run.asset_materializations_for_node("team")
    assert run.output_for_node("team") == 1
    assert not any(key.startswith("ai/") for key in event.metadata)


def test_planning_validates_the_call(ai):
    with pytest.raises(ConfigurationError):
        ai.preflight(ai.classify, "billing", [])


def test_planning_reports_a_failed_cache(cache):
    def unavailable(scope, keys):
        raise ConnectionError

    cache.get_many = unavailable
    ai = client(cache)
    with pytest.raises(CacheError):
        ai.preflight(ai.classify, "billing", CHOICES)


def test_agent_prompts_cannot_be_planned():
    ai = client(llm="agent")
    with pytest.raises(ConfigurationError, match="can't be planned"):
        ai.preflight(ai.prompt, "Find the latest release", tools=[])


@pytest.mark.parametrize("operation", [print, lambda: None, Client.classify])
def test_operation_must_belong_to_the_client(ai, operation):
    with pytest.raises(ConfigurationError, match="from this client"):
        ai.preflight(operation)


def test_another_clients_operation_is_rejected(ai):
    with pytest.raises(ConfigurationError, match="from this client"):
        ai.preflight(client().classify, "billing", CHOICES)


def test_accounts_stay_separate(ai):
    ai.for_partition("acme").classify("billing", CHOICES)
    other = ai.for_partition("juniper")
    assert other.preflight(other.classify, "billing", CHOICES).outstanding == 1


def test_extraction_manifest_is_written_only_by_a_run():
    class Found(BaseModel):
        title: str

    class Quotes(Generator):
        def invoke(self, request):
            row = {"title": "Invoice", "dc_evidence": "Invoice"}
            return Reply(key=request.key, value=[row])

    class Extractor(AI):
        def adapters(self):
            return {"quotes": Quotes("1")}

    ai = Extractor(llm="quotes")
    source = Source(id="a", version="1", text="Invoice 12")
    plan = ai.preflight(ai.extract, [source], Found)
    assert ai.manifest(Found) is None
    plan.run()
    assert ai.manifest(Found)[0]["id"] == "a"
