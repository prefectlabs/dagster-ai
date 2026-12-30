"""One ranking result contract across native, language, and decision models."""

from dataclasses import dataclass
from inspect import getdoc

import dagster as dg
import pytest

import dagster_ai
from dagster_ai import (
    AI,
    Adapter,
    BudgetExceeded,
    ConfigurationError,
    DecisionAdapter,
    Generator,
    InvalidResponse,
    Reply,
    SensitiveDataError,
    ops,
    rank,
)
from dagster_ai.routing import OPERATIONS, SPECIALISTS


class Writer(Generator):
    def invoke(self, request):
        assert request.operation == "generate"
        assert "private" not in str(request)
        assert "records" in request.schema["properties"]
        return Reply(key=request.key, value=[{"index": 1}, {"index": 0}])


class Judge(DecisionAdapter):
    capabilities = frozenset({"score"})

    def invoke(self, request):
        assert request.operation == "score"
        return Reply(key=request.key, value=4 if "critical" in request.state["text"] else 1)


class Ranker(Adapter):
    capabilities = frozenset({"rank"})

    def invoke(self, request):
        return Reply(
            key=request.key, value=[{"index": 0, "score": 0.9}, {"index": 1, "score": 0.1}]
        )


class Client(AI):
    def adapters(self):
        return {"ranker": Ranker("a"), "judge": Judge("b"), "writer": Writer("c")}


@dataclass
class Ticket:
    subject: str
    internal: str = "private"


def test_public_vocabulary():
    assert set(ops.__all__) == OPERATIONS
    for name in OPERATIONS:
        assert hasattr(dagster_ai, name) == (name not in SPECIALISTS)
        assert callable(getattr(ops, name).map)
        assert callable(getattr(AI.asset, name).map)
    assert ops.rank is rank
    assert not hasattr(AI, "rerank")
    assert not hasattr(AI.asset, "rerank")


@pytest.mark.parametrize(
    ("name", "args", "kwargs", "expected"),
    [
        ("estimate", ("invoice", "days"), {"bounds": (0, 90)}, "cloudflare:@cf/cloudflare/clairic"),
        ("forecast", ([1, 2],), {"horizon": 1}, "TimesFM"),
        ("parse", (b"%PDF-doc",), {}, "mistral:mistral-ocr-4-1"),
        ("locate", ("text", "terms"), {}, "Perplexity"),
        ("locate", (dagster_ai.Image(b"image"), "car"), {}, "TypeSafe"),
        ("segment", (dagster_ai.Image(b"image"), "car"), {}, "Sam3"),
        ("track", ([dagster_ai.Image(b"image")], "car"), {}, "Sam3"),
    ],
)
def test_specialist_requirements_before_dispatch(name, args, kwargs, expected):
    ai = Client(models=["writer"])
    assert expected in getdoc(getattr(ops, name))
    assert expected in getdoc(getattr(AI.asset, name))
    with pytest.raises(ConfigurationError, match=expected):
        getattr(ai, name)(*args, **kwargs)
    with pytest.raises(ConfigurationError, match=expected):
        getattr(ai, name)(*args, model="writer", **kwargs)
    assert not ai.trace


def test_rank_preserves_objects_and_does_not_send_unselected_fields():
    ai = Client(llm="writer")
    first = [Ticket("routine"), Ticket("critical")]
    result = ai.rank(first, key=lambda t: t.subject, instructions="Urgent first", details=True)
    assert result[0].item is first[1]
    assert [(r.index, r.score) for r in result] == [(1, None), (0, None)]
    copy = [Ticket("routine"), Ticket("critical")]
    again = ai.rank(copy, key=lambda t: t.subject, instructions="Urgent first")
    assert again[0] is copy[1]
    assert ai.stats.hits == 1


def test_ordered_strategy_and_model_overrides():
    ai = Client(models=["judge", "writer", "ranker"])
    items = ["routine", "critical"]
    assert ai.rank(items, query="critical") == items[::-1]
    assert ai.stats.requests == {"judge": 2}
    ai = Client(models=["ranker", "writer"], operation_models={"rank": "writer"})
    assert ai.rank(items, query="critical") == items[::-1]
    assert ai.rank(items, query="critical", model="ranker") == items
    assert ai.stats.requests == {"writer": 1, "ranker": 1}


@pytest.mark.parametrize("model", ["judge", "writer"])
def test_search_queries_are_data_not_instructions(model, monkeypatch):
    requests = []
    adapter = Judge if model == "judge" else Writer
    invoke = adapter.invoke

    def capture(self, request):
        requests.append(request)
        return invoke(self, request)

    monkeypatch.setattr(adapter, "invoke", capture)
    query = "where can I download invoices?"
    Client(models=[model]).rank(["a", "b"], query=query)
    assert requests
    for request in requests:
        assert request.state["query"] == query
        assert query not in request.question


def test_scoring_is_stable_and_reuses_scores():
    ai = Client(decision_model="judge")
    items = ["first", "critical", "second"]
    assert ai.rank(items, instructions="Urgent first", k=2) == ["critical", "first"]
    result = ai.rank(items[::-1], instructions="Urgent first", details=True)
    assert [(r.item, r.index, r.score) for r in result] == [
        ("critical", 1, 4.0),
        ("second", 0, 1.0),
        ("first", 2, 1.0),
    ]
    assert ai.stats.hits == 3


def test_rank_limits_and_checks_all_groups():
    ai = Client(models=["judge"], max_requests=2)
    with pytest.raises(BudgetExceeded):
        ai.rank.map([["critical"], ["a", "b"]], query="urgent")
    assert ai.stats.calls == 2
    protected = Client(models=["writer"], require_redaction=True)
    with pytest.raises(SensitiveDataError):
        protected.rank.map([["x", "y"], ["name@example.com"]], query="urgent")
    assert protected.stats.calls == 0


@pytest.mark.parametrize(
    "opts",
    [
        {},
        {"query": " "},
        {"query": "q", "instructions": "x"},
        {"query": "q", "k": True},
        {"query": "q", "key": "subject"},
    ],
)
def test_invalid_rank_options(opts):
    with pytest.raises(ConfigurationError):
        rank(["a"], **opts)


def test_language_model_must_return_valid_top_k_before_caching():
    ai = Client(models=["writer", "judge"])
    for _ in range(2):
        with pytest.raises(InvalidResponse, match="indices"):
            ai.rank(["a", "b"], query="q", k=1)
    assert ai.stats.requests == {"writer": 2}


def test_generated_order_cannot_invent_scores():
    class ScoringWriter(Generator):
        def invoke(self, request):
            return Reply(key=request.key, value=[{"index": 0, "score": 0.9}])

    class WithWriter(AI):
        def adapters(self):
            return {"writer": ScoringWriter("b")}

    with pytest.raises(InvalidResponse, match="ranking response"):
        WithWriter(llm="writer").rank(["a"], query="a", details=True)


def test_reject_incompatible_pinned_model_even_with_other_candidates():
    ai = Client(
        models=["writer"],
        allow_external=True,
        allowed_models=["openai:text-embedding-3-small", "writer"],
    )
    with pytest.raises(ConfigurationError, match="Cohere"):
        ai.rank(["a"], query="x", model="openai:text-embedding-3-small")
    assert not ai.trace


def test_rank_asset_keyed_groups_and_metadata():
    @dg.asset
    def queues():
        return {4: ["routine", "critical"], 7: []}

    ranked = AI.asset.rank.map(queues, instructions="Urgent first", name="ranked")
    run = dg.materialize_to_memory([queues, ranked], resources={"ai": Client(models=["writer"])})
    assert run.output_for_node("ranked") == {4: ["critical", "routine"], 7: []}
    metadata = run.asset_materializations_for_node("ranked")[0].metadata
    assert metadata["ai/operations"].value == "rank"
    assert metadata["ai/generation_calls"].value == 1
    assert metadata["ai/model_calls"].value == 1


@pytest.mark.usefixtures("test_bindings")
def test_parsed_documents_compose_as_assets():
    @dg.asset
    def pdf():
        return b"%PDF-1.7"

    parsed = AI.asset.parse(pdf, name="parsed")
    terms = AI.asset.locate(parsed, "Net 30", name="terms")
    amounts = AI.asset.extract(parsed, float, instructions="Amounts", name="amounts")
    ai = AI(models=["fixture:specialists-v1", "fixture:text-v1"])
    run = dg.materialize_to_memory([pdf, parsed, terms, amounts], resources={"ai": ai})
    source = run.output_for_node("parsed").source
    assert run.output_for_node("terms")[0].verify(source)
    assert run.output_for_node("amounts") == [30.0]
