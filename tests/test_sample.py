import dagster as dg
import pytest

from dagster_ai import (
    AI,
    BudgetExceeded,
    ConfigurationError,
    Generator,
    InvalidResponse,
    Reply,
    sample,
)


@pytest.fixture
def draws(tmp_path):
    requests = []

    class Draw(Generator):
        def invoke(self, request):
            requests.append(request)
            n = request.schema["properties"]["records"]["minItems"]
            return Reply(key=request.key, value=[{"value": len(requests)}] * n)

    class Client(AI):
        def adapters(self):
            return {"draw": Draw("1")}

    return Client(llm="draw", concurrency=1, cache_path=str(tmp_path / "cache")), requests


def test_sample_independent_draws_across_workers(draws, monkeypatch):
    positions = iter([3, 7])
    monkeypatch.setattr("dagster_ai.plan.randint", lambda low, high: next(positions))
    ai, requests = draws
    assert ai.sample(int) == [1]
    assert type(ai)(**ai.model_dump()).sample(int) == [2]
    assert "Return only item 3" in requests[0].question
    assert "Return only item 7" in requests[1].question
    assert all(ai.runtime.store.get("cache", r.key) is None for r in requests)


def test_equal_contexts_get_independent_samples(draws):
    ai, requests = draws
    assert ai.sample.map(int, n=2, context={"a": "same", "b": "same"}) == {"a": [1, 1], "b": [2, 2]}
    assert len(requests) == 2
    assert all("shortlist" not in r.question for r in requests)


def test_flatten_keeps_the_sample_count_per_context(draws):
    ai, requests = draws
    assert ai.sample.map(int, n=2, context=["a", "b"], flatten=True).outputs() == [1, 1, 2, 2]
    assert len(requests) == 2
    with pytest.raises(BudgetExceeded):
        ai.with_limits(max_rows=3).sample.map(int, n=2, context=["a", "b"], flatten=True)
    assert len(requests) == 2


def test_sample_respects_count_and_routing(draws):
    ai, requests = draws
    ai = type(ai)(operation_models={"sample": "draw"}, max_rows=2)
    task = "Include one zero and one negative value."
    assert ai.sample(int, n=2, instructions=task) == [1, 1]
    assert task in requests[0].question
    with pytest.raises(BudgetExceeded):
        ai.sample.map(int, n=2, context=["a", "b"])
    assert len(requests) == 1


@pytest.mark.usefixtures("test_bindings")
def test_sample_rejects_short_batch():
    with pytest.raises(InvalidResponse):
        sample(int, n=4, llm="fixture:examples-v1")


def test_sample_asset(draws):
    ai, requests = draws
    asset = AI.asset.sample(int, n=2, vary_by="magnitude", name="numbers")
    result = dg.materialize_to_memory([asset], resources={"ai": ai})
    assert result.output_for_node("numbers") == [1, 1]
    meta = result.asset_materializations_for_node("numbers")[0].metadata
    assert meta["ai/operations"].value == "sample"
    assert meta["ai/outputs"].value == 2
    assert "magnitude" in requests[0].question


def test_default_variation_and_explicit_dimensions(draws):
    ai, requests = draws
    ai.sample(int, n=3)
    ai.sample.map(int, n=3, context=["x", "y"], vary_by="sign and order of magnitude")
    assert "meaningfully distinguish" in requests[0].question
    assert "most famous" in requests[0].question
    assert all("invent plausible details" in r.question for r in requests)
    assert all("choose known members" in r.question for r in requests)
    assert all("sign and order of magnitude" in r.question for r in requests[1:])
    assert all("meaningfully distinguish" not in r.question for r in requests[1:])


@pytest.mark.parametrize("bad", ["", "   ", 0.5, ["region"]])
def test_invalid_dimensions_before_dispatch(draws, bad):
    ai, requests = draws
    with pytest.raises(ConfigurationError, match="vary_by"):
        ai.sample(int, vary_by=bad)
    assert not requests
