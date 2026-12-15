import json

import dagster as dg
import pytest
from pydantic_ai import models

from dagster_ai import (
    AI,
    ConfigurationError,
    DecisionAdapter,
    Reply,
    TransientError,
    label,
    metadata_for,
)

pytestmark = pytest.mark.usefixtures("test_bindings")


MODEL = "fixture:decisions-v1"


def metadata(run, name):
    return {k: v.value for k, v in run.asset_materializations_for_node(name)[0].metadata.items()}


def test_native_totals_across_helpers_resources_and_runs(tmp_path):
    secret = "secret-source-words"
    path = str(tmp_path / "private.sqlite")
    client = AI(decision_model=MODEL, cache_path=path)
    client.decide("outside asset", "secret criterion?")

    @dg.asset
    def routed(context, ai: AI):
        client.decide("outside asset", "secret criterion?")
        answer = ai.classify(secret, ["billing", "other"], instructions="secret prompt")
        label.map(["pricing", "billing"], ["pricing", "billing"], decision_model=MODEL)
        context.add_output_metadata({"rows": 2})
        return answer

    @dg.asset
    def downstream(routed):
        return client.decide("outside asset", "secret criterion?")

    for run_number in range(2):
        run = dg.materialize_to_memory(
            [routed, downstream], resources={"ai": AI(decision_model=MODEL, cache_path=path)}
        )
        data = metadata(run, "routed")
        assert data["ai/operations"] == "classify, decide, label"
        assert data["ai/model_calls"] == 3 - run_number
        assert data["ai/decisions"] == 5 - run_number
        assert data["ai/generation_calls"] == 0 and data["ai/cache_hits"] == 1 + run_number
        assert data["ai/inputs"] == data["ai/outputs"] == 4 and data["rows"] == 2
        assert data["ai/tokens"] == 0 and data["ai/elapsed_ms"] > 0
        assert data["ai/min_confidence"] == 1 and "secret" not in json.dumps(data)
        assert len(data["ai/provenance"]) == 3
        assert any(client.provenance(ref) for ref in data["ai/provenance"])
        later = metadata(run, "downstream")
        assert (
            later["ai/operations"] == "decide"
            and later["ai/model_calls"] == 0
            and later["ai/cache_hits"] == 1
        )


def test_pydantic_ai_tokens_cache_and_overlap(monkeypatch):
    monkeypatch.setenv("PYDANTIC_AI_NO_BANNER", "1")

    @dg.asset
    def summaries(ai: AI):
        ai.summarize("text")
        return ai.summarize("text")

    with models.override_allow_model_requests(False):
        result = dg.materialize_to_memory(
            [summaries],
            resources={"ai": AI(llm="test", allow_external=True, allowed_models=["test"])},
        )
    data = metadata(result, "summaries")
    assert data["ai/input_tokens"] > 0 and data["ai/output_tokens"] > 0
    assert data["ai/tokens"] == data["ai/input_tokens"] + data["ai/output_tokens"]
    assert data["ai/generation_calls"] == data["ai/model_calls"] == data["ai/cache_hits"] == 1
    assert data["ai/estimated_cost"] == "unknown" and data["ai/operations"] == "summarize"
    assert len(data["ai/schema_versions"]) == 1


def test_multi_asset_metadata_attribution():
    @dg.multi_asset(outs={"a": dg.AssetOut(), "b": dg.AssetOut()})
    def pair():
        ai = AI(decision_model=MODEL)
        ai.decide("unscoped", "question")
        with metadata_for("a"):
            left = ai.classify("billing", ["billing", "other"])
        with metadata_for("b"):
            right = ai.label("hello", ["a", "b"])
        with metadata_for("wrong"), pytest.raises(ConfigurationError):
            ai.decide("abc", "question")
        return left, right

    run = dg.materialize_to_memory([pair])
    info = {e.asset_key.path[0]: e.metadata for e in run.asset_materializations_for_node("pair")}
    assert info["a"]["ai/operations"].value == "classify"
    assert info["b"]["ai/operations"].value == "label"
    assert info["b"]["ai/decisions"].value == 2


def test_unknown_usage_stays_unknown_and_failures_do_not_publish():
    class Custom(DecisionAdapter):
        def invoke(self, request):
            if self.revision == "bad":
                raise TransientError("offline")
            return Reply(key=request.key, value=0.98, input_tokens=9, output_tokens=3)

    class Client(AI):
        def adapters(self):
            return {v: Custom(v, 0.10) for v in ["good", "bad"]}

    @dg.asset
    def retried():
        ai = Client(decision_model="bad")
        return ai.decide("x", "yes?", fallback="good")

    data = metadata(dg.materialize_to_memory([retried]), "retried")
    assert data["ai/errors"] == 1 and data["ai/model_calls"] == 2
    assert data["ai/tokens"] == "unknown" and data["ai/estimated_cost"] == 0.20

    @dg.asset
    def failed():
        return Client(decision_model="bad").decide("x", "yes?")

    run = dg.materialize_to_memory([failed], raise_on_error=False)
    assert not run.success and not run.asset_materializations_for_node("failed")


def test_direct_op_has_no_asset_metadata():
    @dg.op
    def decide_in_op():
        return AI(decision_model=MODEL).decide("hello", "agreed?")

    @dg.job
    def normal_job():
        decide_in_op()

    assert normal_job.execute_in_process().output_for_node("decide_in_op") is False


def test_usage_by_model_preserves_known_costs_and_usage():
    class Paid(DecisionAdapter):
        def invoke(self, request):
            return Reply(key=request.key, value=0.99, input_tokens=10, output_tokens=1)

    class Client(AI):
        def adapters(self):
            return {"priced": Paid("v1", 1e-7), "unknown": Paid("v1")}

    @dg.asset
    def mixed():
        ai = Client(decision_model="priced")
        ai.decide("one", "a?")
        ai.decide("one", "a?")
        ai.decide("two", "b?", model="unknown")
        return ai.decide("three", "c?")

    data = metadata(dg.materialize_to_memory([mixed]), "mixed")
    assert data["ai/elapsed_ms"] == round(data["ai/elapsed_ms"], 3)
    assert data["ai/tokens"] == 33 and data["ai/estimated_cost"] == "unknown"
    priced = data["ai/model_usage"]["priced"]
    assert priced["cache_hits"] == 1 and priced["model_calls"] == 2
    assert priced["tokens"] == 22 and priced["estimated_cost"] == 2e-7
    assert data["ai/model_usage"]["unknown"]["tokens"] == 11
