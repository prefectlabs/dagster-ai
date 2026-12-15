from types import SimpleNamespace

import pytest
from customer_intelligence.models import Commitment

from dagster_ai import AI, ConfigurationError, ExtractComponent, Source

pytestmark = pytest.mark.usefixtures("test_bindings")


def test_unpartitioned_extraction_and_evidence(run_component, monkeypatch):
    registry = SimpleNamespace(SCHEMAS={"Commitment": Commitment})
    monkeypatch.setattr("dagster_ai.components.base.import_module", lambda name: registry)
    text = "Alex: I’ll send the report by Friday.\nSam: I’ll check the figures."
    inputs = [
        Source(id="call", version="v2", text=text),
        Source(id="silence", version="1", text="No action items."),
    ]
    results, meta = run_component(
        ExtractComponent(**ExtractComponent.example),
        AI(llm="fixture:tasks-v1", decision_model="fixture:decisions-v1"),
        inputs,
    )
    assert [r.owner for r in results] == ["Alex", "Sam"]
    for row in results:
        cite = row.evidence
        assert (cite.source_id, cite.version) == ("call", "v2")
        assert text[cite.start : cite.end] == cite.quote
        assert row.accepted
    assert meta["outputs"] == meta["dagster/row_count"] == 2
    assert meta["ai/decisions"] == 2
    assert meta["ai/generation_calls"] == 2
    assert "Alex" not in str(meta)


def test_reject_unapproved_schema_before_inference(monkeypatch):
    import dagster as dg

    registry = SimpleNamespace(SCHEMAS={"Commitment": dict})
    monkeypatch.setattr("dagster_ai.components.base.import_module", lambda name: registry)
    with pytest.raises(ConfigurationError, match="Pydantic"):
        ExtractComponent(**ExtractComponent.example).build_defs(
            dg.ComponentTree.for_test().load_context
        )
