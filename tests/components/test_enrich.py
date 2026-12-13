from types import SimpleNamespace

import pytest
from customer_intelligence.models import Reviewed, candidate

from dagster_ai import AI, ConfigurationError, EnrichComponent


@pytest.fixture
def enrich(monkeypatch):
    registry = SimpleNamespace(SCHEMAS={"Reviewed": Reviewed})
    monkeypatch.setattr("dagster_ai.components.base.import_module", lambda name: registry)
    return EnrichComponent(**(EnrichComponent.example | dict(output_type="Reviewed")))


def test_inherited_values_and_closed_fields(run_component, enrich):
    rows, meta = run_component(enrich, AI(decision_model="fixture:decisions-v1"), [candidate])
    (item,) = rows
    assert item.model_dump(include=set(type(candidate).model_fields)) == candidate.model_dump()
    assert item.accepted is True and item.team == "security" and item.topics == ["security"]
    assert meta["ai/generation_calls"] == 0
    assert meta["ai/decisions"] == 5
    assert meta["dagster/row_count"] == 1


@pytest.mark.parametrize("bad", [candidate, [candidate.model_dump()], [candidate, "mixed"]])
def test_requires_typed_batch(run_component, enrich, bad):
    with pytest.raises(ConfigurationError):
        run_component(enrich, AI(), bad)


def test_empty_batch(run_component, enrich):
    rows, meta = run_component(enrich, AI(), [])
    assert rows == [] and meta["dagster/row_count"] == 0
