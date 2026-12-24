from types import SimpleNamespace
from typing import Literal

import pytest
from pydantic import BaseModel, ValidationError

from dagster_ai import AI, BudgetExceeded, InvalidResponse, SampleComponent

pytestmark = pytest.mark.usefixtures("test_bindings")


def sample(**values):
    return SampleComponent(**(SampleComponent.example | values))


def test_synthetic_asset_has_no_upstream(run_component):
    items, meta = run_component(sample(), AI(llm="fixture:examples-v1"))
    assert len(items) == meta["dagster/row_count"] == 3
    assert items[0] == "Can I change my billing address?"
    assert meta["ai/synthetic"] is True
    assert meta["ai/operations"] == "sample"
    assert meta["ai/generation_calls"] == 1


def test_generated_records_use_decision_model_for_categories(monkeypatch, run_component):
    class Question(BaseModel):
        question: str
        team: Literal["billing", "security", "other"]

    registry = SimpleNamespace(SCHEMAS={"Question": Question})
    monkeypatch.setattr("dagster_ai.components.base.import_module", lambda name: registry)
    items, meta = run_component(
        sample(result_type="Question"),
        AI(llm="fixture:examples-v1", decision_model="fixture:decisions-v1"),
    )
    assert [q.team for q in items] == ["billing", "security", "other"]
    assert meta["ai/generation_calls"] == 1
    assert meta["ai/decisions"] == 3


def test_wrong_size_rejected(run_component):
    with pytest.raises(InvalidResponse):
        run_component(sample(n=4), AI(llm="fixture:examples-v1"))


def test_respects_worker_limit(run_component):
    with pytest.raises(BudgetExceeded):
        run_component(sample(), AI(max_rows=2))


@pytest.mark.parametrize("config", [dict(n=0), dict(instructions=" ")])
def test_invalid_examples(config):
    with pytest.raises(ValidationError):
        sample(**config)
