from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from dagster_ai import AI, CastComponent, ConfigurationError

pytestmark = pytest.mark.usefixtures("test_bindings")


def cast(result_type, **options):
    return CastComponent(**(CastComponent.example | dict(result_type=result_type, **options)))


@pytest.mark.parametrize(
    "target,text,value",
    [
        ("float", "three hundred dollars", 300.0),
        ("list[int]", "one two", [1, 2]),
    ],
)
def test_value_in_one_column(run_component, target, text, value):
    rows, meta = run_component(cast(target), AI(llm="fixture:text-v1"), [{"response": text}])
    assert rows == [{"response": text, "amount": value}]
    assert meta["ai/generation_calls"] == 1


def test_boolean_without_language_model(run_component):
    rows, meta = run_component(
        cast("bool", decision_model="fixture:decisions-v1"), AI(), [{"response": "yes"}]
    )
    assert rows[0]["amount"] is True
    assert meta["ai/generation_calls"] == 0


def test_registered_model_becomes_a_mapping(run_component, monkeypatch):
    class Place(BaseModel):
        city: str
        state: str

    registry = SimpleNamespace(SCHEMAS={"Place": Place})
    monkeypatch.setattr("dagster_ai.components.base.import_module", lambda name: registry)
    rows, _ = run_component(cast("Place"), AI(llm="fixture:text-v1"), [{"response": "NYC"}])
    assert rows[0]["amount"] == {"city": "New York", "state": "New York"}


@pytest.mark.parametrize("target", ["os.system", "Missing", "str()", "{{ hidden }}"])
def test_unknown_types_cannot_load_code(target, monkeypatch):
    import dagster as dg

    modules = []

    def project(name):
        modules.append(name)
        return SimpleNamespace(SCHEMAS={})

    monkeypatch.setattr("dagster_ai.components.base.import_module", project)
    with pytest.raises(ConfigurationError):
        cast(target).build_defs(dg.ComponentTree.for_test().load_context)
    assert all(m.endswith(".dagster_ai_registry") for m in modules)
