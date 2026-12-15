"""Exercise Pydantic AI's real agent and schemas with local model implementations."""

import json
from typing import Literal

import pytest
from pydantic import BaseModel, Field
from pydantic_ai import models
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from dagster_ai import AI, ConfigurationError, InvalidResponse

pytestmark = pytest.mark.usefixtures("test_bindings")


@pytest.fixture
def completions(monkeypatch):
    """Control only the model reply. Let the real agent construct and parse the call."""
    calls = []
    replies = []

    async def complete(messages, info):
        (tool,) = info.output_tools
        calls.append(
            (messages[-1].parts[0].content, info.instructions, tool.parameters_json_schema)
        )
        return ModelResponse(parts=[ToolCallPart(tool.name, {"records": replies.pop(0)})])

    infer = models.infer_model

    def local(model, *args, **kwargs):
        return FunctionModel(complete) if model == "test" else infer(model, *args, **kwargs)

    monkeypatch.setattr(models, "infer_model", local)
    return calls, replies


def test_model_requests_are_disabled_by_default():
    with pytest.raises(RuntimeError, match="ALLOW_MODEL_REQUESTS"):
        models.check_allow_model_requests()


def test_local_generation_and_embeddings_need_no_provider():
    ai = AI(llm="test", embedding_model="test")
    text = ai.prompt("Write a query.")
    document = ai.embed(text)
    query = ai.embed(text, input_type="query")
    assert document.dimensions == query.dimensions == 8
    assert query.values == document.values
    assert query.space == document.space
    assert ai.stats.requests == {"test": 3}
    assert ai.stats.tokens > 0


def test_test_model_respects_allowlist_and_decision_boundary():
    with pytest.raises(ConfigurationError):
        AI(allowed_models=["fixture:text-v1"]).generate(int, model="test")
    ai = AI(decision_model="test")
    with pytest.raises(ConfigurationError):
        ai.decide("yes", "Agreed?")
    assert ai.stats.calls == 0


@pytest.mark.parametrize(
    "text, target, value",
    [
        ("one", int, 1),
        ("three dollars fifty", float, 3.5),
        ("one, TWO, three", list[int], [1, 2, 3]),
        ("1.0, 2.0, 3.0", list[float], [1.0, 2.0, 3.0]),
        ("red / blue", list[str], ["red", "blue"]),
        ("none", list[int], []),
    ],
)
def test_cast_sends_the_requested_shape(completions, text, target, value):
    calls, replies = completions
    replies.append([{"value": value}])
    ai = AI(llm="test")
    assert ai.cast(text, target) == value
    ((content, instructions, schema),) = calls
    assert json.loads(content) == {"text": text}
    assert "exactly one record" in instructions
    shape = schema["properties"]["records"]["items"]["properties"]["value"]
    if isinstance(value, list):
        assert shape["type"] == "array"
        shape = shape["items"]
        target = target.__args__[0]
    assert shape["type"] == {int: "integer", float: "number", str: "string"}[target]


def test_cast_routes_field_descriptions_and_custom_instructions(completions):
    class Location(BaseModel):
        city: str
        state: str = Field(description="Two-letter abbreviation")

    calls, replies = completions
    replies.append([{"city": "New York", "state": "NY"}])
    ai = AI(llm="test")
    row = ai.cast("the big apple", Location, instructions="Use US postal conventions.")
    assert row == Location(city="New York", state="NY")
    content, instructions, schema = calls[0]
    assert "Two-letter abbreviation" in json.dumps(schema)
    assert "Use US postal conventions." in instructions
    assert "the big apple" not in instructions and "the big apple" in content


def test_model_output_is_validated_before_caching(completions):
    calls, replies = completions
    replies.extend([[{"value": [True]}], [{"value": [1]}]])
    ai = AI(llm="test")
    with pytest.raises(InvalidResponse):
        ai.cast("one", list[int])
    assert ai.cast("one", list[int]) == [1]
    assert len(calls) == 2 and ai.stats.hits == 0


def test_generation_constrains_the_tool_and_preserves_decision_boundary(completions):
    class Example(BaseModel):
        text: str
        topic: Literal["billing", "pricing"] = Field(description="Select a topic")

    calls, replies = completions
    replies.append([{"text": "billing"}, {"text": "pricing"}])
    ai = AI(llm="test", decision_model="fixture:decisions-v1")
    rows = ai.generate(Example, n=2)
    assert [r.topic for r in rows] == ["billing", "pricing"]
    ((content, _, schema),) = calls
    assert "exactly 2" in content
    shape = schema["properties"]["records"]
    assert shape["minItems"] == shape["maxItems"] == 2
    assert "topic" not in json.dumps(schema)
    assert ai.stats.requests == {"test": 1, "fixture:decisions-v1": 2}
