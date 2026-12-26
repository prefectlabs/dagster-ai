"""Exercise the Pydantic AI loop locally. Only the model responses are scripted."""

from datetime import date
from typing import Literal

import dagster as dg
import pytest
from pydantic import BaseModel, HttpUrl
from pydantic_ai import models
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from dagster_ai import (
    AI,
    BudgetExceeded,
    ConfigurationError,
    ExecutionError,
    Generator,
    InvalidResponse,
    SensitiveDataError,
    Source,
    StructuredGenerator,
)
from dagster_ai.tools import WEB


class Local(AI):
    llm: str = "local"

    def adapters(self):
        return {"local": StructuredGenerator("test")}


class Post(BaseModel):
    url: HttpUrl
    published: date
    live: bool
    kind: Literal["release", "event"]


@pytest.fixture
def script(monkeypatch):
    calls, responses = [], []

    async def complete(messages, info):
        calls.append((messages, info))
        part = responses.pop(0)
        if isinstance(part, dict):
            part = ToolCallPart(info.output_tools[0].name, part)
        return ModelResponse(parts=[part])

    infer = models.infer_model

    def local(model, *args, **kwargs):
        if model == "test":
            return FunctionModel(complete)
        return infer(model, *args, **kwargs)

    monkeypatch.setattr(models, "infer_model", local)
    return calls, responses


def test_one_agent_owns_whole_typed_output(script):
    calls, replies = script
    fetched = []

    def read(slug: str) -> str:
        fetched.append(slug)
        return "Private release note"

    post = dict(url="https://example.com/a", published="2026-04-01", live=True, kind="release")
    replies.extend([ToolCallPart("read", {"slug": "a"}), {"response": [post]}])
    ai = Local(decision_model="unused")
    assert ai.prompt("Find posts", list[Post], context={"site": "example.com"}, tools=[read]) == [
        Post(**post)
    ]
    assert fetched == ["a"]
    assert "available evidence" in calls[0][1].instructions
    last = calls[1][0][-1].parts[0]
    assert isinstance(last, ToolReturnPart) and last.content == "Private release note"
    assert ai.stats.calls == ai.stats.generations == 2
    assert [e["tool_calls"] for e in ai.trace] == [1, 0]
    assert "Private release note" not in str(ai.trace)


def test_flatten_removes_only_the_mapped_grouping(script):
    calls, replies = script
    replies.extend([{"response": [[1, 2], []]}, {"response": []}, {"response": [[3]]}])
    result = (
        Local(concurrency=1)
        .prompt.map(
            ["a", "b", "c"],
            list[list[int]],
            instructions="Group the numbers",
            tools=[],
            flatten=True,
        )
        .outputs()
    )
    assert result == [[1, 2], [], [3]]
    assert len(calls) == 3


def test_output_validation_retries_with_no_function_tools(script):
    calls, replies = script
    replies.extend([{"response": "invalid"}, {"response": 42}])
    ai = Local()
    assert ai.prompt("How many?", int, tools=[], agent_retries=1) == 42
    assert ai.stats.calls == len(calls) == 2


def test_no_validation_retry(script):
    calls, replies = script
    replies.append({"response": "invalid"})
    with pytest.raises(InvalidResponse):
        Local().prompt("How many?", int, tools=[], agent_retries=0)
    assert len(calls) == 1


def test_keyed_mapping_runs_fresh_per_context(script):
    calls, replies = script
    replies.extend(TextPart(str(i)) for i in range(3))
    ai = Local(concurrency=1)
    assert ai.prompt.map({"a": "x", "b": "x"}, instructions="Find", tools=[]) == {
        "a": "0",
        "b": "1",
    }
    assert ai.prompt("Find", context="x", tools=[]) == "2"
    assert len(calls) == 3 and ai.stats.hits == 0


@pytest.mark.parametrize("settings,options", [({"max_requests": 1}, {}), ({}, {"max_turns": 1})])
def test_next_turn_obeys_limits(script, settings, options):
    calls, replies = script

    def read() -> str:
        return "ok"

    replies.append(ToolCallPart("read", {}))
    with pytest.raises(BudgetExceeded):
        Local(**settings).prompt("Find", tools=[read], **options)
    assert len(calls) == 1


def reply_with_usage(monkeypatch, input_tokens):
    async def complete(messages, info):
        usage = RequestUsage(input_tokens=input_tokens)
        return ModelResponse(parts=[TextPart("done")], usage=usage)

    infer = models.infer_model

    def local(model, *args, **kwargs):
        if model == "test":
            return FunctionModel(complete)
        return infer(model, *args, **kwargs)

    monkeypatch.setattr(models, "infer_model", local)


def test_provider_tool_results_may_exceed_the_turn_reservation(monkeypatch):
    reply_with_usage(monkeypatch, 50_000)
    ai = Local()

    assert ai.prompt("Find", tools=WEB) == "done"
    assert ai.stats.tokens == 50_000


def test_provider_tool_results_still_count_against_max_tokens(monkeypatch):
    reply_with_usage(monkeypatch, 50_000)

    with pytest.raises(BudgetExceeded, match="token allowance"):
        Local(max_tokens=20_000).prompt("Find", tools=WEB)


def test_turn_without_provider_tools_keeps_its_reservation(monkeypatch):
    reply_with_usage(monkeypatch, 50_000)

    with pytest.raises(BudgetExceeded, match="exceeded reservation"):
        Local().prompt("Find", tools=[])


@pytest.mark.parametrize("settings", [{"max_bytes": 1}, {"max_tokens": 1}, {"max_cost": 1}])
def test_limits_before_first_request(script, settings):
    calls, _ = script
    with pytest.raises(BudgetExceeded):
        Local(**settings).prompt("Find", tools=[])
    assert not calls


def test_guard_checks_tool_results_before_next_turn(script):
    calls, replies = script

    def lookup() -> str:
        return "pat@example.com"

    replies.append(ToolCallPart("lookup", {}))
    ai = Local(require_redaction=True)
    with pytest.raises(SensitiveDataError):
        ai.prompt("Find", tools=[lookup])
    assert len(calls) == 1 and "pat@example.com" not in str(ai.trace)


def test_tool_errors_do_not_leak_or_repeat(script):
    calls, replies = script

    def fail() -> str:
        raise RuntimeError("sensitive contents")

    replies.append(ToolCallPart("fail", {}))
    ai = Local(retries=2)
    with pytest.raises(ExecutionError) as exc:
        ai.prompt("Find", tools=[fail])
    assert len(calls) == 1 and "sensitive contents" not in str(exc.value)


@pytest.mark.parametrize(
    "options",
    [
        {"tools": "web"},
        {"tools": tuple(WEB)},
        {"tools": [object()]},
        {"tools": [], "max_turns": 0},
        {"tools": [], "agent_retries": -1},
        {"tools": [], "decision_model": "unused"},
        {"tools": [], "context": Source(id="q", version="1", text="data", account="two")},
    ],
)
def test_invalid_configuration(script, options):
    calls, _ = script
    with pytest.raises(ConfigurationError):
        Local(account="one").prompt(instructions="Find", **options)
    assert not calls


def test_model_access_checked_before_web(script):
    calls, _ = script
    with pytest.raises(ConfigurationError):
        Local(allow_external=False).prompt("Find", tools=WEB)
    assert not calls


def test_asset_metadata_includes_both_turns(script):
    def lookup() -> str:
        return "private"

    _, replies = script
    replies.extend([ToolCallPart("lookup", {}), TextPart("done")])
    asset = AI.asset.prompt(instructions="Find", tools=[lookup], name="answer")
    run = dg.materialize_to_memory([asset], resources={"ai": Local()})
    assert run.output_for_node("answer") == "done"
    metadata = run.asset_materializations_for_node("answer")[0].metadata
    assert metadata["ai/model_calls"].value == 2
    assert metadata["ai/tool_calls"].value == 1
    assert "private" not in str(metadata)


def test_cross_account_tool_result_never_reaches_model(script):
    calls, replies = script

    def read() -> dict[str, str]:
        return {"account": "two", "value": "restricted"}

    replies.append(ToolCallPart("read", {}))
    with pytest.raises(ConfigurationError, match="account mismatch"):
        Local(account="one").prompt("Find", tools=[read])
    assert len(calls) == 1


def test_insufficient_batch_allowance_precedes_any_calls(script):
    calls, _ = script
    with pytest.raises(BudgetExceeded):
        Local(max_requests=1).prompt.map(["a", "a"], instructions="Find", tools=[])
    assert not calls


def test_async_tool_with_oversized_result(script):
    calls, replies = script

    async def lookup() -> str:
        return "x" * 30000

    replies.append(ToolCallPart("lookup", {}))
    with pytest.raises(BudgetExceeded):
        Local(max_bytes=16000).prompt("Find", tools=[lookup])
    assert len(calls) == 1


def test_agent_cannot_use_an_arbitrary_generation_binding():
    class Custom(AI):
        def adapters(self):
            return {"custom": Generator("local")}

    with pytest.raises(ConfigurationError, match="Pydantic AI"):
        Custom(llm="custom").prompt("Find", tools=WEB)


def test_presets_live_in_the_tools_module():
    import dagster_ai

    for name in ("WEB", "WEB_SEARCH", "WEB_FETCH", "Tool"):
        assert hasattr(dagster_ai.tools, name)
        assert not hasattr(dagster_ai, name)


def test_web_composes_with_a_function_without_modifying_the_shared_list(script):
    calls, replies = script

    def local_version() -> str:
        return "1.0"

    replies.extend([TextPart("1.0"), TextPart("2.0")])
    ai = Local()
    assert ai.prompt("Compare releases", tools=WEB + [local_version]) == "1.0"
    assert ai.prompt("Latest release", tools=WEB) == "2.0"
    assert [t.name for t in calls[0][1].function_tools] == ["local_version"]
    assert calls[1][1].function_tools == []
    for _, info in calls:
        assert any(t.kind == "web_search" for t in info.model_request_parameters.native_tools)
