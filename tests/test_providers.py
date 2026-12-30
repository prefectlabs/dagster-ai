import json
from dataclasses import replace
from datetime import date

import httpx2 as httpx
import pytest
from customer_intelligence.models import Commitment
from pydantic import BaseModel, HttpUrl
from pydantic_ai import models

from dagster_ai import (
    AI,
    BudgetExceeded,
    ConfigurationError,
    DecisionInput,
    ExecutionError,
    InvalidResponse,
    Source,
    StructuredGenerator,
    TransientError,
)
from dagster_ai.tools import WEB, WEB_FETCH, WEB_SEARCH

pytestmark = pytest.mark.usefixtures("test_bindings")


JEV = "typesafe:jev-latest"
WRITER = "openai-chat:gpt-4o-mini"
EMBED = "openai:text-embedding-3-small"


@pytest.fixture
def transport(monkeypatch, offline_models):
    requests = []
    replies = []

    async def respond(self, request, **kwargs):
        body = json.loads(request.content)
        requests.append((str(request.url), {"headers": request.headers, "json": body}))
        response = replies.pop(0)
        if callable(response):
            response = response(body)
        response.request = request
        return response

    monkeypatch.setattr(httpx.AsyncClient, "send", respond)
    # Pydantic AI must build real provider requests to exercise the wire format.
    # Only lift its guard once the transport is replaced. The socket guard stays on.
    monkeypatch.setenv("TYPESAFE_BASE_URL", "https://api.typesafe.ai")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "dummy-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-secret")
    with models.override_allow_model_requests(True):
        yield (
            AI(
                allow_external=True,
                allowed_models=[JEV, WRITER, EMBED],
                decision_model=JEV,
                generator=WRITER,
                embedding_model=EMBED,
            ),
            requests,
            replies,
        )


def response(answers):
    return httpx.Response(
        200,
        json={
            "model": "pinned-jev",
            "answers": answers,
            "usage": {"input_tokens": 10, "output_tokens": 1},
        },
    )


def test_jev_wire_contract(transport):
    ai, requests, replies = transport
    replies.extend(
        [
            response({"q": {"type": "noul", "noul": 0.9, "confidence": 0.8}}),
            response(
                {
                    "q": {
                        "type": "choice",
                        "choice": "a",
                        "probabilities": {"a": 0.6, "b": 0.4},
                        "confidence": 0.2,
                    }
                }
            ),
            response({"q1": {"type": "noul", "noul": 0.1}, "q0": {"type": "noul", "noul": 0.91}}),
        ]
    )
    assert ai.decide("x", question="yes?")
    assert ai.classify("x", choices=["a", "b"]) == "a"
    assert ai.label("x", labels=["a", "b"]) == ["a"]
    url, request = requests[-1]
    assert (
        url == "https://api.typesafe.ai/v1/systemone"
        and request["headers"]["Authorization"] == "Bearer dummy-secret"
    )
    assert [q["type"] for q in request["json"]["questions"].values()] == ["noul", "noul"]
    assert ai.stats.tokens == 33 and ai.stats.estimated_cost == pytest.approx(30 * 0.042e-6)
    assert ai.trace[1]["confidence"] == 0.2 and ai.trace[1]["probabilities"]["a"] == 0.6
    assert ai.trace[0]["p_yes"] == 0.9 and "dummy-secret" not in str(ai.trace)


@pytest.mark.parametrize("model", [JEV, WRITER])
@pytest.mark.parametrize(
    "mode,options",
    [
        ("label", ["negative", "neutral", "positive"]),
        ("binary", ["negative", "positive"]),
        ("score", ["very negative", "negative", "neutral", "positive", "very positive"]),
    ],
)
def test_sentiment_rubric_reaches_the_provider(transport, model, mode, options):
    ai, requests, replies = transport
    ai = ai.model_copy(update={"field_inputs": {"sentiment": ["value"]}})
    focus = "Focus on the customer's reaction."
    # Inspect the actual outgoing request without supplying a canned sentiment.
    replies.append(httpx.Response(403))
    with pytest.raises(ExecutionError):
        ai.sentiment(-20, mode=mode, model=model, instructions=focus)
    ((_, request),) = requests
    body = request["json"]
    if model == JEV:
        question = body["questions"]["q"]
        assert body["state"] == {"value": -20}
        assert list(question["criteria"]) == options
        rubric = question["instructions"]
    else:
        system, evidence = body["messages"]
        assert json.loads(evidence["content"]) == {"value": -20}
        rubric, choices = system["content"].split("\nOptions: ")
        assert json.loads(choices) == options
    assert "attitude or feeling" in rubric
    assert "sign alone conveys no sentiment" in rubric
    assert "Interpret ratings in context" in rubric
    assert ("evenly mixed views as neutral" in rubric) == (mode != "binary")
    assert rubric.endswith(focus) and "-20" not in rubric


def test_jev_missing_key(transport):
    ai, _, replies = transport
    replies.append(response({"q0": {"type": "noul", "noul": 0.9}}))
    with pytest.raises(InvalidResponse):
        ai.label("x", labels=["a", "b"])


def test_jev_rank_uses_scored_decisions(transport):
    ai, requests, replies = transport

    def respond(body):
        levels = body["questions"]["q"]["criteria"]
        score = 4 if body["state"]["text"] == "urgent" else 0
        return response(
            {
                "q": {
                    "type": "score",
                    "score": float(score),
                    "confidence": 1.0,
                    "probabilities": {str(i): float(i == score) for i in range(len(levels))},
                    "legend": {str(i): t for i, t in enumerate(levels)},
                }
            }
        )

    replies.extend([respond, respond])
    results = ai.rank(["ordinary", "urgent"], instructions="Urgent first", model=JEV, details=True)
    assert results[0].index == 1 and results[0].score == 4
    assert len(requests) == 2


def _checks():
    return [
        DecisionInput(
            identity="private-id",
            field=field,
            revision="v1",
            question=q,
            evidence={"text": "Invoice attached"},
        )
        for field, q in [("invoice", "Is this an invoice?"), ("receipt", "Is this a receipt?")]
    ]


def _jev_client(**kwargs):
    return AI(
        decision_model=JEV,
        allow_external=True,
        allowed_models=[JEV],
        field_inputs={"invoice": ["text"], "receipt": ["text"]},
        **kwargs,
    )


@pytest.mark.parametrize("concurrency", [1, 4])
def test_jev_batches_questions_per_state_and_caches_individually(transport, concurrency):
    _, requests, replies = transport
    ai = _jev_client(max_requests=1, concurrency=concurrency)
    replies.append(
        response({"q1": {"type": "noul", "noul": 0.03}, "q0": {"type": "noul", "noul": 0.96}})
    )
    a, b = _checks()
    assert ai.decide.map({"a": a, "b": b}) == {"a": True, "b": False}
    assert ai.decide.map([b, a]).outputs() == [False, True]
    assert ai.stats.calls == 1 and ai.stats.hits == 2 and ai.stats.tokens == 11
    assert ai.stats.judgments == {"invoice": 1, "receipt": 1}
    assert sum(event.get("decisions", 0) for event in ai.trace) == 2
    assert len(requests) == 1
    body = requests[0][1]["json"]
    assert body["state"] == a.evidence
    assert "private-id" not in str(body)
    assert [q["instructions"] for q in body["questions"].values()] == [a.question, b.question]


@pytest.mark.parametrize(
    "change",
    [{"revision": "v2"}, {"identity": "another-id"}, {"evidence": {"text": "Receipt attached"}}],
)
def test_jev_never_combines_different_rows_or_projections(transport, change):
    _, requests, replies = transport
    ai = _jev_client()
    a, b = _checks()
    replies.extend([response({"q": {"type": "noul", "noul": 0.95}}) for _ in range(2)])
    assert ai.decide.map([a, replace(b, **change)]).outputs() == [True, True]
    assert len(requests) == 2


def test_jev_separates_independent_rows(transport):
    ai, requests, replies = transport
    replies.extend([response({"q": {"type": "noul", "noul": 0.95}}) for _ in range(2)])
    assert ai.decide.map(["a", "b"], "Send?").outputs() == [True, True]
    assert sorted(req["json"]["state"]["text"] for _, req in requests) == ["a", "b"]


def test_jev_shared_question_retry_is_one_attempt_for_the_group(transport):
    _, requests, replies = transport
    ai = _jev_client(max_requests=2, retries=1)
    replies.extend(
        [
            httpx.Response(503),
            response({"q0": {"type": "noul", "noul": 1.0}, "q1": {"type": "noul", "noul": 0.0}}),
        ]
    )
    assert ai.decide.map(_checks()).outputs() == [True, False]
    assert len(requests) == ai.stats.calls == 2


def test_jev_rejects_missing_answers_without_cache_writes(transport):
    _, requests, replies = transport
    ai = _jev_client()
    replies.extend([response({"q0": {"type": "noul", "noul": 0.95}}) for _ in range(2)])
    for _ in range(2):
        with pytest.raises(InvalidResponse):
            ai.decide.map(_checks())
    assert len(requests) == 2 and not ai.stats.hits


def test_provider_denial_no_retry(transport):
    ai, requests, replies = transport
    replies.append(httpx.Response(403))
    with pytest.raises(ExecutionError):
        ai.decide("x", question="?")
    assert len(requests) == 1


@pytest.mark.parametrize(
    "options", [{"allow_external": False}, {"allowed_models": []}, {"allowed_models": [WRITER]}]
)
def test_access_policy_overrides_configured_role(transport, options):
    with pytest.raises(ConfigurationError):
        AI(decision_model=JEV, **options).decide("x", question="?")
    assert not transport[1]


def test_structured_generation_contract(transport):
    ai, requests, replies = transport
    quote = "Nia: I’ll send it."
    records = [dict(task="send it", owner="Nia", due=None, evidence=quote)]

    def completion(body):
        tool = body["tools"][0]["function"]
        assert "accepted" not in json.dumps(tool)
        return httpx.Response(
            200,
            json={
                "id": "test",
                "created": 1,
                "model": "gpt-4o-mini",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "answer",
                                    "type": "function",
                                    "function": {
                                        "name": tool["name"],
                                        "arguments": json.dumps({"records": records}),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
            },
        )

    replies.extend([completion, response({"q": {"type": "noul", "noul": 0.98}})])
    assert ai.extract(quote, Commitment)[0].accepted is True
    assert len(requests) == 2
    assert "accepted" not in json.dumps(requests[0][1]["json"])
    assert len(requests[0][1]["json"]["tools"]) == 1
    assert ai.stats.tokens == 39


def test_embeddings(transport):
    ai, requests, replies = transport
    replies.extend(
        [
            httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "text-embedding-3-small",
                    "data": [{"embedding": [1.0, 0.0, 0.0], "index": 0, "object": "embedding"}],
                    "usage": {"prompt_tokens": 5, "total_tokens": 5},
                },
            )
            for _ in range(2)
        ]
    )
    doc = ai.embed("invoices")
    query = ai.embed("invoices", input_type="query")
    assert query.similarity(doc) == 1 and doc.dimensions == 3
    assert ai.embed("invoices") == doc and ai.stats.hits == 1
    assert len(requests) == 2 and ai.stats.tokens == 10
    assert requests[0][0].endswith("/embeddings")
    with pytest.raises(ConfigurationError):
        ai.embed("x", input_type="unknown")


@pytest.mark.parametrize("model", [EMBED, "test"])
def test_decisions_reject_incompatible_models(transport, model):
    _, requests, _ = transport
    ai = AI(generator=WRITER, decision_model=model, models=[JEV])
    with pytest.raises(ConfigurationError):
        ai.extract("call", Commitment)
    with pytest.raises(ConfigurationError):
        ai.decide("x", question="?", model=JEV, fallback=model)
    with pytest.raises(ConfigurationError):
        ai.label("x", labels=["a"])
    with pytest.raises(ConfigurationError):
        ai.classify("x", choices=["a", "b"])
    assert requests == [] and ai.stats.calls == 0


def test_text_only_profile_skips_decisions(monkeypatch):
    infer = models.infer_model_profile
    name = "openai:plain-text"
    monkeypatch.setattr(
        models,
        "infer_model_profile",
        lambda id: (
            {"supports_tools": False, "supports_json_schema_output": False}
            if id == name
            else infer(id)
        ),
    )
    plan = AI(models=[name, JEV]).plan(Commitment)
    assert [s["model"] for s in plan] == [name, JEV]


def test_transient_error(transport):
    ai, requests, replies = transport
    replies.append(httpx.Response(503, json={"error": "temporary"}))
    with pytest.raises(TransientError):
        ai.decide("x", question="?")
    assert len(requests) == 1


def test_different_reported_embedding_revisions(transport):
    ai, _, replies = transport
    replies.extend(
        [
            httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": revision,
                    "data": [{"embedding": [1.0, 0.0], "index": 0, "object": "embedding"}],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
            for revision in ("revision-1", "revision-2")
        ]
    )
    doc = ai.embed("past invoices")
    query = ai.embed("billing", input_type="query")
    assert ai.embed("past invoices").space == doc.space
    with pytest.raises(ConfigurationError):
        query.similarity(doc)


def test_decision_field_and_fallback_rejected_before_any_call(transport):
    from pydantic import BaseModel, Field

    from dagster_ai import Citation

    class Details(BaseModel):
        task: str
        accepted: bool | None = Field(description="Did the owner agree?")

    class Batch(BaseModel):
        tasks: list[Details]
        evidence: Citation

    for option in ("fallbacks", "field_models"):
        client = AI(
            decision_model=JEV,
            generator=WRITER,
            **{option: {"Batch.tasks.accepted": EMBED}},
        )
        with pytest.raises(ConfigurationError, match="tasks.accepted"):
            client.extract("sample", Batch)
        assert client.stats.calls == 0
    assert not transport[1]


def test_missing_integration(transport):
    bad = "nonexistent-provider:unknown"
    client = AI(generator=bad, decision_model=JEV, allow_external=True, allowed_models=[bad, JEV])
    with pytest.raises(ConfigurationError):
        client.plan(Commitment)
    assert not transport[1]


def test_pydantic_ai_offline_test_model():
    from pydantic import BaseModel

    class Notes(BaseModel):
        notes: str

    ai = AI(generator="test")
    with models.override_allow_model_requests(False):
        annotated = ai.prompt("Write notes", Notes, context={"id": 7})
    assert annotated.notes
    assert ai.stats.generations == 1


@pytest.mark.parametrize(
    "model", [WRITER, "anthropic:claude-sonnet-4-5", "google:gemini-2.5-flash"]
)
def test_provider_name_planning_without_credentials(model, monkeypatch):
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "TYPESAFE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    ai = AI(models=[model])
    plan = ai.plan(Commitment)
    assert [s["model"] for s in plan] == [model, model]
    assert ai.stats.calls == 0


def test_jev_score_and_confidence(transport):
    ai, requests, replies = transport
    replies.append(
        response(
            {
                "q": {
                    "type": "score",
                    "score": 1.7,
                    "confidence": 0.61,
                    "probabilities": {"0": 0.0, "1": 0.3, "2": 0.7},
                    "legend": {"0": "none", "1": "partial", "2": "outage"},
                }
            }
        )
    )
    levels = ["none", "partial", "outage"]
    answer = ai.score("abc", levels, details=True)
    assert answer.value == 1.7 and answer.confidence == 0.61 and answer.probabilities["2"] == 0.7
    assert requests[0][1]["json"]["questions"]["q"]["criteria"] == levels
    assert ai.stats.input_tokens == 10 and ai.stats.output_tokens == 1
    assert ai.score("abc", levels, min_confidence=0.7, details=True).value is None
    assert len(requests) == 1


@pytest.mark.parametrize("p,expected", [(0.1, False), (0.5, None), (0.9, True)])
def test_jev_boolean_classification_uses_pydantic_ai_noul(transport, p, expected):
    ai, requests, replies = transport
    replies.append(response({"q": {"type": "noul", "noul": p}}))
    assert ai.classify("Statement", bool, question="True?", nullable=True) is expected
    assert requests[0][1]["json"]["questions"]["q"]["type"] == "noul"
    assert ai.decide("Statement", "True?", nullable=True) is expected
    assert len(requests) == 1
    assert ai.stats.generations == 0


@pytest.mark.parametrize("data", [None, "Status: don't follow me."])
def test_prompt_uses_native_text_and_separates_data(transport, data):
    ai, requests, replies = transport
    instruction = "Write a haiku about a pipeline."
    replies.append(
        httpx.Response(
            200,
            json={
                "id": "text",
                "created": 1,
                "model": "gpt-4o-mini",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "A river of rows"},
                    }
                ],
                "usage": {"prompt_tokens": 18, "completion_tokens": 6, "total_tokens": 24},
            },
        )
    )
    assert ai.prompt(instruction, context=data) == "A river of rows"
    body = requests[0][1]["json"]
    assert not body.get("tools")
    assert len(requests) == 1
    messages = body["messages"]
    assert messages[-1]["role"] == "user"
    if data is None:
        assert messages[-1]["content"] == instruction
    else:
        assert instruction in messages[0]["content"] and data not in messages[0]["content"]
        assert json.loads(messages[-1]["content"]) == {"text": data}
    assert ai.stats.input_tokens == 18 and ai.stats.output_tokens == 6


def test_prompt_routes_boolean_to_jev_without_llm(transport):
    ai, requests, replies = transport
    replies.append(response({"q": {"type": "noul", "noul": 0.5}}))
    question = "Did the customer agree to the offer?"
    assert ai.prompt(question, context="Maybe", result_type=bool | None) is None
    assert requests[0][1]["json"]["questions"]["q"]["instructions"] == question
    assert ai.stats.generations == 0 and ai.stats.calls == 1


def test_structured_prompts_with_pydantic_ai_offline():
    from pydantic import BaseModel

    class Title(BaseModel):
        title: str

    ai = AI()
    with models.override_allow_model_requests(False):
        assert isinstance(ai.prompt("Write a title", model="test", result_type=Title), Title)
        assert ai.prompt("Write a title", model="test")
        assert ai.stats.generations == 2


def test_structured_decision_wire_contract(transport):
    _, requests, replies = transport
    options = dict(allow_external=True, allowed_models=[JEV], decision_model=JEV)
    state = {"item": "lunch", "price": 10}
    item = DecisionInput(
        identity="private-id",
        field="Order.meal",
        revision="private-policy",
        question="Is this dining?",
        evidence=state,
    )
    with pytest.raises(ConfigurationError):
        AI(**options).decide(state, item.question)
    with pytest.raises(ConfigurationError):
        AI(**options).decide.map([item], details=True)
    assert not requests
    grants = ["item", "price", "memo"]
    ai = AI(**options, field_inputs={"Order.meal": grants, "decide": grants})
    replies.extend([response({"q": {"type": "noul", "noul": 0.93}}) for _ in range(2)])
    (result,) = ai.decide.map([item], details=True).outputs()
    assert ai.decide(state, item.question) is True
    assert len(requests) == 2
    for _, request in requests:
        body = request["json"]
        assert body["state"] == state
        assert body["questions"]["q"]["instructions"] == item.question
        assert "private" not in str(body) and item.field not in str(body)
    assert result.configured_revision == JEV and result.reported_revision == "pinned-jev"
    assert result.p_yes == 0.93 and ai.stats.tokens == 22


def embedding_response(vectors):
    return httpx.Response(
        200,
        json={
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [
                {"embedding": v, "index": i, "object": "embedding"} for i, v in enumerate(vectors)
            ],
            "usage": {"prompt_tokens": 7, "total_tokens": 7},
        },
    )


def test_embedding_batch_order_cache_and_usage(transport):
    ai, requests, replies = transport
    replies.extend([embedding_response([[1.0, 0.0], [0.0, 1.0]]), embedding_response([[0.5, 0.5]])])
    docs = ai.embed.map({"a": "one", "b": "two", "c": "one"})
    assert list(docs) == ["a", "b", "c"]
    assert docs["a"] == docs["c"] and docs["b"] != docs["a"]
    assert requests[0][1]["json"]["input"] == ["one", "two"]
    assert ai.stats.tokens == 7
    assert ai.embed.map(["two", "three"])[0].output == docs["b"]
    assert len(requests) == 2 and ai.stats.hits == 1 and ai.stats.tokens == 14


def test_embedding_batches_are_account_scoped(transport):
    ai, requests, replies = transport
    replies.extend([embedding_response([[1.0]]), embedding_response([[1.0]])])
    ai.embed.map([Source(id="doc", version="1", account=a, text=a) for a in ("one", "two")])
    assert len(requests) == 2


def test_embedding_batch_rejects_partial_reply(transport):
    ai, requests, replies = transport
    replies.extend([embedding_response([[1.0]]), embedding_response([[1.0], [2.0]])])
    with pytest.raises(InvalidResponse):
        ai.embed.map(["one", "two"])
    assert len(ai.embed.map(["one", "two"])) == 2
    assert len(requests) == 2 and not ai.stats.hits


def test_embedding_batch_limit(transport):
    ai, requests, replies = transport
    ai = ai.model_copy(update={"concurrency": 1, "max_requests": 2})
    replies.extend([embedding_response([[1.0]] * 32), embedding_response([[2.0]])])
    inputs = [f"doc {i}" for i in range(33)]
    vectors = ai.embed.map(inputs).outputs()
    assert len(vectors) == 33 and vectors[-1] != vectors[0]
    assert len(requests) == 2
    assert requests[0][1]["json"]["input"] == inputs[:32]


def test_embedding_payload_limit_splits_batch(transport):
    ai, requests, replies = transport
    ai = ai.model_copy(update={"max_bytes": 500})
    replies.extend([embedding_response([[1.0]]), embedding_response([[2.0]])])
    assert len(ai.embed.map(["a" * 200, "b" * 200])) == 2
    assert len(requests) == 2


@pytest.mark.parametrize(
    "name,preset,expected",
    [
        ("openai:gpt-6.1-terra", WEB, {"web_search"}),
        ("anthropic:claude-sonnet-5-5", WEB, {"web_search", "web_fetch"}),
        ("anthropic:claude-sonnet-5-5", WEB_SEARCH, {"web_search"}),
        ("anthropic:claude-sonnet-5-5", WEB_FETCH, {"web_fetch"}),
    ],
)
def test_web_preset_offers_provider_tools_without_forcing_a_call(
    transport, monkeypatch, name, preset, expected
):
    _, requests, replies = transport
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-secret")
    if name.startswith("openai:"):
        data = {
            "id": "resp_offline",
            "created_at": 1,
            "model": "gpt-6.1-terra",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "done", "annotations": []}],
                }
            ],
        }
    else:
        data = {
            "id": "msg_offline",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [{"type": "text", "text": "done"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 20, "output_tokens": 1},
        }
    replies.append(httpx.Response(200, json=data))
    assert AI(llm=name).prompt("Find", tools=preset) == "done"
    tools = requests[0][1]["json"]["tools"]
    assert {tool.get("name", tool["type"]) for tool in tools} == expected


def test_fetch_only_requires_native_support(transport):
    _, requests, _ = transport
    with pytest.raises(ConfigurationError):
        AI(llm="openai:gpt-6.1-terra").prompt("Read a page", tools=WEB_FETCH)
    assert not requests


def test_web_search_and_typed_list_in_one_request(transport):
    class Article(BaseModel):
        url: HttpUrl
        published: date

    _, requests, replies = transport
    article = {"url": "https://example.com/post", "published": "2026-11-02"}

    def answer(body):
        (output,) = [tool for tool in body["tools"] if tool["type"] == "function"]
        return httpx.Response(
            200,
            json={
                "id": "resp_article",
                "created_at": 1,
                "model": "gpt-6.1-terra",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "id": "ws_1",
                        "type": "web_search_call",
                        "status": "completed",
                        "action": {"type": "search", "query": "recent articles"},
                    },
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "c1",
                        "name": output["name"],
                        "arguments": json.dumps({"response": [article]}),
                    },
                ],
            },
        )

    replies.append(answer)
    ai = AI()
    assert ai.prompt("Find recent articles", list[Article], tools=WEB) == [Article(**article)]
    assert len(requests) == ai.stats.calls == 1
    assert ai.trace[0]["tool_calls"] == 1


def text_response(tokens=1_000_000, model="gpt-4o-mini"):
    usage = {"prompt_tokens": tokens, "completion_tokens": 0, "total_tokens": tokens}
    return httpx.Response(
        200,
        json={
            "id": "text",
            "created": 1,
            "model": model,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Done"},
                }
            ],
            **({"usage": usage} if tokens else {}),
        },
    )


@pytest.fixture
def priced(transport):
    """A million input tokens of gpt-4o-mini cost $0.15."""
    _, requests, replies = transport

    def client(model=WRITER, **options):
        return AI(llm=model, allow_external=True, allowed_models=[model], **options)

    return client, requests, replies


def test_generation_is_priced_and_a_cache_hit_is_free(priced):
    client, _, replies = priced
    replies.append(text_response())
    ai = client()
    ai.prompt("one")
    ai.prompt("one")
    assert ai.stats.hits == 1 and ai.stats.estimated_cost == pytest.approx(0.15)


def test_embeddings_are_priced(transport):
    ai, _, replies = transport
    replies.append(embedding_response([[1.0]]))
    ai.embed("text")
    assert ai.stats.estimated_cost == pytest.approx(7 * 0.02e-6)


def test_unrecognized_reported_model_uses_the_requested_price(priced):
    client, _, replies = priced
    replies.append(text_response(model="internal-snapshot"))
    ai = client()
    ai.prompt("one")
    assert ai.stats.estimated_cost == pytest.approx(0.15)


def test_max_cost_stops_after_reported_spending_reaches_it(priced):
    client, requests, replies = priced
    replies.extend([text_response(), text_response()])
    ai = client(max_cost=0.2)
    ai.prompt("one")
    # The second response takes spending past the limit and is still returned.
    assert ai.prompt("two") == "Done"
    with pytest.raises(BudgetExceeded, match="cost limit"):
        ai.prompt("three")
    assert ai.prompt("two") == "Done"
    assert len(requests) == 2 and ai.stats.estimated_cost == pytest.approx(0.3)


def test_max_cost_counts_agent_turns(priced):
    client, requests, replies = priced
    replies.append(text_response())
    ai = client(max_cost=0.1)
    assert ai.prompt("one", tools=[]) == "Done"
    with pytest.raises(BudgetExceeded, match="cost limit"):
        ai.prompt("two", tools=[])
    assert len(requests) == 1 and ai.stats.estimated_cost == pytest.approx(0.15)


@pytest.mark.parametrize("options", [{}, {"tools": []}])
def test_max_cost_blocks_unlisted_models_before_the_request(priced, options):
    client, requests, _ = priced
    model = "openai-chat:my-finetune"
    with pytest.raises(BudgetExceeded, match="unknown price for openai-chat:my-finetune"):
        client(model, max_cost=1).prompt("one", **options)
    assert not requests


@pytest.mark.parametrize("options", [{}, {"tools": []}])
def test_max_cost_stops_when_a_response_omits_usage(priced, options):
    client, requests, replies = priced
    replies.append(text_response(tokens=0))
    ai = client(max_cost=1)
    assert ai.prompt("one", **options) == "Done"
    with pytest.raises(BudgetExceeded, match="usage"):
        ai.prompt("two", **options)
    assert len(requests) == 1 and ai.stats.estimated_cost is None


def test_max_cost_allows_retrying_a_failed_request(priced):
    client, requests, replies = priced
    replies.extend([httpx.Response(503), text_response()])
    assert client(max_cost=1, retries=1).prompt("one") == "Done"
    assert len(requests) == 2


@pytest.mark.parametrize("options", [{}, {"tools": []}])
def test_declared_price_overrides_the_listed_price(priced, options):
    _, requests, replies = priced

    class Negotiated(AI):
        def adapters(self):
            return {"writer": StructuredGenerator(WRITER, estimated_cost=0.01)}

    replies.append(text_response())
    ai = Negotiated(llm="writer", max_cost=0.015, allow_external=True, allowed_models=["writer"])
    ai.prompt("one", **options)
    assert ai.stats.estimated_cost == 0.01
    with pytest.raises(BudgetExceeded, match="cost limit"):
        ai.prompt("two", **options)
    assert len(requests) == 1
