"""Run the SDKs with test credentials and replace only the HTTP transport."""

import json

import dagster as dg
import httpx2 as httpx
import pytest
from pydantic import ValidationError
from pydantic_ai import models

from dagster_ai import AI, ConfigurationError, InvalidResponse, TransientError, classify
from dagster_ai.routing import ANTHROPIC, EMBEDDING, OPENAI


@pytest.fixture
def wire(monkeypatch, offline_models):
    requests, replies = [], []

    async def respond(self, request, **kwargs):
        body = json.loads(request.content)
        requests.append((request.url.host, body))
        payload = replies.pop(0)
        if isinstance(payload, int):
            return httpx.Response(payload, request=request, json={"error": "temporary"})
        if request.url.path.endswith("/embeddings"):
            result = {
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": payload}],
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            }
        elif request.url.host == "api.openai.com":
            tool = body["tools"][0]
            result = {
                "id": "resp_1",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": tool["name"],
                        "arguments": json.dumps(payload),
                    }
                ],
                "usage": {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17},
            }
        else:
            result = {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": json.dumps(payload)}],
                "usage": {"input_tokens": 12, "output_tokens": 5},
            }
        return httpx.Response(200, request=request, json={**result, "model": body["model"]})

    monkeypatch.setattr(httpx.AsyncClient, "send", respond)
    for env in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(env, raising=False)
    with models.override_allow_model_requests(True):
        yield requests, replies


@pytest.mark.parametrize(
    ("key", "host", "model"),
    [
        ("OPENAI_API_KEY", "api.openai.com", OPENAI),
        ("ANTHROPIC_API_KEY", "api.anthropic.com", ANTHROPIC),
    ],
)
def test_key_only_defaults(wire, monkeypatch, key, host, model):
    requests, replies = wire
    monkeypatch.setenv(key, "dummy")
    replies.extend([{"choice": "billing", "confidence": 0.85}, {"records": [{"value": 42}]}])
    ai = AI().for_partition("acme").with_limits(max_requests=2)
    result = ai.classify("I was charged twice", ["billing", "other"], details=True)
    assert (result.value, result.confidence, result.model) == ("billing", 0.85, model)
    assert ai.cast("forty two", int) == 42
    assert [(h, b["model"]) for h, b in requests] == [(host, model.split(":")[1])] * 2
    assert ai.stats.tokens == 34


@pytest.mark.parametrize("key", ["model", "allow_exernal"])
def test_unknown_client_settings_are_rejected(monkeypatch, key):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    with pytest.raises(ValidationError, match="Extra inputs"):
        AI(**{key: False if key == "allow_exernal" else "local:private"})


def test_empty_role_cannot_activate_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    with pytest.raises(ValidationError, match="nonempty model ID"):
        AI(llm="")


def test_defaults_resolve_at_first_use_and_stay_with_client(wire, monkeypatch):
    requests, replies = wire
    ai = AI()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    replies.extend([{"choice": "a", "confidence": 0.95}] * 3)
    ai.classify("first", ["a", "b"])
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    ai.classify("second", ["a", "b"])
    AI().classify("third", ["a", "b"])
    assert [host for host, _ in requests] == [
        "api.anthropic.com",
        "api.anthropic.com",
        "api.openai.com",
    ]


def test_explicit_model_outside_default_ids_handles_structured_decisions(wire, monkeypatch):
    requests, replies = wire
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    replies.append({"choice": "a", "confidence": 0.95})
    ai = AI(models=["openai:project-deployment"])
    result = ai.classify("x", ["a", "b"], details=True)
    assert result.model == "openai:project-deployment"
    assert requests[0][1]["model"] == "project-deployment"


def test_call_override_cannot_expand_client_permissions(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    with pytest.raises(ConfigurationError, match="not configured on this client"):
        AI(models=[ANTHROPIC]).classify("x", ["a", "b"], model=OPENAI)


def test_unconfigured_model_explains_how_to_permit_it():
    with pytest.raises(ConfigurationError, match="allow_external=True alone.*allowed_models"):
        AI(allow_external=True).decide("x", "ok?", model=OPENAI)
    with pytest.raises(ConfigurationError) as error:
        AI(models=[ANTHROPIC]).decide("x", "ok?", model=OPENAI)
    assert "allow_external" not in str(error.value)


@pytest.mark.parametrize(
    ("model", "variable"),
    [
        (OPENAI, "OPENAI_API_KEY"),
        (ANTHROPIC, "ANTHROPIC_API_KEY"),
        ("typesafe:jev-latest", "TYPESAFE_API_KEY"),
        ("vercel:openai/gpt-4o", "VERCEL_AI_GATEWAY_API_KEY or VERCEL_OIDC_TOKEN"),
    ],
)
def test_missing_key_is_named(monkeypatch, model, variable):
    for name in variable.split(" or "):
        monkeypatch.delenv(name, raising=False)
    ai = AI(allow_external=True, allowed_models=[model])
    with pytest.raises(ConfigurationError, match=f"{model}: set {variable} on the worker"):
        ai.decide("x", "ok?", model=model)


@pytest.mark.parametrize("options", [{}, {"tools": []}])
def test_missing_key_is_named_for_prompts(options):
    ai = AI(allow_external=True, allowed_models=[OPENAI])
    with pytest.raises(ConfigurationError, match="set OPENAI_API_KEY on the worker"):
        ai.prompt("x", model=OPENAI, **options)


def test_missing_key_is_named_for_embeddings():
    ai = AI(allow_external=True, allowed_models=[EMBEDDING])
    with pytest.raises(ConfigurationError, match="set OPENAI_API_KEY on the worker"):
        ai.embed("x", model=EMBEDDING)


def test_explicit_embedding_deployment_outside_catalog(wire, monkeypatch):
    requests, replies = wire
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    replies.append([0.25, 0.75])
    name = "openai:project-vectors"
    vector = AI(embedding_model=name).embed("hello")
    assert vector.model == name
    assert requests[0][1]["model"] == "project-vectors"


def test_access_policy_can_authorize_only_explicit_overrides(wire, monkeypatch):
    requests, replies = wire
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    ai = AI(models=[], allowed_models=[ANTHROPIC])
    with pytest.raises(ConfigurationError, match="no compatible model"):
        ai.classify("x", ["a", "b"])
    replies.append({"choice": "a", "confidence": 0.95})
    assert ai.classify("x", ["a", "b"], model=ANTHROPIC) == "a"
    assert [host for host, _ in requests] == ["api.anthropic.com"]


@pytest.mark.parametrize("operation", ["classify", "match"])
def test_llm_alone_points_decisions_to_decision_model(monkeypatch, operation):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    message = (
        rf"llm is not used for decisions.*set decision_model or operation_models\['{operation}'\]"
    )
    with pytest.raises(ConfigurationError, match=message):
        getattr(AI(llm=OPENAI), operation)("x", ["a", "b"])


def test_rank_with_explicit_llm_outside_installed_catalog(wire, monkeypatch):
    requests, replies = wire
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    model = "openai-responses:custom-structured-writer"
    ai = AI(llm=model, allow_external=True, allowed_models=[model])
    replies.append({"records": [{"index": 1}]})
    assert ai.rank(["draft", "incident"], instructions="Urgent first", k=1) == ["incident"]
    assert len(requests) == 1


@pytest.mark.parametrize("key", ["OPENAI_API_KEY", "ANTHROPIC_API_KEY"])
def test_language_models_rank_by_index_in_one_request(wire, monkeypatch, key):
    requests, replies = wire
    monkeypatch.setenv(key, "dummy")
    replies.append({"records": [{"index": 1}]})
    result = AI().rank(["draft", "incident"], instructions="Urgent first", k=1, details=True)
    assert result[0].item == "incident" and result[0].score is None
    assert len(requests) == 1


def test_both_keys_prefer_openai_without_automatic_retry(wire, monkeypatch):
    requests, replies = wire
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    replies.append(503)
    with pytest.raises(TransientError):
        classify("x", ["a", "b"])
    assert [host for host, _ in requests] == ["api.openai.com"]


def test_defaults_are_scoped_to_the_client(wire, monkeypatch):
    requests, replies = wire
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    replies.append({"choice": "a", "confidence": 0.95})

    @dg.asset
    def classification(ai: AI):
        with pytest.raises(ConfigurationError, match="no compatible model"):
            ai.for_partition("acme").with_limits(max_requests=1).classify("x", ["a", "b"])
        return AI().classify("x", ["a", "b"])

    result = dg.materialize_to_memory([classification], resources={"ai": AI(models=[])})
    assert result.output_for_node("classification") == "a"
    assert len(requests) == 1


@pytest.mark.parametrize(
    "settings",
    [
        {"models": [EMBEDDING]},
        {"embedding_model": EMBEDDING},
        {"decision_model": ANTHROPIC},
        {"operation_models": {"classify": ANTHROPIC}},
        {"field_models": {"category": ANTHROPIC}},
        {"fallbacks": {OPENAI: ANTHROPIC}},
    ],
)
def test_configuring_any_model_replaces_all_defaults(settings, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    with pytest.raises(ConfigurationError, match="no compatible model"):
        AI(**settings).prompt("hello")


def test_failure_of_configured_model_never_uses_default(wire, monkeypatch):
    requests, replies = wire
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    replies.append(503)
    ai = AI(models=[ANTHROPIC])
    with pytest.raises(TransientError):
        ai.classify("x", ["a", "b"])
    assert [host for host, _ in requests] == ["api.anthropic.com"]


def test_explicit_cross_provider_fallback(wire, monkeypatch):
    requests, replies = wire
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    replies.extend([503, {"choice": "a", "confidence": 0.95}])
    ai = AI(models=[OPENAI, ANTHROPIC])
    result = ai.classify("x", ["a", "b"], fallback=ANTHROPIC, details=True)
    assert result.model == ANTHROPIC
    assert [host for host, _ in requests] == ["api.openai.com", "api.anthropic.com"]


def test_estimated_probabilities(wire, monkeypatch):
    _, replies = wire
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    replies.extend(
        [
            {"p_yes": 0.5},
            {"probabilities": [0.02, 0.98]},
            {"probabilities": [0, 0.25, 0.75], "confidence": 0.8},
        ]
    )
    ai = AI()
    assert ai.decide("Perhaps", "Agreed?", nullable=True) is None
    assert ai.label("hello", ["a", "b"]) == ["b"]
    rating = ai.score("x", ["low", "medium", "high"], details=True)
    assert rating.value == 1.75 and rating.confidence == 0.8
    assert rating.probabilities == {"0": 0, "1": 0.25, "2": 0.75}


@pytest.mark.parametrize(
    "answer",
    [{"probabilities": [0.5]}, {"probabilities": [0.2, 1.1]}, {"probabilities": [True, False]}],
)
def test_invalid_label_output_is_not_cached(wire, monkeypatch, answer):
    _, replies = wire
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    ai = AI()
    replies.extend([answer, {"probabilities": [0, 1]}])
    with pytest.raises(InvalidResponse):
        ai.label("x", ["a", "b"])
    assert ai.label("x", ["a", "b"]) == ["b"]


def test_no_credentials_until_inference():
    ai = AI()
    assert ai.adapters() == {}
    assert ai.redact("pat@example.com") == "[EMAIL]"
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY.*ANTHROPIC_API_KEY"):
        ai.classify("test", ["a", "b"])
    assert ai.stats.calls == 0


def test_environment_cannot_expand_explicit_permissions(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    for ai in [
        AI(allow_external=False),
        AI(allowed_models=[OPENAI]),
        AI(models=[OPENAI], allow_external=False),
        AI(models=[OPENAI], allowed_models=[]),
        AI(models=[OPENAI], allowed_models=[ANTHROPIC]),
        AI(llm=OPENAI),
    ]:
        with pytest.raises(ConfigurationError):
            ai.classify("x", ["a", "b"])
        assert ai.stats.calls == 0
    with pytest.raises(ConfigurationError, match="field_inputs"):
        AI().decide({"private": "x"}, "ok?")


def test_embedding_requires_openai_or_configuration(wire, monkeypatch):
    requests, replies = wire
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        AI().embed("text")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    replies.append([0.25] * 3072)
    vector = AI().embed("text")
    assert vector.model == EMBEDDING and vector.dimensions == 3072
    assert len(requests) == 1
    assert requests[0][1]["model"] == "text-embedding-3-large"


@pytest.mark.parametrize("name", ["fixture:decisions-v1", "fixture:text-v1", "test"])
def test_no_packaged_doubles(monkeypatch, name):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    with pytest.raises(ConfigurationError):
        AI(models=[name]).prompt("hello")
