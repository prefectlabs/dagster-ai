import json

import httpx
import pytest
from customer_intelligence.models import Commitment

from dagster_context import (
    AI,
    ConfigurationError,
    ExecutionError,
    InvalidResponse,
    Jev,
    StructuredGenerator,
)


class Remote(AI):
    def adapters(self):
        return {"jev": Jev("pinned-jev"), "writing": StructuredGenerator("pinned-writer")}


@pytest.fixture
def transport(monkeypatch):
    requests = []
    replies = []

    def post(url, **kwargs):
        requests.append((url, kwargs))
        return replies.pop(0)

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("TYPESAFE_API_KEY", "dummy-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-secret")
    return (
        Remote(
            allow_external=True,
            allowed_models=["jev", "writing"],
            decision_model="jev",
            generator="writing",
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
    assert ai.stats.tokens == 33 and ai.stats.estimated_cost is None
    assert ai.trace[1]["confidence"] == 0.2 and ai.trace[1]["probabilities"]["a"] == 0.6
    assert ai.trace[0]["p_yes"] == 0.9 and "dummy-secret" not in str(ai.trace)


def test_jev_missing_key(transport):
    ai, _, replies = transport
    replies.append(response({"q0": {"type": "noul", "noul": 0.9}}))
    with pytest.raises(InvalidResponse):
        ai.label("x", labels=["a", "b"])


def test_provider_denial_no_retry(transport):
    ai, requests, replies = transport
    replies.append(httpx.Response(403))
    with pytest.raises(ExecutionError):
        ai.decide("x", question="?")
    assert len(requests) == 1


@pytest.mark.parametrize("options", [{}, {"allow_external": True}, {"allowed_models": ["jev"]}])
def test_explicit_egress_required(transport, options):
    with pytest.raises(ConfigurationError):
        Remote(decision_model="jev", **options).decide("x", question="?")
    assert not transport[1]


def test_structured_generation_contract(transport):
    ai, requests, replies = transport
    quote = "Nia: I’ll send it."
    records = [dict(task="send it", owner="Nia", due=None, evidence=quote)]
    replies.extend(
        [
            httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": json.dumps({"records": records})},
                        }
                    ]
                },
            ),
            response({"q": {"type": "noul", "noul": 0.98}}),
        ]
    )
    assert ai.extract(quote, Commitment)[0].accepted is True
    body = requests[0][1]["json"]
    assert "accepted" not in json.dumps(body)
    assert "tools" not in body and body["response_format"]["json_schema"]["strict"]
