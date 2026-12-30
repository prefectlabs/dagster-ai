"""Live tests call real models. Run them with `pytest -m live` and a provider key."""

import os

import pytest

from dagster_ai import AI
from dagster_ai.routing import ANTHROPIC, OPENAI

KEYS = {OPENAI: "OPENAI_API_KEY", ANTHROPIC: "ANTHROPIC_API_KEY"}


@pytest.fixture(autouse=True)
def isolated_keys():
    """Replace the offline fixture so the real keys stay set."""


@pytest.fixture(autouse=True)
def offline_models(monkeypatch):
    """Replace the offline fixture so requests are allowed."""
    monkeypatch.setenv("PYDANTIC_AI_NO_BANNER", "1")


@pytest.fixture(params=KEYS, ids=["openai", "anthropic"])
def ai(request):
    if not any(map(os.environ.get, KEYS.values())):
        pytest.fail("Set OPENAI_API_KEY or ANTHROPIC_API_KEY to run the live tests")
    if not os.environ.get(KEYS[request.param]):
        pytest.skip(f"{KEYS[request.param]} is not set")
    client = AI(models=[request.param], max_cost=0.25)
    yield client
    print(f"\n{request.param}: ${client.stats.estimated_cost}, {client.stats.tokens} tokens")
