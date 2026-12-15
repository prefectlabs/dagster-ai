"""Tests use isolated Dagster state and offline model implementations."""

import socket

import pytest
from model_doubles import example_reply, fixtures
from pydantic_ai import models

from dagster_ai import AI, providers


@pytest.fixture(autouse=True)
def isolated_instance(monkeypatch, tmp_path):
    home = tmp_path / "dagster"
    home.mkdir()
    # Keep Dagster events and run history, but avoid background tail processes
    # competing with pytest for the subprocess output streams.
    (home / "dagster.yaml").write_text(
        "telemetry:\n  enabled: false\n"
        "compute_logs:\n"
        "  module: dagster._core.storage.noop_compute_log_manager\n"
        "  class: NoOpComputeLogManager\n"
    )
    monkeypatch.setenv("DAGSTER_HOME", str(home))
    monkeypatch.setenv("CONTEXT_HOME", str(tmp_path))
    monkeypatch.setenv("TICKET_HOME", str(tmp_path))


@pytest.fixture(autouse=True)
def offline_models(monkeypatch, isolated_keys):
    monkeypatch.setenv("PYDANTIC_AI_NO_BANNER", "1")

    # Keep a second guard even for tests that exercise a provider's HTTP serialization.
    connect = socket.socket.connect

    def local_only(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            pytest.fail("Unexpected network connection during an offline test")
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)
    with models.override_allow_model_requests(False):
        yield


@pytest.fixture(autouse=True)
def isolated_keys(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def test_bindings(monkeypatch):
    """Only legacy unit tests install named local doubles."""
    bindings = AI._adapters
    doubles = fixtures()
    monkeypatch.setattr(AI, "_adapters", lambda ai: doubles | bindings(ai))


@pytest.fixture
def example_provider(monkeypatch, isolated_keys):
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setattr(providers, "invoke", example_reply)
