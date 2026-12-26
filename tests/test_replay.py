"""The replay scores a model, so one bad answer must not end the run."""

import runpy
from itertools import islice
from pathlib import Path

import pytest
from customer_intelligence import pipeline

from dagster_ai import AI, Unresolved

REPLAY = Path(__file__).parents[1] / "scripts/replay.py"

pytestmark = pytest.mark.usefixtures("test_bindings", "example_provider")


def test_replay_counts_cases_the_pipeline_blocks(monkeypatch):
    def unsupported(*args):
        raise Unresolved("ambiguous or absent update")

    monkeypatch.setattr(pipeline, "support", unsupported)
    replay = runpy.run_path(str(REPLAY))["replay"]
    cases = replay.__globals__["cases"]
    monkeypatch.setitem(replay.__globals__, "cases", lambda: islice(cases(), 6))

    result = replay(False)

    assert result["candidates"] == 6
    assert result["blocked_cases"] > 0
    assert result["matched_expected_status"] == 6 - result["blocked_cases"]


def test_replay_counts_an_extraction_without_evidence(monkeypatch):
    def unsupported(*args, **kwargs):
        raise Unresolved("missing source evidence")

    monkeypatch.setattr(AI, "extract", unsupported)
    replay = runpy.run_path(str(REPLAY))["replay"]
    cases = replay.__globals__["cases"]
    monkeypatch.setitem(replay.__globals__, "cases", lambda: islice(cases(), 6))

    result = replay(True)

    assert result["blocked_cases"] == 6
    assert result["found"] == 0
