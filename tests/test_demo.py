import json
import os
import subprocess
import sys
from pathlib import Path

import dagster as dg
import pytest
from customer_intelligence import pipeline, storage
from customer_intelligence.agent import ReminderTools
from customer_intelligence.models import Commitment
from customer_intelligence.runner import run
from customer_intelligence.sources import calls, messages

from dagster_ai import Unresolved

pytestmark = pytest.mark.usefixtures("example_provider")


ROOT = Path(__file__).parents[1]


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    return tmp_path


def command(action):
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests/model_doubles.py"),
            "-m",
            "customer_intelligence.demo",
            action,
        ],
        env=os.environ,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    ).stdout


def test_end_to_end_across_processes(isolated):
    command("seed")
    report = json.loads((isolated / "results.json").read_text())
    assert json.loads(command("read")) == report["answer"]
    assert report["fault"]["checks"] == {"acceptance_reference": False}
    assert report["agent"]["calls"] == 2 and report["recovered"]["calls"] == 3
    assert report["repeat"]["calls"] == report["component"]["calls"] == 0
    assert "Liv" in command("search")


def test_component_parity(isolated):
    defs = [pipeline.build(component=b) for b in [False, True]]
    for d in defs:
        dg.Definitions.validate_loadable(d)
    key = dg.AssetKey("follow_ups")
    nodes = [d.resolve_asset_graph().get(key) for d in defs]
    for attr in ("key", "parent_keys", "partitions_def", "check_keys"):
        assert getattr(nodes[0], attr) == getattr(nodes[1], attr)
    # Dagster decorates YAML definitions with its own origin and navigation links.
    assert {
        k: v
        for k, v in nodes[1].metadata.items()
        if k not in ("dagster/code_references", "dagster/component_origin")
    } == nodes[0].metadata
    result = run("acme", "build", component=True)
    assert result["calls"] == 6
    actual = ReminderTools(["acme"]).read("acme")
    assert [row["owner"] for row in actual["result"]] == ["Priya", "Nia"]
    with storage.db() as con:
        payload = storage.current(con, "acme", "follow_ups")[2]
    expected = (
        pipeline.client().for_partition("acme").extract(calls("acme", storage.DEFAULT), Commitment)
    )
    assert [Commitment.model_validate(x) for x in json.loads(payload)] == expected


@pytest.mark.parametrize(
    "message,status", [("conflict", "uncertain"), ("withdrawn", "withdrawn"), ("sent", "completed")]
)
def test_resolution(isolated, message, status):
    ai = pipeline.client().for_partition("acme")
    items = ai.extract(calls("acme", storage.DEFAULT), Commitment)
    updates = messages("acme", dict(message=message))
    tracked = pipeline.track(ai, items, updates)
    assert [row.evidence for row in tracked] == [item.evidence for item in items]
    assert [row.status for row in tracked] == ["open", "proposed", status]
    if status == "uncertain":
        assert tracked[-1].update is None
    else:
        assert tracked[-1].update.verify(updates[0])
    assert [x.owner for x in pipeline.select(tracked, "friday")] == ["Priya"]


def test_revised_message_rechecks_status_and_updates_citation(isolated):
    ai = pipeline.client().for_partition("acme")
    items = ai.extract(calls("acme", storage.DEFAULT), Commitment)
    update = messages("acme", dict(message="sent"))[0]
    revised = update.model_copy(update={"version": "2"})
    prior = pipeline.track(ai, items, [update])
    calls_before = ai.stats.calls
    assert pipeline.track(ai, items, [update]) == prior
    assert ai.stats.calls == calls_before
    current = pipeline.track(ai, items, [revised])
    assert ai.stats.calls == calls_before + 2
    assert current[-1].update.verify(revised)
    assert not current[-1].update.verify(update)


def test_missing_support_blocks_completion(isolated):
    ai = pipeline.client().for_partition("acme")
    items = ai.extract(calls("acme", storage.DEFAULT), Commitment)
    updates = messages("acme", dict(message="sent"))
    with pytest.raises(Unresolved, match="absent"):
        pipeline.support(items[0], "completed", updates)


def test_ambiguous_support_blocks_completion(isolated):
    ai = pipeline.client().for_partition("acme")
    items = ai.extract(calls("acme", storage.DEFAULT), Commitment)
    update = messages("acme", dict(message="sent"))[0]
    with pytest.raises(Unresolved, match="ambiguous"):
        pipeline.track(ai, items, [update, update.model_copy(update={"id": "another"})])


def test_cross_account_or_early(isolated):
    ai = pipeline.client().for_partition("acme")
    items = ai.extract(calls("acme", storage.DEFAULT), Commitment)
    update = messages("acme", dict(message="sent"))[0]
    for diff in [{"timestamp": 1}, {"account": "juniper"}]:
        with pytest.raises(ValueError):
            pipeline.track(ai, items, [update.model_copy(update=diff)])


def test_permissions_and_missing_data(isolated):
    agent = ReminderTools(["acme"])
    with pytest.raises(PermissionError):
        agent.read("juniper")
    with pytest.raises(PermissionError):
        agent.refresh("acme", "transcripts")
    with pytest.raises(PermissionError):
        agent.poll("acme", "unknown")
    assert not agent.read("acme")["fresh"]
    with pytest.raises(ValueError):
        agent.refresh("acme")


def test_replacement(isolated):
    agent = ReminderTools(["acme"])
    for revision, count in [("original", 2), ("corrected", 1), ("deleted", 0), ("empty", 0)]:
        storage.change("acme", call=revision)
        assert not agent.read("acme")["fresh"]
        run("acme", "build")
        assert len(agent.read("acme")["result"]) == count
