"""Use actual Dagster runs for the tutorial, then query the durable table in new processes."""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import dagster as dg
import duckdb
import pytest

from dagster_context import AI, ConfigurationError

ROOT = Path(__file__).parents[1]


@pytest.fixture
def tickets(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / "dagster.yaml").write_text("telemetry:\n  enabled: false\n")
    env = dict(os.environ, TICKET_HOME=str(tmp_path), DAGSTER_HOME=str(home))

    def run(*args):
        return subprocess.run(
            [sys.executable, str(ROOT / "example/ticket_search.py"), *args],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        ).stdout.strip()

    assert run() == "2 tickets indexed"
    return run, str(tmp_path / "tickets.duckdb")


def test_ticket_index(tickets):
    run, database = tickets
    with duckdb.connect(database, read_only=True) as db:
        rows = db.execute(
            "SELECT ticket,topics,embedding FROM ticket_index ORDER BY ticket"
        ).fetchall()
        assert len(rows) == 2
        assert rows[0][0].endswith("[PHONE]")
        assert rows[1][0].endswith("[EMAIL]")
        assert "pat@example.com" not in str(rows) and "202-555-0148" not in str(rows)
        assert rows[1][1:] == (["billing"], (1.0, 0.0, 0.0, 1.0))
        assert rows[0][1:] == (["pricing", "security"], (0.0, 1.0, 1.0, 0.0))
        assert (
            db.execute(
                "SELECT ticket, array_cosine_similarity(embedding,[1,0,0,1]::FLOAT[4]) AS score FROM ticket_index WHERE score > 0 ORDER BY score DESC, ticket LIMIT 1"
            ).fetchone()[0]
            == rows[1][0]
        )
    assert run("past invoices") == rows[1][0]
    assert run("audit cost") == rows[0][0]
    assert run("audit pat@example.com") == rows[0][0]
    assert run("unrelated") == "No match"
    assert run() == "2 tickets indexed"
    with duckdb.connect(database) as db:
        assert db.execute("SELECT count(*) FROM ticket_index").fetchone() == (2,)
        db.execute("UPDATE ticket_index SET space='stale'")
    with pytest.raises(subprocess.CalledProcessError) as error:
        run("audit")
    assert "Rebuild the table" in error.value.stderr


def test_embedding_modes():
    ai = AI(embedding_model="fixture:tickets-v1")
    doc = ai.embed("billing history")
    query = ai.embed("billing history", input_type="query")
    assert doc.space == query.space and doc.similarity(query) == 2
    assert ai.stats.calls == 2 and ai.stats.hits == 0
    with pytest.raises(ConfigurationError):
        ai.embed("x", input_type="invalid")


def test_topic_refresh_reuses_stored_embeddings(tmp_path, monkeypatch):
    """The search table can change topics without a second vector request."""
    monkeypatch.syspath_prepend(str(ROOT / "example"))
    monkeypatch.setenv("TICKET_HOME", str(tmp_path))
    monkeypatch.setenv("DAGSTER_HOME", str(tmp_path))
    (tmp_path / "dagster.yaml").write_text("telemetry:\n  enabled: false\n")
    project = runpy.run_path(str(ROOT / "example/ticket_search.py"))
    resources = project["resources"]
    with dg.DagsterInstance.get() as instance:
        first = dg.materialize(project["assets"], resources=resources, instance=instance)
        vectors = first.asset_materializations_for_node("ticket_embeddings")[0].metadata
        assert vectors["ai/embedding_calls"].value == 2
        assert vectors["ai/generation_calls"].value == 0

        @dg.asset
        def ticket_topics(tickets, ai: AI):
            return ai.label(tickets, ["pricing", "billing"])

        assets = [
            project["tickets"],
            ticket_topics,
            project["ticket_embeddings"],
            project["ticket_index"],
        ]
        refresh = dg.materialize(
            assets,
            selection=["ticket_topics", "ticket_index"],
            resources=resources,
            instance=instance,
        )
        assert {
            m.asset_key.to_user_string() for m in refresh.get_asset_materialization_events()
        } == {"ticket_topics", "ticket_index"}
        labels = refresh.asset_materializations_for_node("ticket_topics")[0].metadata
        assert labels["ai/decisions"].value == 4
        assert labels["ai/embedding_calls"].value == 0
        with duckdb.connect(str(project["DATABASE"]), read_only=True) as db:
            topics, vector = db.execute(
                "SELECT topics, embedding FROM ticket_index WHERE ticket LIKE 'Does pricing%'"
            ).fetchone()
        assert topics == ["pricing"]
        assert vector == (0.0, 1.0, 1.0, 0.0)
        assert "billing history" in project["search"]("past invoices")
