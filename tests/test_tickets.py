"""Use actual Dagster runs for the tutorial, then query the durable table in new processes."""

import os
import subprocess
import sys
from pathlib import Path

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
