"""Review must survive a process boundary and stay tied to the exact ticket revision."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import dagster as dg
import pytest

from dagster_ai import AI

pytestmark = pytest.mark.usefixtures("example_provider")


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "example" / "human_review.py"


def cli(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "tests/model_doubles.py"), str(SCRIPT), *args],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout


def test_review_in_another_process():
    pending = json.loads(cli("triage"))
    assert [(row["id"], row["revision"]) for row in pending] == [(42, 1)]
    assert [row["id"] for row in json.loads(cli("route"))] == [41]
    cli("review", "42", "--revision", "1", "--team", "support", "--reviewer", "Morgan")
    automatic, manual = json.loads(cli("route"))
    assert automatic["team"] == "billing"
    assert automatic["reviewer"] is None
    assert manual["team"] == "support"
    assert manual["reviewer"] == "Morgan"
    assert manual["reviewed_at"]


def test_only_pending_revisions_can_be_reviewed(monkeypatch):
    demo = runpy.run_path(str(SCRIPT))
    dg.Definitions.validate_loadable(demo["defs"])
    review = demo["review"]
    ledger = demo["ledger"]

    def run(key):
        return dg.materialize(demo["assets"], resources=demo["resources"], selection=[key])

    first = run("ticket_triage").asset_materializations_for_node("ticket_triage")[0].metadata
    assert first["pending_review"].value == 1
    assert first["ai/model_calls"].value == 2
    assert first["ai/generation_calls"].value == 0
    with pytest.raises(ValueError, match="not awaiting"):
        review(41, 1, "support", "Morgan")
    with pytest.raises(ValueError, match="reviewer name"):
        review(42, 1, "support", "  ")
    with pytest.raises(ValueError, match="valid team"):
        review(42, 1, "admin", "Morgan")
    review(42, 1, "support", "Morgan")
    with pytest.raises(ValueError, match="not awaiting"):
        review(42, 1, "billing", "Taylor")

    with monkeypatch.context() as guard:
        guard.setattr(AI, "classify", lambda *a, **kw: pytest.fail("Duplicate inference"))
        run("ticket_triage")
        routed = run("assigned_tickets")
        assert not routed.asset_materializations_for_node("ticket_triage")
        metadata = routed.asset_materializations_for_node("assigned_tickets")[0].metadata
        assert metadata["human_reviewed"].value == 1
        assert metadata["withheld"].value == 0
        assert routed.output_for_node("assigned_tickets")[1]["reviewer"] == "Morgan"

    with ledger() as db:
        db.execute("UPDATE tickets SET subject = 'Unsure about billing terms' WHERE id = 42")
    assert [r["id"] for r in run("assigned_tickets").output_for_node("assigned_tickets")] == [41]
    rerun = run("ticket_triage").asset_materializations_for_node("ticket_triage")[0].metadata
    assert rerun["ai/model_calls"].value == 1
    with pytest.raises(ValueError, match="not awaiting"):
        review(42, 1, "support", "Taylor")
    review(42, 2, "billing", "Taylor")
    current = run("assigned_tickets").output_for_node("assigned_tickets")[1]
    assert (current["revision"], current["reviewer"], current["team"]) == (2, "Taylor", "billing")
