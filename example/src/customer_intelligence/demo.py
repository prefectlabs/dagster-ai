"""Run with python -m customer_intelligence.demo seed."""

import argparse
import json
import time
from pathlib import Path

from dagster_ai import Vector, retrieve

from .agent import ReminderTools
from .models import Commitment, crm
from .pipeline import client
from .runner import run
from .sources import calls
from .storage import ROOT, change, current, db, settings


def search():
    ai = client().for_partition("acme")
    query = ai.embed("migration", input_type="query")
    with db() as con:
        vectors = [
            Vector.model_validate(x) for x in json.loads(current(con, "acme", "turn_vectors")[2])
        ]
    sources = calls("acme", settings("acme"))
    hits = retrieve(query, vectors, sources, k=1)
    return hits[0].text if hits else "No match"


def seed():
    tools = ReminderTools(["acme"])
    history = {}

    def record(label, event, calls):
        history[label] = event
        print(f"{label:16} {event['run']}  {event['calls']} calls  {event['checks']}", flush=True)
        assert event["calls"] == calls, event
        return event

    cold = record("cold", run("acme", "build"), 6)
    assert cold["assets"]["follow_ups"]["generation_calls"] == 1
    assert cold["assets"]["follow_ups"]["rows"] == 3
    assert [x["owner"] for x in tools.read("acme")["result"]] == ["Priya", "Nia"]
    record("control", run("juniper", "build"), 3)
    control = ReminderTools(["juniper"]).read("juniper")
    record("warm", run("acme", "build"), 0)
    print("CRM", crm())
    change("acme", criterion="Was the task mentioned, even as a suggestion?")
    faulty = record("fault", run("acme", "recover", expect_failure=True), 3)
    assert faulty["checks"] == {"acceptance_reference": False} and set(faulty["assets"]) == {
        "follow_ups"
    }
    assert not tools.read("acme")["fresh"]
    change("acme", criterion="Did the owner explicitly commit? Exclude suggestions by others.")
    fixed = record("recovered", run("acme", "recover"), 3)
    assert (
        fixed["assets"]["follow_ups"]["generation_calls"]
        == fixed["assets"]["commitment_status"]["model_calls"]
        == 0
    )
    change("acme", message="sent")
    assert not tools.read("acme")["fresh"]
    handle = tools.refresh("acme")
    assert tools.refresh("acme") == handle
    while tools.poll("acme", handle) == "running":
        time.sleep(0.05)
    refresh = record("agent", tools._pending[handle].result(), 2)
    assert set(refresh["assets"]) == {"account_messages", "commitment_status", "reminder_queue"}
    assert ReminderTools(["juniper"]).read("juniper") == control
    answer = tools.read("acme")
    assert [x["owner"] for x in answer["result"]] == ["Priya"]
    print("Agent", answer)
    change("acme", policy="overdue")
    record("overdue", run("acme", "policy"), 0)
    assert tools.read("acme")["result"] == []
    record("repeat", run("acme", "policy"), 0)
    record("component", run("acme", "recover", component=True), 0)
    retrieval = record("retrieval", run("acme", "index"), 1)
    assert retrieval["assets"]["turn_vectors"]["rows"] == 3
    print("Migration search", search())
    change("acme", policy="friday")
    record("ready", run("acme", "policy"), 0)
    history["answer"] = tools.read("acme")
    (ROOT / "results.json").write_text(json.dumps(history, indent=2))
    print("Friday", history["answer"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["seed", "reset", "read", "search", "plan", "crm", "build", "component"]
    )
    action = parser.parse_args().action
    if action == "reset":
        if ROOT != Path(__file__).resolve().parents[2] / ".state" or ROOT.is_symlink():
            raise ValueError("reset only supports the default local example directory")
        if ROOT.exists():
            archive = ROOT.with_name(".state-" + str(time.time_ns()))
            ROOT.rename(archive)
            print("Archived", archive)
        (ROOT / "home").mkdir(mode=0o700, parents=True)
        (ROOT / "home/dagster.yaml").write_text("telemetry:\n  enabled: false\n")
        return
    if action == "crm":
        print(crm())
    elif action == "seed":
        seed()
    elif action == "read":
        print(json.dumps(ReminderTools(["acme"]).read("acme"), indent=2))
    elif action == "search":
        print(search())
    elif action == "plan":
        print(json.dumps(client().for_partition("acme").plan(Commitment), indent=2))
    else:
        print(run("acme", "build", component=action == "component"))


if __name__ == "__main__":
    main()
