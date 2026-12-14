import json
from pathlib import Path

import dagster as dg

from dagster_ai import AI, BudgetExceeded, DecisionInput, Source, Unresolved, Vector, chunk, report

from . import defs
from .models import Commitment, TrackedCommitment
from .sources import account_messages, accounts, calls, messages, transcripts
from .storage import ROOT, LocalIO, current, db, settings


class DemoAI(AI):
    def for_partition(self, account):
        scoped = super().for_partition(account)
        data = scoped.model_dump()
        data["field_models"]["Commitment.accepted"] = "fixture:" + settings(account)["model"]
        return AI(**data)


def client():
    return DemoAI(
        llm="fixture:tasks-v1",
        decision_model="fixture:decisions-v1",
        embedding_model="fixture:hash-v1",
        cache_path=str(ROOT / "cache.sqlite"),
        tenant="demo",
        field_models={"TrackedCommitment.status": "fixture:resolution-v1"},
        field_inputs={
            "Commitment.accepted": ["owner", "task", "evidence"],
            "TrackedCommitment.status": ["owner", "task", "context"],
        },
    )


@dg.asset(partitions_def=accounts)
def follow_ups(context, transcripts: list[Source], ai: DemoAI) -> list[Commitment]:
    """Discover proposals, then check acceptance against each cited turn."""
    scoped = ai.for_partition(context.partition_key)
    rows = scoped.extract(transcripts, Commitment)
    report(context, scoped, len(transcripts), rows, Commitment)
    return rows


def support(item, status, updates):
    if status not in {"completed", "withdrawn"}:
        return None
    verb = "sent" if status == "completed" else "withdraw"
    matches = [
        s
        for s in updates
        if item.owner
        and s.text.startswith(item.owner + ":")
        and verb in s.text
        and any(
            word in s.text and word in item.task for word in ("pricing", "security", "migration")
        )
    ]
    if len(matches) != 1:
        raise Unresolved("ambiguous or absent update")
    return matches[0].cite(matches[0].text)


def track(ai, items, updates):
    if len(updates) > ai.max_rows or len(items) > ai.max_rows:
        raise BudgetExceeded("row limit")
    if len({u.id for u in updates}) != len(updates):
        raise ValueError("duplicate updates")
    accounts = {c.evidence.account for c in items} | {u.account for u in updates}
    if len(accounts) > 1 or (ai.account and accounts - {ai.account}):
        raise ValueError("cross-account evidence")
    if (
        items
        and updates
        and min(u.timestamp for u in updates) <= max(c.evidence.timestamp for c in items)
    ):
        raise ValueError("non-subsequent evidence")

    context = [{"text": u.text} for u in updates]
    versions = json.dumps([(u.id, u.version) for u in updates])
    decisions = [
        DecisionInput(
            identity=json.dumps(
                [c.evidence.account, c.evidence.source_id, c.evidence.start, c.evidence.end]
            ),
            revision=f"{c.evidence.version}:{versions}",
            field="TrackedCommitment.status",
            question="Start open. Resolve against later account messages. Conflicts are uncertain.",
            evidence={"owner": c.owner, "task": c.task, "context": context},
        )
        for c in items
        if c.accepted is True
    ]
    statuses = iter(
        ai.classify.map(decisions, choices=["open", "completed", "withdrawn", "uncertain"])
    )
    tracked = []
    for item in items:
        if item.accepted is True:
            status = next(statuses)
        else:
            status = "proposed" if item.accepted is False else "uncertain"
        tracked.append(
            TrackedCommitment(
                **item.model_dump(), status=status, update=support(item, status, updates)
            )
        )
    return tracked


@dg.asset(partitions_def=accounts)
def commitment_status(
    context, follow_ups: list[Commitment], account_messages: list[Source], ai: DemoAI
) -> list[TrackedCommitment]:
    """Resolve only accepted tasks. Preserve every proposal for review."""
    scoped = ai.for_partition(context.partition_key)
    rows = track(scoped, follow_ups, account_messages)
    report(context, scoped, len(follow_ups), rows, TrackedCommitment)
    context.add_output_metadata({"needs_review": sum(x.status == "uncertain" for x in rows)})
    return rows


class QueuePolicy(dg.Config):
    overdue_only: bool | None = None


def select(items, policy):
    eligible = (
        {"Monday", "Tuesday", "Wednesday"}
        if policy == "overdue"
        else {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday"}
    )
    return [c for c in items if c.accepted is True and c.status == "open" and c.due in eligible]


@dg.asset(
    partitions_def=accounts,
    description="Who still needs a reminder before Friday? Only accepted, open work appears here.",
)
def reminder_queue(
    context, commitment_status: list[TrackedCommitment], config: QueuePolicy
) -> list[TrackedCommitment]:
    policy = settings(context.partition_key)["policy"]
    if config.overdue_only is not None and config.overdue_only != (policy == "overdue"):
        raise ValueError("run policy must match the active approved policy")
    rows = select(commitment_status, policy)
    table = "|Owner|Task|Due|Evidence|\n|---|---|---|---|\n" + "".join(
        f"|{c.owner}|{c.task}|{c.due}|{c.evidence.source_id} · {c.evidence.start}:{c.evidence.end}|\n"
        for c in rows
    )
    context.add_output_metadata(
        {
            "Thursday · reminders": dg.MetadataValue.md(table if rows else "**No reminders due.**"),
            "inputs": len(commitment_status),
            "outputs": len(rows),
            "model_calls": 0,
            "policy": policy,
        }
    )
    return rows


@dg.asset(partitions_def=accounts)
def turn_vectors(context, transcripts: list[Source], ai: DemoAI) -> list[Vector]:
    scoped = ai.for_partition(context.partition_key)
    turns = chunk(transcripts)
    vectors = scoped.embed.map(turns)
    report(context, scoped, len(turns), vectors, Vector)
    return vectors


@dg.asset_check(asset="follow_ups", blocking=True)
def acceptance_reference(context, follow_ups: list[Commitment]):
    """Independent human labels on the synthetic calls."""
    account = context.partition_key
    state = settings(account)
    expected = {"Priya": True, "Liv": False, "Nia": True} if account == "acme" else {"Nia": True}
    if state["call"] == "corrected":
        expected = {"Priya": True} if account == "acme" else {"Nia": True}
    if state["call"] in ("deleted", "empty"):
        expected = {}
    valid = (
        len(expected) == len(follow_ups)
        and expected == {c.owner: c.accepted for c in follow_ups}
        and all(any(c.evidence.verify(s) for s in calls(account, state)) for c in follow_ups)
    )
    if valid:
        with db() as con:
            staged = current(con, account, "follow_ups")
            if staged and staged[0] == context.run.run_id:
                con.execute("INSERT OR REPLACE INTO checked VALUES (?,?)", [account, staged[0]])
    table = "|Owner|Expected|Observed|Synthetic evidence|\n|---|---|---|---|\n" + "".join(
        f"|{c.owner}|{expected.get(c.owner)}|{c.accepted}|{c.evidence.quote}|\n" for c in follow_ups
    )
    return dg.AssetCheckResult(
        passed=valid,
        metadata={
            "Reference comparison": dg.MetadataValue.md(table),
            "accepted": sum(c.accepted is True for c in follow_ups),
        },
    )


@dg.asset_check(asset=reminder_queue, blocking=True)
def approved_reminders(context, reminder_queue: list[TrackedCommitment]):
    account = context.partition_key
    with db() as con:
        state = settings(account, con)
        staged = current(con, account, "reminder_queue")
        status = current(con, account, "commitment_status")
        prior = current(con, account, "follow_ups")
        if not (staged and status and prior and staged[0] == context.run.run_id):
            return dg.AssetCheckResult(passed=False)
        if not con.execute(
            "SELECT 1 FROM checked WHERE account=? AND run=?", [account, prior[0]]
        ).fetchone():
            return dg.AssetCheckResult(passed=False)
        if prior[0] != context.run.run_id:
            run = context.instance.get_run_by_id(prior[0])
            if not run or not run.status == dg.DagsterRunStatus.SUCCESS:
                return dg.AssetCheckResult(passed=False)
        tracked = [TrackedCommitment.model_validate(x) for x in json.loads(status[2])]
        valid = (
            select(tracked, state["policy"]) == reminder_queue
            and all(
                c.accepted is True
                and c.status == "open"
                and any(c.evidence.verify(s) for s in calls(account, state))
                for c in reminder_queue
            )
            and all(
                c.update and any(c.update.verify(s) for s in messages(account, state))
                for c in tracked
                if c.status in {"completed", "withdrawn"}
            )
        )
        if valid:
            con.execute("INSERT OR REPLACE INTO approved VALUES (?,?,?,?)", [account, *staged])
    return dg.AssetCheckResult(passed=bool(valid), metadata={"approved_rows": len(reminder_queue)})


def build(component=False):
    shared = dg.Definitions(
        assets=[transcripts, account_messages, commitment_status, reminder_queue, turn_vectors],
        asset_checks=[acceptance_reference, approved_reminders],
        resources={"ai": client(), "io_manager": LocalIO()},
    )
    # The installed demo includes its defs package but no project-level pyproject.toml.
    extraction = (
        dg.ComponentTree.from_module(
            defs, project_root=Path(__file__).resolve().parent
        ).build_defs()
        if component
        else dg.Definitions(assets=[follow_ups])
    )
    return dg.Definitions.merge(shared, extraction)
