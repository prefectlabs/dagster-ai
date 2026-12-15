"""Review synthetic support tickets between two local Dagster runs."""

import argparse
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import dagster as dg

from dagster_ai import AI

TEAMS = ["billing", "support"]


@contextmanager
def ledger():
    home = Path(os.environ.get("DAGSTER_HOME", Path(__file__).parent / ".state-review"))
    home.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(home / "review.sqlite")) as db, db:
        db.row_factory = sqlite3.Row
        if db.execute("PRAGMA user_version").fetchone()[0] == 0:
            db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS tickets (
                    id INTEGER PRIMARY KEY, subject TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1
                );
                INSERT OR IGNORE INTO tickets (id, subject) VALUES
                    (41, 'Where is my billing history?'),
                    (42, 'Unsure who handles this. My billing page will not load.');
                CREATE TRIGGER IF NOT EXISTS bump_revision AFTER UPDATE OF subject ON tickets
                WHEN NEW.subject <> OLD.subject BEGIN
                    UPDATE tickets SET revision = OLD.revision + 1 WHERE id = NEW.id;
                END;

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER, revision INTEGER, team TEXT, PRIMARY KEY (id, revision)
                );
                CREATE TABLE IF NOT EXISTS reviews (
                    id INTEGER, revision INTEGER, team TEXT NOT NULL, reviewer TEXT NOT NULL,
                    reviewed_at TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (id, revision)
                );

                CREATE VIEW IF NOT EXISTS current_routes AS
                SELECT t.id, t.revision, t.subject, COALESCE(p.team, r.team) AS team,
                       r.reviewer, r.reviewed_at
                FROM tickets t JOIN predictions p USING (id, revision)
                LEFT JOIN reviews r USING (id, revision);
                PRAGMA user_version = 1;
                COMMIT;
            """)
        yield db


@dg.asset(kinds={"AI", "sqlite"})
def ticket_triage(ai: AI) -> dg.MaterializeResult:
    """Classify new ticket revisions and leave uncertain tickets for review."""
    with ledger() as db:
        fresh = db.execute("""
            SELECT * FROM tickets LEFT JOIN predictions USING (id, revision)
            WHERE predictions.id IS NULL
        """).fetchall()
        for row in fresh:
            team = ai.classify(row["subject"], TEAMS, min_confidence=0.8, nullable=True)
            db.execute(
                "INSERT OR IGNORE INTO predictions VALUES (?, ?, ?)",
                (row["id"], row["revision"], team),
            )
        pending = db.execute("SELECT count(*) FROM current_routes WHERE team IS NULL").fetchone()[0]
    return dg.MaterializeResult(metadata={"pending_review": pending})


def review(ticket_id: int, revision: int, team: str, reviewer: str):
    """Accept one answer only if this revision is still awaiting review."""
    if not reviewer.strip() or team not in TEAMS:
        raise ValueError("Supply a reviewer name and a valid team.")
    with ledger() as db:
        saved = db.execute(
            """
                INSERT INTO reviews (id, revision, team, reviewer)
                SELECT id, revision, ?, ? FROM current_routes
                WHERE id = ? AND revision = ? AND team IS NULL
            """,
            (team, reviewer.strip(), ticket_id, revision),
        )
        if not saved.rowcount:
            raise ValueError(
                "This revision is not awaiting review. Run triage for the current queue."
            )


@dg.asset(deps=[ticket_triage], kinds={"sqlite"})
def assigned_tickets(context: dg.AssetExecutionContext) -> list[dict]:
    """Release only resolved assignments for the current ticket revision."""
    with ledger() as db:
        db.execute("BEGIN")
        rows = [
            dict(row)
            for row in db.execute("SELECT * FROM current_routes WHERE team IS NOT NULL ORDER BY id")
        ]
        total = db.execute("SELECT count(*) FROM tickets").fetchone()[0]
    context.add_output_metadata(
        {
            "assigned": len(rows),
            "withheld": total - len(rows),
            "human_reviewed": sum(row["reviewer"] is not None for row in rows),
        }
    )
    return rows


assets = [ticket_triage, assigned_tickets]
resources = {"ai": AI(decision_model="fixture:decisions-v1")}
defs = dg.Definitions(assets=assets, resources=resources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("triage")
    decision = commands.add_parser("review")
    decision.add_argument("ticket_id", type=int)
    decision.add_argument("--revision", type=int, required=True)
    decision.add_argument("--team", choices=TEAMS, required=True)
    decision.add_argument("--reviewer", required=True)
    commands.add_parser("route")
    args = parser.parse_args()
    if args.command == "review":
        try:
            review(args.ticket_id, args.revision, args.team, args.reviewer)
        except ValueError as error:
            parser.error(str(error))

        print(f"Saved #{args.ticket_id} revision {args.revision} for {args.team}.")
        return

    key = "ticket_triage" if args.command == "triage" else "assigned_tickets"
    with (
        dg.DagsterInstance.get()
        if os.getenv("DAGSTER_HOME")
        else dg.DagsterInstance.ephemeral() as instance
    ):
        result = dg.materialize(assets, resources=resources, selection=[key], instance=instance)
        if args.command == "triage":
            with ledger() as db:
                pending = db.execute(
                    "SELECT id, revision, subject FROM current_routes WHERE team IS NULL ORDER BY id"
                )
                rows = [dict(row) for row in pending]
        else:
            rows = result.output_for_node(key)

        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
