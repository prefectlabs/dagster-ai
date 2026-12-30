"""Local Component catalog. Use only the synthetic data in this example."""

import argparse
import os
from pathlib import Path
from typing import Literal

import dagster as dg
import duckdb

from dagster_ai import AI

from . import ai_defs
from .models import Commitment


def home():
    return Path(os.environ["DAGSTER_HOME"]).resolve()


def client():
    return AI(
        cache_path=str(home() / "predictions.db"),
    )


class Inbox(dg.IOManager):
    """Read synthetic messages on demand. No unredacted asset is written."""

    def load_input(self, context):
        return [
            {"id": 1, "question": "Where can I see my billing history? pat@example.com"},
            {"id": 2, "question": "Does pricing include a security review? 202-555-0148"},
        ]

    def handle_output(self, context, obj):
        raise NotImplementedError("Read-only inbox")


inbox = dg.SourceAsset("inbox", io_manager_key="inbox_io")


@dg.asset(kinds={"AI", "duckdb", "search"})
def search_index(searchable_tickets, ticket_topics):
    """Store topics and vectors for search."""
    topics = {row["id"]: row for row in ticket_topics}
    if (
        len(topics) != len(ticket_topics)
        or sorted(topics) != sorted(row["id"] for row in searchable_tickets)
        or any(topics[row["id"]]["question"] != row["question"] for row in searchable_tickets)
    ):
        raise ValueError("Refresh the topic and embedding branches for the same tickets")

    # Store the actual vector width. Never assume a particular model or dimensionality.
    rows = []
    spaces = set()
    for row in searchable_tickets:
        if not row.get("space") or not row.get("embedding"):
            raise ValueError("The index requires an embedding and a vector space for each ticket")
        spaces.add((row["space"], len(row["embedding"])))
        rows.append(
            (
                row["id"],
                row["question"],
                row["embedding"],
                row["space"],
                topics[row["id"]]["topics"],
            )
        )
    if len(spaces) > 1:
        raise ValueError("Rebuild the embedding column with a single model and revision")
    with duckdb.connect(str(home() / "catalog.duckdb")) as db:
        db.begin()
        db.execute("""
            CREATE OR REPLACE TABLE tickets(
                id INTEGER, question VARCHAR, embedding FLOAT[], space VARCHAR, topics VARCHAR[]
            )""")
        if rows:
            db.executemany("INSERT INTO tickets VALUES (?, ?, ?, ?, ?)", rows)
        db.commit()
    return len(rows)


def search(phrase, *, model=None):
    query = client().embed(phrase, input_type="query", model=model)
    with duckdb.connect(str(home() / "catalog.duckdb"), read_only=True) as db:
        if db.execute(
            """
            SELECT count(*) FROM tickets
            WHERE space IS DISTINCT FROM ? OR len(embedding) IS DISTINCT FROM ?
            """,
            [query.space, query.dimensions],
        ).fetchone()[0]:
            raise ValueError("Rebuild the index with the query model")
        if not any(query.values):
            return None
        return db.execute(
            """
            SELECT question FROM tickets
            WHERE list_inner_product(embedding, embedding) > 0
            AND list_cosine_similarity(embedding, ?::FLOAT[]) > 0
            ORDER BY list_cosine_similarity(embedding, ?::FLOAT[]) DESC, id
            LIMIT 1
            """,
            [query.values, query.values],
        ).fetchone()


@dg.asset
def replies():
    return [{"text": s} for s in ["No, I can’t.", "I’m unsure.", "I’ll send the report."]]


@dg.asset
def incidents():
    return [
        {"report": "Scheduled maintenance completed. All systems are healthy."},
        {"report": "Outage in all regions. Customers cannot sign in."},
    ]


@dg.asset
def reviews():
    return [{"review": s} for s in ["Fast and easy!", "It keeps crashing."]]


@dg.asset
def charges():
    return [{"memo": s} for s in ["AWS EMEA", "DELTA 0062341 ATLANTA", "JOES PIZZA NYC"]]


@dg.asset
def vendors():
    names = ["Amazon", "Amazon Web Services", "Delta Air Lines", "Delta Dental"]
    return [{"id": i, "name": name} for i, name in enumerate(names, start=1)]


@dg.asset
def survey():
    return [{"response": "three hundred dollars"}]


@dg.asset
def call_notes():
    from dagster_ai import Source

    return [Source(id="call-1", version="1", text="Alex: I’ll send the security report by Friday.")]


Team = Literal["billing", "security", "other"]


class AssignedCommitment(Commitment):
    team: Team


@dg.asset
def assigned_promises(promises: list[Commitment], ai: AI) -> list[AssignedCommitment]:
    teams = ai.classify.map(
        [promise.task for promise in promises],
        choices=Team,
        question="Which team handles the task?",
    ).outputs()
    return [
        AssignedCommitment(**promise.model_dump(), team=team)
        for promise, team in zip(promises, teams, strict=True)
    ]


tree = dg.ComponentTree.from_module(ai_defs, project_root=Path(__file__).parent)
defs = dg.Definitions.merge(
    tree.build_defs(),
    dg.Definitions(
        assets=[
            inbox,
            call_notes,
            survey,
            charges,
            vendors,
            reviews,
            incidents,
            replies,
            assigned_promises,
            search_index,
        ],
        resources={"ai": client(), "inbox_io": Inbox()},
    ),
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search")
    parser.add_argument("--query-model", help="Match an explicit Embed model override")
    parser.add_argument("--asset", action="append")
    args = parser.parse_args()
    if args.query_model and not args.search:
        parser.error("--query-model requires --search")
    if args.search:
        result = search(args.search, model=args.query_model)
        print(result[0] if result else "No match")
    else:
        with dg.DagsterInstance.get() as instance:
            result = dg.materialize(
                list(defs.assets),
                resources=defs.resources,
                instance=instance,
                selection=args.asset or None,
            )
            for event in result.get_asset_materialization_events():
                meta = event.event_specific_data.materialization.metadata
                print(
                    event.asset_key.to_user_string(),
                    {
                        k: v.value
                        for k, v in meta.items()
                        if k
                        in {
                            "ai/model_calls",
                            "ai/cache_hits",
                            "ai/generation_calls",
                            "dagster/row_count",
                        }
                    },
                )
