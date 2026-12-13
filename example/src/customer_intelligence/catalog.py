"""Local Component catalog. Use only the synthetic data in this example."""

import argparse
import os
from pathlib import Path

import dagster as dg
import duckdb

from dagster_ai import AI

from . import ai_defs


def home():
    return Path(os.environ["DAGSTER_HOME"]).resolve()


def client():
    return AI(
        llm="fixture:text-v1",
        decision_model="fixture:decisions-v1",
        embedding_model="fixture:tickets-v1",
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


@dg.asset(kinds={"duckdb", "search"})
def search_index(searchable_tickets, ticket_topics):
    """Persist text and document vectors for a separate query process."""
    topics = {row["id"]: row["topics"] for row in ticket_topics}
    if len(topics) != len(ticket_topics) or sorted(topics) != sorted(
        row["id"] for row in searchable_tickets
    ):
        raise ValueError("Refresh the topic and embedding branches for the same tickets")
    with duckdb.connect(str(home() / "catalog.duckdb")) as db:
        db.begin()
        db.execute(
            "CREATE OR REPLACE TABLE tickets(id INTEGER, question VARCHAR, embedding FLOAT[4], space VARCHAR, topics VARCHAR[])"
        )
        db.executemany(
            "INSERT INTO tickets VALUES (?, ?, ?, ?, ?)",
            [
                (row["id"], row["question"], row["embedding"], row["space"], topics[row["id"]])
                for row in searchable_tickets
            ],
        )
        db.commit()
    return len(searchable_tickets)


def search(phrase):
    query = client().embed(phrase, input_type="query")
    if not any(query.values):
        return None
    with duckdb.connect(str(home() / "catalog.duckdb"), read_only=True) as db:
        if db.execute(
            "SELECT count(*) FROM tickets WHERE space IS DISTINCT FROM ?", [query.space]
        ).fetchone()[0]:
            raise ValueError("Rebuild the index with the query model")
        return db.execute(
            """
            SELECT question FROM tickets
            WHERE array_inner_product(embedding, embedding) > 0
            AND array_cosine_similarity(embedding, ?::FLOAT[4]) > 0
            ORDER BY array_cosine_similarity(embedding, ?::FLOAT[4]) DESC, id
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
def survey():
    return [{"response": "three hundred dollars"}]


@dg.asset
def call_notes():
    from dagster_ai import Source

    return [Source(id="call-1", version="1", text="Alex: I’ll send the security report by Friday.")]


tree = dg.ComponentTree.from_module(ai_defs, project_root=Path(__file__).parent)
defs = dg.Definitions.merge(
    tree.build_defs(),
    dg.Definitions(
        assets=[inbox, call_notes, survey, incidents, replies, search_index],
        resources={"ai": client(), "inbox_io": Inbox()},
    ),
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search")
    parser.add_argument("--asset", action="append")
    args = parser.parse_args()
    if args.search:
        result = search(args.search)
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
