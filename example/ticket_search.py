"""Materialize the quickstart tickets in DuckDB and search them across processes."""

import os
import sys
from pathlib import Path

import dagster as dg
import duckdb
from quickstart import ticket_topics, tickets

from dagster_ai import AI, ConfigurationError, Source

ROOT = Path(os.environ.get("TICKET_HOME", Path(__file__).parent / ".state-tickets"))
DATABASE = ROOT / "tickets.duckdb"


def client():
    return AI(
        require_redaction=True,
        decision_model="fixture:decisions-v1",
        embedding_model="fixture:tickets-v1",
        cache_path=str(ROOT / "embeddings.sqlite"),
    )


ticket_embeddings = AI.asset.embed.map(
    tickets,
    name="ticket_embeddings",
    kinds={"embed"},
    description="Create a vector for each ticket.",
)


@dg.asset(kinds={"AI", "duckdb", "search"})
def ticket_index(context, tickets, ticket_topics, ticket_embeddings):
    """Search tickets by meaning."""
    vectors = ticket_embeddings
    if any(
        vec.source_id != Source.local(text).id for text, vec in zip(tickets, vectors, strict=True)
    ):
        raise ConfigurationError("Refresh ticket embeddings before rebuilding the index.")
    rows = [
        (text, topics, vector.values, vector.space)
        for text, topics, vector in zip(tickets, ticket_topics, vectors, strict=True)
    ]
    width = vectors[0].dimensions if vectors else 4
    with duckdb.connect(str(DATABASE)) as db:
        db.begin()
        db.execute(f"""
            CREATE OR REPLACE TABLE ticket_index (
                ticket VARCHAR, topics VARCHAR[], embedding FLOAT[{width}], space VARCHAR
            )
        """)
        if rows:
            db.executemany("INSERT INTO ticket_index VALUES (?, ?, ?, ?)", rows)
        db.commit()
    # Only the synthetic example displays row contents in the Dagster UI.
    preview = "| Ticket | Topics | Embedding |\n| --- | --- | --- |\n"
    for text, topics, values, _ in rows:
        preview += f"| {text} | {', '.join(topics)} | {values} |\n"
    context.add_output_metadata(
        {
            "Table preview": dg.MetadataValue.md(preview),
            "Rows": len(rows),
        }
    )
    return len(rows)


def search(text: str) -> str | None:
    ai = client()
    query = ai.embed(ai.redact(text), input_type="query")
    if not any(query.values):
        return None
    with duckdb.connect(str(DATABASE), read_only=True) as db:
        if db.execute(
            "SELECT count(*) FROM ticket_index WHERE space IS DISTINCT FROM ?", [query.space]
        ).fetchone()[0]:
            raise ConfigurationError("Rebuild the table with the current embedding model.")
        row = db.execute(
            f"""
            SELECT ticket, array_cosine_similarity(embedding, ?::FLOAT[{query.dimensions}]) AS score
            FROM ticket_index
            WHERE score > 0
            ORDER BY score DESC, ticket LIMIT 1
        """,
            [query.values],
        ).fetchone()
        return row[0] if row else None


assets = [tickets, ticket_topics, ticket_embeddings, ticket_index]
resources = {"ai": client()}
defs = dg.Definitions(assets=assets, resources=resources)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) == 1:
        with (
            dg.DagsterInstance.get()
            if os.getenv("DAGSTER_HOME")
            else dg.DagsterInstance.ephemeral() as instance
        ):
            result = dg.materialize(assets, resources=resources, instance=instance)
            print(f"{result.output_for_node('ticket_index')} tickets indexed")
    else:
        print(search(" ".join(sys.argv[1:])) or "No match")
