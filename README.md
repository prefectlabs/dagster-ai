# Dagster AI

![Dagster asset graph for a pipeline that redacts support tickets, labels topics, and creates embeddings for a DuckDB search index](docs/images/ticketgraph.png)

**AI operations for data pipelines.** Extract action items from calls, classify support tickets, and build semantic search indexes in ordinary Dagster assets.

Dagster AI brings the Python operations we developed at Prefect for [Marvin](https://github.com/PrefectHQ/marvin) into Dagster. Each asset records which models ran, how many tokens they used, and how long they took.

## Build a context pipeline

A support agent can search past tickets without processing the whole inbox on every request. Start with a `tickets` asset containing redacted messages. Add one asset for topic labels and another for embeddings.

```python
import dagster as dg
from dagster_ai import AI


@dg.asset
def ticket_topics(tickets, ai: AI):
    return ai.label(tickets, ["billing", "pricing", "security"])


@dg.asset
def ticket_embeddings(tickets, ai: AI):
    return ai.embed(tickets)
```

- **Filter by topic.** “Does pricing include a security review?” gets both `pricing` and `security`. [`label`](docs/functions/label.mdx) returns every matching topic for each ticket.
- **Search by meaning.** A search for *past invoices* finds “Where can I see my billing history?” even though neither word appears in the ticket. [`embed`](docs/modeling/embeddings.mdx) gives each question a vector you can compare with the search query.

Dagster passes both functions the same messages and a shared [`AI` resource](docs/dagster/assets.mdx#resources). Configure the models once. When you add a new topic, rerun `ticket_topics` and reuse the saved embeddings.

## Try it locally

From the repository root, use Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/) to run the [support ticket pipeline](example/ticket_search.py). It uses synthetic tickets and local rules, including a small set of synonyms for search. You don’t need an API key.

```bash
uv sync --locked --all-packages --no-editable
source example/tickets.sh
uv run --no-editable example/ticket_search.py
uv run --no-editable example/ticket_search.py "past invoices"
```

The first run saves the redacted tickets, topics, and embeddings in DuckDB. The second reads that table and returns the closest match.

```text
Where can I see my billing history? [EMAIL]
```

Try `"audit cost"` to find the question about pricing and security. The [search recipe](docs/recipes/semantic-search.mdx) shows the SQL and explains how to use a trained embedding model.

## Inspect a run in Dagster

Start Dagster in the same terminal and open [Lineage](http://127.0.0.1:3138/asset-groups).

```bash
uv run --no-editable dagster dev -f example/ticket_search.py -h 127.0.0.1 -p 3138
```

Select `ticket_embeddings` and click **Materialize** to run just that asset again. Open [Events](http://127.0.0.1:3138/assets/ticket_embeddings?view=events) and look for **two cache hits and zero model calls**. Dagster AI automatically records [model calls, token usage, elapsed time, and cache hits](docs/dagster/metadata.mdx) on each AI asset.

## Choose an AI operation

You can try an operation in a notebook, then use the same call in a Dagster asset when you want to store, check, or refresh the result.

| What you need | Operation | Example |
| --- | --- | --- |
| An instruction you build at run time | [`prompt`](docs/functions/prompt.mdx) | Write an [incident brief](example/incident_brief.py) with a typed subject and owning team |
| Synthetic data | [`generate`](docs/functions/generate.mdx) | Try a [ticket router](example/synthetic_tickets.py) before connecting a live inbox |
| Normalized values | [`cast`](docs/functions/cast.mdx) | Convert a survey response into a number or a list of numbers |
| Structured records from text | [`extract`](docs/modeling/fields.mdx) | Find every commitment in a call, with an owner and deadline |
| One category | [`classify`](docs/functions/classify.mdx) | Route a ticket to one support team |
| Zero or more categories | [`label`](docs/functions/label.mdx) | Tag all the topics a customer mentioned |
| A yes, no, or uncertain answer | [`decide`](docs/functions/decide.mdx) | Check whether a customer agreed and send uncertain replies for review |
| Redacted text | [`redact`](docs/functions/redact.mdx) | Remove recognized contact details before indexing |
| A vector for search | [`embed`](docs/modeling/embeddings.mdx) | Find earlier tickets about the same issue |

See [all operations](docs/functions/overview.mdx) or explore a [customer follow-up pipeline](docs/start/demo.mdx) that checks promises against later emails and keeps an agent’s reminder queue current.

## Configure models

The [AI resource](docs/dagster/assets.mdx#register-the-resource-in-a-project) accepts [Pydantic AI model IDs](docs/providers/generation.mdx). Set only the defaults you need.

- `llm` writes summaries and extracts open-ended fields.
- `decision_model` handles Booleans, categories, labels, and scores. [Jev](docs/providers/jev.mdx) is one option through Pydantic AI.
- `embedding_model` creates vectors for documents and queries.

You can override a default for one call or [one field](docs/modeling/routing.mdx). Boolean fields, classifications, and labels always use a decision model, including nested fields and fallbacks. External requests require [explicit configuration](docs/operations/configuration.mdx).

## Documentation and development

Start with the [two-asset quickstart](docs/start/extraction.mdx), [privacy guide](docs/operations/privacy.mdx), or [troubleshooting guide](docs/reference/troubleshooting.mdx).

<details>
<summary>Preview the Mintlify docs</summary>

From the repository root with Node 22 or 24 and npm, run the following commands and open [the local preview](http://localhost:3187/welcome).

```bash
npm ci
npm run docs:check
npm run docs
```

</details>

<details>
<summary>Run the tests and build the package</summary>

The [offline tests](docs/dagster/testing.mdx) run the README and documentation examples, verify model routing, and check that an agent can read approved data in a fresh process. They require no provider credentials. Use `AI(llm="test", embedding_model="test")` for Pydantic AI’s local test models.

```bash
uv sync --locked --all-packages
export PYTHONPATH="$PWD/src:$PWD/example/src"
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
MYPYPATH="$PYTHONPATH" uv run mypy src/dagster_ai tests/typing_contract.py --ignore-missing-imports
uv run python scripts/replay.py
uv build --wheel --out-dir work/dist
```

The replay runs 120 synthetic cases twice. One pipeline receives a list of candidate tasks. The other extracts that list from transcripts. See [Decisions](DECISIONS.md) for assumptions and limits.

</details>
