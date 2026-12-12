# Dagster Context

**Build AI pipelines with ordinary Dagster assets.** Extract action items from calls, classify support tickets, or build a semantic search index from internal documents. Dagster tracks which data went into each asset and what it took to produce it.

![Dagster pipeline with redacted tickets, topic labels, embeddings and a DuckDB search index](docs/images/ticketgraph.png)

The [support ticket pipeline](example/ticket_search.py) lets you filter tickets by topic and search by meaning. A search for **past invoices** finds “Where can I see my billing history?” Neither search word appears in the ticket.

## Add AI to a pipeline

An **asset** is a dataset Dagster can build and refresh. If your `tickets` asset returns a list of support messages, these two assets add topic labels and embeddings. Dagster supplies the messages as `tickets` and your configured [AI resource](docs/dagster/assets.mdx#resources) as `ai`.

```python
import dagster as dg
from dagster_context import AI


@dg.asset
def ticket_topics(tickets, ai: AI):
    return ai.label(tickets, ["billing", "pricing", "security"])


@dg.asset
def ticket_embeddings(tickets, ai: AI):
    return ai.embed(tickets)
```

`label` assigns every applicable topic. A question about pricing for a security review counts toward both topics. `embed` creates one vector per message. If you change the topics, Dagster can reuse the existing vectors.

## Run the example

Use Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/) from the repository root. The examples use synthetic tickets and deterministic local models. You can run them without an API key.

```bash
uv sync --locked --all-packages --no-editable
uv run --no-editable example/quickstart.py
```

The [quickstart](example/quickstart.py) removes contact details and prints a report with three topic mentions across two tickets.

```text
Where can I see my billing history? [EMAIL]
Does pricing include a security review? [PHONE]
{'billing': 1, 'pricing': 1, 'security': 1}
```

To build the full search index, run the four assets and query the saved DuckDB table in a separate process.

```bash
source example/tickets.sh
uv run --no-editable example/ticket_search.py
uv run --no-editable example/ticket_search.py "past invoices"
uv run --no-editable dagster dev -f example/ticket_search.py -h 127.0.0.1 -p 3138
```

Open [Lineage](http://127.0.0.1:3138/asset-groups) to see the pipeline. Inspect [embedding usage](http://127.0.0.1:3138/assets/ticket_embeddings?view=events) and [the DuckDB table](http://127.0.0.1:3138/assets/ticket_index?view=events). The [search recipe](docs/recipes/semantic-search.mdx) explains the four hand-coded features used by the demo and how to replace them with a trained model.

## What can you build?

| Goal | Example |
| --- | --- |
| Remove names and private pricing before indexing | [Redact support notes](docs/recipes/private-notes.mdx) |
| Route each ticket to one team and assign multiple topics | [Classify and label tickets](docs/recipes/tickets.mdx) |
| Let a person review uncertain answers | [Return `False`, `None` or `True`](docs/functions/decide.mdx) |
| Keep an agent’s reminder queue up to date | [Extract commitments and check their status](docs/start/demo.mdx) |
| Give an agent relevant passages with citations | [Retrieve evidence](docs/recipes/retrieval.mdx) |

## Models and observability

Register the [AI resource](docs/dagster/assets.mdx#resources) once per project. You can also use the [same operations](docs/functions/overview.mdx) in plain Python. Their vocabulary comes from our work on [Marvin](https://github.com/PrefectHQ/marvin) at Prefect.

Dagster Context accepts [Pydantic AI model IDs](docs/providers/generation.mdx) for three roles. Use `llm` for open-ended text, `decision_model` for bounded judgments and `embedding_model` for vectors. [Jev](docs/providers/jev.mdx) is a decision model accessed through Pydantic AI. Boolean fields, classifications and labels always use a decision model, including nested fields and fallbacks.

Install the provider extras you use. External calls require explicit approval in the [client configuration](docs/operations/configuration.mdx). Dagster records [usage and timing](docs/dagster/metadata.mdx) automatically. You can inspect a simulated request and cache hit by running `uv run --no-editable example/usage.py` after sourcing `example/tickets.sh`.

## Documentation

Preview the [Mintlify documentation](docs/welcome.mdx) locally with Node 22 or 24 and npm from the repository root.

```bash
npm ci
npm run docs:check
npm run docs
```

Open the [Mintlify preview](http://localhost:3187/welcome). The preview uses the Mintlify CLI and local MDX files. It requires no sign-in for page navigation. Login-dependent search is outside the offline demo.

## Verification

Run these commands at the repository root. The dependency lock covers the example and library. The tests run the examples in temporary stores, check the README and docs examples, and verify that an agent can read an approved result from a fresh process.

```bash
uv sync --locked --all-packages
export PYTHONPATH="$PWD/src:$PWD/example/src"
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
MYPYPATH="$PYTHONPATH" uv run mypy src/dagster_context tests/typing_contract.py --ignore-missing-imports
uv run python scripts/replay.py
uv build --wheel --out-dir work/dist
```

The replay runs 120 synthetic cases twice. One pipeline receives a list of candidate tasks. The other extracts that list from transcripts. Both runs check which models handle the work. See [Decisions](DECISIONS.md) for assumptions and limits.

## Where to look

- [Planner](src/dagster_context/plan.py), [execution](src/dagster_context/runtime.py), [Pydantic AI integration](src/dagster_context/providers.py) and [public types](src/dagster_context/types.py).
- [Models](example/src/customer_intelligence/models.py), [assets and checks](example/src/customer_intelligence/pipeline.py), [DuckDB I/O](example/src/customer_intelligence/storage.py) and [agent tools](example/src/customer_intelligence/agent.py).
- [YAML instance](example/src/customer_intelligence/defs/extraction/defs.yaml) and [alternate location](example/src/customer_intelligence/component_location.py). Run it with `uv run python -m customer_intelligence.demo component` from the initialized example.
- [Costs](docs/operations/costs.mdx), [privacy](docs/operations/privacy.mdx), [failures](docs/operations/failures.mdx) and [troubleshooting](docs/reference/troubleshooting.mdx).

Private development only. The local stores, recordings and generated reports are ignored by Git.
