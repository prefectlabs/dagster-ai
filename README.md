# Dagster Context

**Context engineering for AI applications.** Dagster Context is a private Python library for preparing data that agents and people can use. It turns the contents of messages, documents and calls into datasets that Dagster can store, check and refresh.

A product team wants a report on the questions customers ask. A support assistant needs to find similar tickets. They can share the same table. First remove contact details, then label the questions and add a vector column for search.

![Redacted tickets, topics and embeddings in DuckDB](docs/images/tickettable.png)

The first Dagster asset returns the redacted text. The next assigns every applicable topic to each question. Both operations also work in plain Python.

```python
import dagster as dg
from dagster_context import AI, redact


@dg.asset
def tickets():
    inbox = [
        "Where can I see my billing history? pat@example.com",
        "Does pricing include a security review? 202-555-0148",
    ]
    return redact(inbox)


@dg.asset
def ticket_topics(tickets):
    ai = AI(
        decision_model="fixture:decisions-v1",
        require_redaction=True,
    )
    return ai.label(tickets, ["billing", "pricing", "security"])
```

The [redaction guide](docs/functions/redact.mdx) describes the local rules and their limitations. For names and confidential pricing, the [support notes recipe](docs/recipes/private-notes.mdx) combines a local detector with a decision about each line. Python applies the edits and preserves the surrounding text. The model guard rejects recognized patterns. Apply access controls to the resulting datasets.

## Support ticket quickstart

Run these commands from the repository root with Python 3.11–3.13 and uv. The first example materializes two assets in memory. The next builds a searchable DuckDB table and reads it in a fresh process.

```bash
uv sync --locked --all-packages --no-editable
uv run --no-editable example/quickstart.py
source example/tickets.sh
uv run --no-editable example/ticket_search.py
uv run --no-editable example/ticket_search.py "past invoices"
uv run --no-editable dagster dev -f example/ticket_search.py -h 127.0.0.1 -p 3138
```

The query returns **Where can I see my billing history? [EMAIL]** Open [Lineage](http://127.0.0.1:3138/asset-groups) or [the table preview](http://127.0.0.1:3138/assets/ticket_index?view=events). The offline embedding fixture uses four hand-coded features. The search ranks rows by cosine similarity. See the [DuckDB recipe](docs/recipes/semantic-search.mdx) for the query and storage layout.

## AI operations in a pipeline

The [operation guide](docs/functions/overview.mdx) follows the functional vocabulary developed at Prefect in Marvin. Use `cast` for one typed value, `extract` for every supported finding, `classify` for one choice and `label` for a subset. Use `decide` for yes or no, `score` for an ordered rubric and `enrich` to add fields. Write a preview with `summarize`, then `embed` the text and [retrieve passages](docs/functions/retrieval.mdx) for an agent.

Dagster captures [usage metadata](docs/dagster/metadata.mdx) automatically. To inspect a cold call and a cache hit with Pydantic AI’s offline test model, run `source example/tickets.sh` followed by `uv run --no-editable example/usage.py`. The test model reports synthetic tokens and returns placeholder text.

## Model selection

The base package requires no provider SDK. Install only the `pydantic-ai-slim` extras you use. The development checkout includes SDKs for offline integration tests.

Use [Pydantic AI model IDs](docs/providers/generation.mdx) for structured generation, decisions and embeddings. Every inferred Boolean, classification and label set requires a decision model, including nested fields and fallbacks. No provider is enabled by default. This example configures the models without invoking them.

```python
from dagster_context import AI

writer = "openai:gpt-4o-mini"
decisions = "typesafe:jev-latest"
vectors = "openai:text-embedding-3-small"
ai = AI(
    llm=writer,
    decision_model=decisions,
    embedding_model=vectors,
    allowed_models=[writer, decisions, vectors],
    allow_external=True,
)
```

## Customer follow-ups

Use a separate terminal for this example. It includes account partitions, an intentional check failure, recovery and a scoped agent refresh. All demo inputs and predictions are synthetic. After dependency installation the pipeline runs locally without credentials. Skip reset and seed to inspect existing history.

```bash
cd example
uv sync --locked
source env.sh
uv run dg check defs
uv run --offline --frozen python -m customer_intelligence.demo reset
uv run --offline --frozen python -m customer_intelligence.demo seed
uv run dg dev --host 127.0.0.1 --port 3137
```

On a customer call, Priya and Nia promised to send documents. Nia later confirmed delivery. Open [reminder events](http://127.0.0.1:3137/assets/reminder_queue?view=events). Priya owes Acme the security packet by Friday. The deliberately failed acceptance check remains visible in [history](http://127.0.0.1:3137/assets/follow_ups?view=checks). The [walkthrough](docs/start/demo.mdx) explains all eleven runs. Reset archives the existing demo state beside it. Stop the server before resetting. Repeated seed runs require a reset. A plain build can use a warm cache.

In a second terminal, from the repository root, read the approved version, compare the CRM path and find Marco’s suggestion.

```bash
cd example
source env.sh
uv run python -m customer_intelligence.demo read
uv run python -m customer_intelligence.demo crm
uv run python -m customer_intelligence.demo plan
uv run python -m customer_intelligence.demo search
```

## Documentation

The 32 Mintlify pages live in [docs](docs/docs.json). Use Node 22 or 24 and npm from the repository root.

```bash
npm ci
npm run docs:check
npm run docs
```

Open the [Mintlify preview](http://localhost:3187/welcome). The preview uses the Mintlify CLI and local MDX files. It requires no sign-in for page navigation. Login-dependent search is outside the offline demo.

## Verification

Run these commands at the repository root. The dependency lock covers the example and library. The test suite uses temporary stores and exercises both definitions, including cold Component materialization and a fresh process reading the approved snapshot.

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

The replay compares known candidates and extraction on 120 synthetic template cases each. It measures fixture execution and routing only. See [Decisions](DECISIONS.md) for assumptions and adoption gates.

## Where to look

- [Planner](src/dagster_context/plan.py), [execution](src/dagster_context/runtime.py), [Pydantic AI integration](src/dagster_context/providers.py) and [public types](src/dagster_context/types.py).
- [Models](example/src/customer_intelligence/models.py), [assets and checks](example/src/customer_intelligence/pipeline.py), [DuckDB I/O](example/src/customer_intelligence/storage.py) and [agent tools](example/src/customer_intelligence/agent.py).
- [YAML instance](example/src/customer_intelligence/defs/extraction/defs.yaml) and [alternate location](example/src/customer_intelligence/component_location.py). Run it with `uv run python -m customer_intelligence.demo component` from the initialized example.
- [Costs](docs/operations/costs.mdx), [privacy](docs/operations/privacy.mdx), [failures](docs/operations/failures.mdx) and [troubleshooting](docs/reference/troubleshooting.mdx).

Private development only. The local stores, recordings and generated reports are ignored by Git.
