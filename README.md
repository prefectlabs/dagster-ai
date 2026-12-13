# Dagster AI

![Dagster asset graph for a pipeline that redacts support tickets, labels topics, and creates embeddings for a DuckDB search index](docs/images/ticketgraph.png)

Dagster AI is a library of **composable AI operations for data pipelines**. It’s the successor to [Marvin](https://github.com/PrefectHQ/marvin/blob/2.3.7/README.md#tools), which expressed a wide range of AI tasks through a small vocabulary of typed Python functions.

An [operation](docs/functions/overview.mdx) describes what a model should do and what the next step can expect. [`classify`](docs/functions/classify.mdx) chooses exactly one option, so its result can determine which branch of a pipeline runs next. [`label`](docs/functions/label.mdx) returns every match, so a record can appear in several groups or none at all. Because the options are known in advance, Dagster AI uses [decision models](docs/providers/generation.mdx#decision-models) to evaluate them directly, without generating text.

Dagster AI extends that vocabulary to **datasets that change over time**. Whether an operation runs in a [Python asset](docs/dagster/assets.mdx) or a [Dagster Component](docs/dagster/catalog.mdx), Dagster can track which model produced the data, check its quality, and refresh just the partitions affected by a change.

## Example

Two assets read the same `tickets` dataset. [`label`](docs/functions/label.mdx) returns a list of matching topics for each ticket. [`embed`](docs/modeling/embeddings.mdx) returns a vector that represents the meaning of each ticket.

Each asset can refresh independently. When the topic list changes, Dagster can recompute the labels without calling the embedding model again.

### Python assets

Dagster passes both functions a list of messages and a shared [AI resource](docs/dagster/assets.mdx#resources) named `ai`. The resource supplies a decision model for `label` and an embedding model for `embed`.

```python
from dagster_ai import AI


@AI.asset
def ticket_topics(tickets, ai: AI):
    return ai.label(tickets, ["billing", "pricing", "security"])


@AI.asset
def ticket_embeddings(tickets, ai: AI):
    return ai.embed(tickets)
```

The [`@AI.asset` decorator](docs/dagster/assets.mdx#show-ai-in-lineage) adds the AI badge in the graph. Both operations also work inside an existing `@dagster.asset`.

### Dagster Components

The [Label and Embed Components](docs/recipes/component-search.mdx) apply the same operations to a table. Both read its `question` column. Label adds a `topics` column, and Embed adds the vector and its vector space ID. The [Component catalog](COMPONENTS.md) includes the YAML definitions and Dagster+ editor settings.

## Run the full pipeline locally

From the repository root, use Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/) to run the [support ticket pipeline](example/ticket_search.py). It runs without an API key using synthetic tickets and local rules, including a small set of synonyms for search.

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

The same operations work in a notebook, a Python asset, or a Dagster Component. The operation determines the shape of the result. For instance, `classify` picks one team to own a ticket and `label` returns every topic that applies.

| Operation | Example | Model |
| --- | --- | --- |
| [`cast`](docs/functions/cast.mdx) | Convert a survey response into a number | LLM or decision model by type |
| [`classify`](docs/functions/classify.mdx) | Route a ticket to exactly one team | Decision model |
| [`decide`](docs/functions/decide.mdx) | Check whether a customer agreed and flag uncertain replies | Decision model |
| [`embed`](docs/modeling/embeddings.mdx) | Find earlier tickets about the same issue | Embedding model |
| [`enrich`](docs/start/decisions.mdx) | Add a status to each existing task | LLM or decision model by field |
| [`extract`](docs/modeling/fields.mdx) | Find every commitment in a call, with an owner and deadline | LLM + decision model as needed |
| [`generate`](docs/functions/generate.mdx) | Create test data for a [ticket router](example/synthetic_tickets.py) | LLM + decision model as needed |
| [`label`](docs/functions/label.mdx) | Tag every topic a customer mentioned | Decision model |
| [`prompt`](docs/functions/prompt.mdx) | Write a typed [incident brief](example/incident_brief.py) | LLM or decision model by type |
| [`redact`](docs/functions/redact.mdx) | Mask contact details before indexing | Local rules, optional decision model |
| [`score`](docs/functions/score.mdx) | Rank tickets by severity | Decision model |
| [`summarize`](docs/functions/summarize.mdx) | Write a one-line preview of each ticket | LLM |

See [all operations](docs/functions/overview.mdx) or explore a [customer follow-up pipeline](docs/start/demo.mdx) that checks promises against later emails and keeps an agent’s reminder queue current.

## Configure models

The [AI resource](docs/dagster/assets.mdx#register-the-resource-in-a-project) accepts [Pydantic AI model IDs](docs/providers/generation.mdx). Each model role has its own optional default.

- `llm` writes summaries and extracts open-ended fields.
- `decision_model` handles Booleans, categories, labels, and scores. It supports [decision models](docs/providers/generation.mdx#decision-models) and [custom classifiers](docs/providers/custom.mdx).
- `embedding_model` creates vectors for documents and queries.

A model override can apply to one call or [one field](docs/modeling/routing.mdx). Booleans, classifications, labels, and scores always use a decision model, including nested fields and fallbacks. External requests require [explicit configuration](docs/operations/configuration.mdx).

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
