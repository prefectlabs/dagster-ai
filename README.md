# Dagster AI

Dagster AI is a library of **composable AI operations for data pipelines**. It’s the successor to [Marvin](https://github.com/PrefectHQ/marvin/blob/2.3.7/README.md#tools), which expressed a wide range of AI tasks through a small vocabulary of typed Python functions.

A pipeline can extract records from documents, summarize conversations, or add embeddings to a table for semantic search. Each [operation](docs/functions/overview.mdx) pairs a task with a result type. Dagster AI calls the configured model and validates the result, so the next step can use it directly.

![Classify assigns “Fast and easy!” one sentiment, Positive. Label returns two qualities, Speed and Usability. Embed returns a vector for search.](docs/images/operations.svg)

Dagster AI extends that vocabulary to **datasets that change over time**. Whether an operation runs in a [Python asset](docs/dagster/assets.mdx) or a [Dagster Component](docs/dagster/catalog.mdx), Dagster AI records which models ran and how much work they did. When the data changes, the prediction cache can reuse responses for unchanged inputs.

## AI assets

When two operations use the same input, you can give each one its own asset. That lets you change the model or settings for one operation and reuse the other’s results.

For example, two assets read the same `tickets` dataset. [`label`](docs/functions/label.mdx) returns a list of matching topics for each ticket. [`embed`](docs/modeling/embeddings.mdx) returns a vector that represents the meaning of each ticket.

When the topic list changes, Dagster can recompute the labels without calling the embedding model again.

### Python assets

You can call any Dagster AI operation inside an existing `@dg.asset`. To share model settings across assets, register `AI` once as a [Dagster resource](docs/dagster/assets.mdx#resources).

Here `tickets` supplies the messages. The shared `ai` resource supplies a decision model for `label` and an embedding model for `embed`.

Every operation has a [`.map` method](docs/modeling/collections.mdx) for processing inputs independently. For example, `ai.label(tickets, topics)` labels the collection as a whole. Use `ai.label.map(tickets, topics)` for one list of topics per ticket. If you used implicit batching in an earlier version, add `.map` to keep the per-row behavior.

```python
import dagster as dg
from dagster_ai import AI


@dg.asset
def ticket_topics(tickets, ai: AI):
    return ai.label.map(tickets, ["billing", "pricing", "security"])


@dg.asset
def ticket_embeddings(tickets, ai: AI):
    return ai.embed.map(tickets)
```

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

![Dagster asset graph for a pipeline that redacts support tickets, labels topics, and creates embeddings for a DuckDB search index](docs/images/ticketgraph.png)

Select `ticket_embeddings` and click **Materialize** to run just that asset again. Open [Events](http://127.0.0.1:3138/assets/ticket_embeddings?view=events) and look for **two cache hits and zero model calls**. Dagster AI automatically records [model calls, token usage, elapsed time, and cache hits](docs/dagster/metadata.mdx) on each AI asset.

## Choose an AI operation

The same operations work in a notebook, a Python asset, or a Dagster Component. Choose one by the result you need. For example, `classify` picks a single value from your choices. `label` can return any subset of them, including an empty list.

| Operation | Result | Model |
| --- | --- | --- |
| [`cast`](docs/functions/cast.mdx) | One value of the requested type per input | LLM or decision model by type |
| [`classify`](docs/functions/classify.mdx) | One of the supplied choices | Decision model |
| [`decide`](docs/functions/decide.mdx) | A yes-or-no answer | Decision model |
| [`embed`](docs/modeling/embeddings.mdx) | A vector for similarity search | Embedding model |
| [`enrich`](docs/start/decisions.mdx) | The original record with additional fields | LLM or decision model by field |
| [`extract`](docs/modeling/fields.mdx) | A list of matches supported by the source | LLM + decision model as needed |
| [`generate`](docs/functions/generate.mdx) | A fixed number of synthetic examples | LLM + decision model as needed |
| [`label`](docs/functions/label.mdx) | Every matching label in the supplied order | Decision model |
| [`prompt`](docs/functions/prompt.mdx) | One answer to an instruction, as text or a typed value | LLM or decision model by type |
| [`redact`](docs/functions/redact.mdx) | A copy with sensitive text masked | Local rules, optional decision model |
| [`score`](docs/functions/score.mdx) | A numeric rating on an ordered scale | Decision model |
| [`summarize`](docs/functions/summarize.mdx) | One summary per input | LLM |

The [operation guide](docs/functions/overview.mdx) compares return types and model requirements. For runnable examples, try [generating a test set](example/synthetic_tickets.py), [writing a typed incident brief](example/incident_brief.py), or [tracking customer follow-ups](docs/start/demo.mdx).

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
