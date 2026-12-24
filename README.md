# Dagster AI

A standard library of small AI operations for data pipelines.

Dagster AI is a standalone Python library for building applications and data pipelines with LLMs. It packages common AI tasks as small, typed operations that work across compatible models and providers. Its [first-class integration with Dagster](docs/dagster/assets.mdx) lets each operation run as an asset alongside the rest of the pipeline.

![Dagster AI turns "My agent actually worked!" into positive sentiment, the labels agents and relief, and an embedding vector.](docs/images/operations.gif)

Each [operation](docs/functions/basics.mdx) gives you a typed Python result. A model might classify a support email in a single request. If a customer asks when their order will ship, you can use [`ai.prompt`](docs/functions/prompt.mdx#give-the-agent-a-python-function) to give an agent a [tool](docs/functions/tools.mdx) to look up the shipping date. The agent can take several turns to produce one record with the date and a draft reply.

You can combine these operations into larger workflows and switch between compatible [models and providers](docs/operations/configuration.mdx) without rewriting the steps.

## Composable operations

A support ticket needs [an assigned team](docs/functions/classify.mdx), [a short summary](docs/functions/summarize.mdx) and [every order number](docs/modeling/fields.mdx) from the same email. Once [`redact`](docs/functions/redact.mdx) masks the sender’s address, all three operations can work from the same message.

![A redacted email feeds classify, summarize and extract. Their results form a ticket for Billing with the summary “Duplicate charge” and order number 4821.](docs/images/overview.gif)

To run this example, follow the [installation guide](docs/start/install.mdx) and set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. Hosted model calls may incur charges.

```python
from dagster_ai import AI

ai = AI()
email = "I was charged twice for order #4821. Reach me at sam@example.com"

redacted = ai.redact(email)
team = ai.classify(redacted, ["Billing", "Shipping", "Other"])
orders = ai.extract(redacted, int, instructions="Order numbers")
summary = ai.summarize(redacted, instructions="Use a short issue title")

support_ticket = {"team": team, "orders": orders, "summary": summary}
print(support_ticket)
```

```text
{'team': 'Billing', 'orders': [4821], 'summary': 'Duplicate charge'}
```

The order numbers come back as a list of integers, so the same code handles emails that mention several orders. The [first pipeline guide](docs/start/pipeline.mdx) runs this [Python function](example/support_ticket.py) and the [Dagster version](example/support_ticket_assets.py) on the same message.

## Built-in batch support

Every operation has a [`.map()` method](docs/modeling/collections.mdx). For a batch of messages, `ai.extract.map(messages, instructions="Email addresses")` returns one list of addresses per message, in order. A message with no addresses keeps its place with an empty list.

## Native Dagster support

The [`AI.asset` shortcut](docs/dagster/assets.mdx#the-asset-shortcut) turns one operation into a Dagster asset. In the [support ticket pipeline](docs/welcome.mdx#running-a-pipeline-in-dagster), `AI.asset.redact(email, name="redact")` creates the asset that supplies the redacted email to all three branches. A final Python asset assembles the ticket.

![Dagster shows email feeding redact. The team, orders and summary assets feed support_ticket.](docs/images/email-lineage.png)

Dagster stores the outputs of these assets. A change to the summary instructions only needs a new summary and an updated ticket. Dagster can reuse the saved team and order numbers.

When several operations belong in one materialization, a [Python asset](docs/dagster/assets.mdx#use-ai-in-an-asset) can call the `AI` resource directly and combine the results with custom logic. In either case, the asset’s **Events** tab shows [model calls, elapsed time and available token counts](docs/dagster/metadata.mdx).

### Labeling and embedding a batch

For a collection of tickets, `.map()` applies an operation to each ticket independently. Here [`label`](docs/functions/label.mdx) picks every matching topic and [`embed`](docs/modeling/embeddings.mdx) creates a vector for search. Both assets read the same cleaned messages.

```python
import dagster as dg
from dagster_ai import AI

tickets = dg.AssetKey("tickets")
topics = ["billing", "pricing", "security"]

ticket_topics = AI.asset.label.map(tickets, topics, name="ticket_topics")
ticket_embeddings = AI.asset.embed.map(tickets, name="ticket_embeddings")
```

When the topic list changes, you can refresh `ticket_topics` without calling the embedding model again. You can also [reuse individual predictions](docs/operations/cache.mdx) by caching responses locally or saving results in your warehouse.

### Dagster Components

For operations with a [Dagster Component](docs/dagster/catalog.mdx), the asset can also be defined in YAML or the Dagster+ editor. The [Label and Embed Components](docs/recipes/component-search.mdx) apply the same operations to a table. Both read its `question` column. Label adds a `topics` column, and Embed adds the vector and its vector space ID. The [Component catalog](COMPONENTS.md) includes the YAML definitions and Dagster+ editor settings.

### Searching the batch in DuckDB

From the repository root, use Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/) to run the [search pipeline](example/ticket_search.py). Set `OPENAI_API_KEY` for the embedding model. The pipeline redacts the synthetic tickets locally before sending them to OpenAI.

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

### Cache hits in Dagster

Start Dagster in the same terminal and open [Lineage](http://127.0.0.1:3138/asset-groups).

```bash
uv run --no-editable dagster dev -f example/ticket_search.py -h 127.0.0.1 -p 3138
```

![Dagster asset graph for a pipeline that redacts support tickets, labels topics, and creates embeddings for a DuckDB search index](docs/images/ticketgraph.png)

Select `ticket_embeddings` and click **Materialize** to run just that asset again. Open [Events](http://127.0.0.1:3138/assets/ticket_embeddings?view=events) and look for **two cache hits and zero model calls**. The example sets `cache_path` to `example/.state-tickets/embeddings.sqlite`, so the asset can read both vectors from the first run. Dagster AI automatically records [model calls, token usage, elapsed time, and cache hits](docs/dagster/metadata.mdx) on each AI asset.

## Choose an AI operation

Every operation works in a notebook or Python asset. The [Component catalog](COMPONENTS.md) lists the subset available in YAML. Choose one by the result you need. For example, `classify` picks a single value from your choices. `label` can return any subset of them, including an empty list.

| Family | Operations |
| --- | --- |
| Decisions | [`classify`](docs/functions/classify.mdx), [`decide`](docs/functions/decide.mdx), [`label`](docs/functions/label.mdx), [`score`](docs/functions/score.mdx), [`sentiment`](docs/functions/sentiment.mdx) |
| Transformations | [`cast`](docs/functions/cast.mdx), [`extract`](docs/modeling/fields.mdx), [`summarize`](docs/functions/summarize.mdx), [`rank`](docs/functions/rank.mdx), [`redact`](docs/functions/redact.mdx) |
| Prompts and tools | [`prompt`](docs/functions/prompt.mdx) and [tools](docs/functions/tools.mdx) |
| Synthetic data | [`sample`](docs/functions/sample.mdx), [`generate`](docs/functions/generate.mdx) |
| Specialized operations | [`embed`](docs/modeling/embeddings.mdx), [`parse`](docs/functions/parse.mdx), [`locate`](docs/functions/locate.mdx), [`estimate`](docs/functions/estimate.mdx), [`forecast`](docs/functions/forecast.mdx), [`segment`](docs/functions/segment.mdx), [`track`](docs/functions/track.mdx) |

Import common operations directly, as in `from dagster_ai import classify, extract, rank`. The full set lives in `dagster_ai.ops`. For example, `from dagster_ai.ops import estimate` gives you the operation that predicts percentiles with Cloudflare Clairic. Each specialized operation needs a compatible model. `AI()` selects an embedding model automatically with `OPENAI_API_KEY`. Configure the other specialized models explicitly. They use the same methods on clients and asset factories (`ai.estimate`, `AI.asset.estimate`), and the same `.map()` semantics.

A change in instructions or model can often use the same operation. Use `cast` for one predicted price and `estimate` when your next step needs a median and the 10th and 90th percentiles. The [document search recipe](docs/functions/retrieval.mdx) shows how to combine `embed` with the local Python helpers `chunk`, `retrieve` and `pack`.

The [operation guide](docs/functions/overview.mdx) compares return types and model requirements. For runnable examples, try [adding columns to a pandas DataFrame](docs/recipes/dataframes.mdx), [generating a test set](example/synthetic_tickets.py), [writing a typed incident brief](example/incident_brief.py), or [tracking customer follow-ups](docs/start/demo.mdx).

## Configure models

The [AI resource](docs/dagster/assets.mdx#resources) accepts [Pydantic AI model IDs](docs/providers/generation.mdx) and [provider integrations](docs/providers/specialists.mdx). Set `models` in priority order and override individual operations with `operation_models`. You can also choose a model for each role.

- `llm` writes summaries and extracts open-ended fields.
- `decision_model` handles Booleans, categories, labels, and scores. It supports [decision models](docs/providers/generation.mdx#decision-models) and [custom classifiers](docs/providers/custom.mdx).
- `embedding_model` creates vectors for documents and queries.

A model override can apply to one call or [one field](docs/modeling/routing.mdx). [Cross-provider fallback](docs/operations/failures.mdx#retries-and-fallback) is opt-in. Configuring any model on `AI` replaces that client’s [default models](docs/operations/configuration.mdx#default-models). Use `allowed_models` to restrict which IDs the client can use. Set `allow_external=False` to block provider requests.

## Documentation and development

Dagster AI is the successor to [Marvin](https://github.com/PrefectHQ/marvin/blob/2.3.7/README.md#tools), which introduced a small vocabulary of typed Python functions for AI tasks.

The [operation directory](docs/functions/overview.mdx) lists return types and available Components. The guides cover [batch labeling](docs/start/extraction.mdx), [privacy](docs/operations/privacy.mdx) and [troubleshooting](docs/reference/troubleshooting.mdx).

Editors and coding agents can search the [operation index](docs/capabilities.json) and validate Component settings through an [optional local MCP server](docs/reference/discovery.mdx).

<details>
<summary>Preview the Mintlify docs</summary>

From the repository root with Node 22 or 24 and npm, run the following commands.

```bash
npm ci
npm run docs:check
npm run docs
```

Keep the preview running while you read. Open the URL Mintlify prints, usually [localhost:3188](http://localhost:3188/welcome). If another checkout already uses that port, the printed URL identifies the new preview.

</details>

<details>
<summary>Run the tests and build the package</summary>

The [offline tests](docs/dagster/testing.mdx) run the README and documentation examples, verify model routing, and check that an agent can read approved data in a fresh process. They require no provider credentials.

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
