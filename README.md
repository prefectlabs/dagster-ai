# Dagster AI

A standard library of small AI operations for data pipelines.

Dagster AI is a standalone Python library of typed, composable LLM operations for applications and data pipelines. Each operation lets you describe the result you want while Dagster AI handles the prompt, calls the model and checks the response. It has a [first-class integration with Dagster](docs/dagster/assets.mdx) for orchestrating AI pipelines.

![Dagster AI turns "I 💖 data" into positive sentiment, the labels tech and enthusiasm, and an embedding vector.](docs/images/operations.svg)

A return type tells you what you can count on from a model call, even when you can’t predict the exact answer. [`sentiment`](docs/functions/sentiment.mdx) returns `"negative"`, `"neutral"` or `"positive"` by default, and [`extract`](docs/modeling/fields.mdx) returns a list of every match for your instructions, even when the list is empty. Because operations are typed and provider-agnostic, you can reason about downstream code and switch to another compatible [model or provider](docs/operations/configuration.mdx) while keeping the same return type.

To run this example, follow the [installation guide](docs/start/install.mdx) and set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` so `AI()` can call a default hosted model. Hosted requests may incur charges.

```python
from dagster_ai import AI

ai = AI()

sentiment = ai.sentiment("Excellent service!")
# "positive"

emails = ai.extract("To: sam@example.com", instructions="Email addresses")
# ["sam@example.com"]
```

## Composable operations

Because every operation returns an ordinary Python value, one call can feed several others or flow straight into application logic and data tables. In this support ticket flow, [`redact`](docs/functions/redact.mdx) removes a sender’s email address once. [`classify`](docs/functions/classify.mdx), [`extract`](docs/modeling/fields.mdx) and [`summarize`](docs/functions/summarize.mdx) read that same redacted message to choose a team, find order numbers and write a short summary that Python combines into one support ticket.

![Redact masks the email address once. Classify, extract and summarize read the redacted message to supply the team, order numbers and summary for a combined support ticket.](docs/images/overview.svg)

Other core operations include [`cast`](docs/functions/cast.mdx) to convert an input into a Python type you specify, [`label`](docs/functions/label.mdx) to tag every matching topic and [`embed`](docs/modeling/embeddings.mdx) to turn text into a vector for similarity search. Browse the full set of [available operations](#choose-an-ai-operation).

## Built-in batch support

Every operation has a [`.map()` method](docs/modeling/collections.mdx). For a batch of messages, `ai.extract.map(messages, instructions="Email addresses")` returns one list of addresses per message, in order. A message with no addresses keeps its place with an empty list.

## Native Dagster support

Use any AI operation inside a [Dagster asset](docs/dagster/assets.mdx#use-ai-in-an-asset) and get [LLM observability](docs/dagster/metadata.mdx) as part of your pipeline. Each materialization shows which models ran, how long the operations took and how many tokens the models reported.

You can also turn any operation into a Dagster asset with the [`AI.asset` shortcut](docs/dagster/assets.mdx#the-asset-shortcut). In the [welcome pipeline](docs/welcome.mdx#running-a-pipeline-in-dagster), `AI.asset.redact(email, name="redact")` defines an asset that masks the address. Three downstream assets use the cleaned email to choose a team, extract order numbers and summarize the issue. A final Python asset assembles the support ticket.

![Dagster shows email feeding redact. The team, orders and summary assets feed support_ticket.](docs/images/email-lineage.png)

### Build a pipeline in Python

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

The [Label and Embed Components](docs/recipes/component-search.mdx) apply the same operations to a table. Both read its `question` column. Label adds a `topics` column, and Embed adds the vector and its vector space ID. The [Component catalog](COMPONENTS.md) includes the YAML definitions and Dagster+ editor settings.

## Run the full pipeline locally

From the repository root, use Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/) to run the [support ticket pipeline](example/ticket_search.py). Set `OPENAI_API_KEY` for the embedding model. The pipeline redacts the synthetic tickets locally before sending them to OpenAI.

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

Select `ticket_embeddings` and click **Materialize** to run just that asset again. Open [Events](http://127.0.0.1:3138/assets/ticket_embeddings?view=events) and look for **two cache hits and zero model calls**. The example sets `cache_path` to `example/.state-tickets/embeddings.sqlite`, so the asset can read both vectors from the first run. Dagster AI automatically records [model calls, token usage, elapsed time, and cache hits](docs/dagster/metadata.mdx) on each AI asset.

## Choose an AI operation

Every operation works in a notebook or Python asset. The [Component catalog](COMPONENTS.md) lists the subset available in YAML. Choose one by the result you need. For example, `classify` picks a single value from your choices. `label` can return any subset of them, including an empty list.

| Family | Operations |
| --- | --- |
| Decisions | [`classify`](docs/functions/classify.mdx), [`decide`](docs/functions/decide.mdx), [`label`](docs/functions/label.mdx), [`score`](docs/functions/score.mdx), [`sentiment`](docs/functions/sentiment.mdx) |
| Transformations | [`cast`](docs/functions/cast.mdx), [`extract`](docs/modeling/fields.mdx), [`summarize`](docs/functions/summarize.mdx), [`rank`](docs/functions/rank.mdx), [`redact`](docs/functions/redact.mdx) |
| Prompts and generation | [`prompt`](docs/functions/prompt.mdx), [`generate`](docs/functions/generate.mdx) |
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

Start with the [two-asset quickstart](docs/start/extraction.mdx), [privacy guide](docs/operations/privacy.mdx), or [troubleshooting guide](docs/reference/troubleshooting.mdx).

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
