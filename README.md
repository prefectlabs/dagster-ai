# Dagster AI

A standard library of small AI operations for data pipelines.

Dagster AI is a standalone Python library for building applications and data pipelines with LLMs. It packages common AI tasks as small, typed operations that work across compatible models and providers. Its [first-class integration with Dagster](https://dagster-ai.mintlify.site/dagster/assets) lets each operation run as an asset alongside the rest of the pipeline.

![Dagster AI turns "Show me the data!" into positive sentiment, the labels data and movies, and an embedding vector.](https://raw.githubusercontent.com/prefectlabs/dagster-ai/main/docs/images/operations.gif)

The full documentation is at [dagster-ai.mintlify.site](https://dagster-ai.mintlify.site).

## Installation

Dagster AI requires Python 3.11 or later.

```bash
uv add dagster-ai
```

Set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` and `AI()` chooses a default model for you. Hosted model calls may incur charges.

## Composable operations

Each operation returns a typed Python result that you can pass to the next one. Here, a support email becomes a ticket with an assigned team, a list of order numbers, and a short summary. `redact` masks the sender’s address locally, so the model never sees it.

![A redacted email feeds classify, summarize, and extract. Their results form a ticket for Billing with the summary “Duplicate charge” and order number 4821.](https://raw.githubusercontent.com/prefectlabs/dagster-ai/main/docs/images/overview.gif)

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

Every operation also has a `.map()` method for batches. `ai.classify.map(emails, teams)` chooses a team for each email and keeps the results in order.

## Agents and research

Some steps need information that isn’t in the input. With `ai.prompt`, an agent can use tools to find it, deciding what to do next from what it has learned so far. You describe the result you need, and the agent’s work still comes back as one typed value.

This agent finds the official Dagster blog, checks publication dates, and returns a `Post` for each article.

```python
from datetime import date

from pydantic import BaseModel, HttpUrl
from dagster_ai import AI
from dagster_ai.tools import WEB


class Post(BaseModel):
    title: str
    url: HttpUrl
    published: date


ai = AI()

posts = ai.prompt(
    "Find the five most recent posts on the official Dagster blog.",
    list[Post],
    tools=WEB,
)
```

`WEB` provides search and page fetching. Your own Python functions work as tools too, so an agent can look up an order or query an internal service. The [prompt guide](https://dagster-ai.mintlify.site/functions/prompt) covers both.

## Native Dagster support

`AI.asset` turns any operation into a Dagster asset. This is the same support ticket as a pipeline:

```python
import dagster as dg
from dagster_ai import AI


@dg.asset
def email() -> str:
    return "I was charged twice for order #4821. Reach me at sam@example.com"


redact = AI.asset.redact(email, name="redact")
team = AI.asset.classify(redact, ["Billing", "Shipping", "Other"], name="team")
orders = AI.asset.extract(redact, int, instructions="Order numbers", name="orders")
summary = AI.asset.summarize(redact, instructions="Use a short issue title", name="summary")


@dg.asset
def support_ticket(team, orders, summary):
    return {"team": team, "orders": orders, "summary": summary}


defs = dg.Definitions(
    assets=[email, redact, team, orders, summary, support_ticket],
    resources={"ai": AI()},
)
```

![Dagster shows email feeding redact. The team, orders, and summary assets feed support_ticket.](https://raw.githubusercontent.com/prefectlabs/dagster-ai/main/docs/images/email-lineage.png)

Dagster stores each output, so you can change the summary instructions and rerun only the summary and the ticket. Each AI asset records its model calls, elapsed time, and available token counts.

You can also call the `AI` resource inside your own [Python assets](https://dagster-ai.mintlify.site/dagster/assets), or configure any operation in YAML with [Dagster Components](https://dagster-ai.mintlify.site/dagster/catalog).

## Operations

Choose an operation by the result you need. `classify` picks one of your choices, for example, while `label` returns every choice that applies.

| Family | Operations |
| --- | --- |
| Prompt | [`prompt`](https://dagster-ai.mintlify.site/functions/prompt) |
| Decisions | [`classify`](https://dagster-ai.mintlify.site/functions/classify), [`decide`](https://dagster-ai.mintlify.site/functions/decide), [`label`](https://dagster-ai.mintlify.site/functions/label), [`match`](https://dagster-ai.mintlify.site/functions/match), [`score`](https://dagster-ai.mintlify.site/functions/score), [`sentiment`](https://dagster-ai.mintlify.site/functions/sentiment) |
| Transformations | [`cast`](https://dagster-ai.mintlify.site/functions/cast), [`extract`](https://dagster-ai.mintlify.site/modeling/fields), [`sample`](https://dagster-ai.mintlify.site/functions/sample), [`summarize`](https://dagster-ai.mintlify.site/functions/summarize), [`rank`](https://dagster-ai.mintlify.site/functions/rank), [`redact`](https://dagster-ai.mintlify.site/functions/redact) |
| Specialized operations | [`embed`](https://dagster-ai.mintlify.site/modeling/embeddings), [`parse`](https://dagster-ai.mintlify.site/functions/parse), [`locate`](https://dagster-ai.mintlify.site/functions/locate), [`estimate`](https://dagster-ai.mintlify.site/functions/estimate), [`forecast`](https://dagster-ai.mintlify.site/functions/forecast), [`segment`](https://dagster-ai.mintlify.site/functions/segment), [`track`](https://dagster-ai.mintlify.site/functions/track) |

Common operations can be imported directly, as in `from dagster_ai import classify`. The full set is in `dagster_ai.ops`. Most operations use a general-purpose LLM, and the specialized ones need a compatible model. The [operation guide](https://dagster-ai.mintlify.site/functions/overview) compares their return types and model requirements.

You can [configure models and providers](https://dagster-ai.mintlify.site/operations/configuration) once for a whole pipeline, or override them for a single operation.

## Learn more

- [Build your first pipeline](https://dagster-ai.mintlify.site/start/pipeline) in Python and Dagster.
- [Browse the recipes](https://dagster-ai.mintlify.site/recipes) for DataFrames, document search, and human review.
- [Connect a coding agent](https://dagster-ai.mintlify.site/reference/discovery) to the [operation index](https://github.com/prefectlabs/dagster-ai/blob/main/docs/capabilities.json), a JSON file with every signature and return type.

Dagster AI is the successor to [Marvin](https://github.com/PrefectHQ/marvin/blob/2.3.7/README.md#tools), which introduced a small vocabulary of typed Python functions for AI tasks.

## Development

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

The [offline tests](https://dagster-ai.mintlify.site/dagster/testing) run the README and documentation examples, verify model routing, and check that an agent can read approved data in a fresh process. They require no provider credentials.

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

The replay runs 120 synthetic cases twice. One pipeline receives a list of candidate tasks. The other extracts that list from transcripts.

</details>
