# Dagster AI

![Dagster asset graph for a pipeline that redacts support tickets, labels topics, and creates embeddings for a DuckDB search index](docs/images/ticketgraph.png)

**Extract, classify, and summarize belong in the same vocabulary as filter, join, and aggregate.**

[Marvin](https://github.com/PrefectHQ/marvin) gave common language model tasks a name and a return type. Dagster AI builds on that idea with [twelve AI operations](docs/functions/overview.mdx) you can use in [Python assets](docs/dagster/assets.mdx) or configure as [Dagster Components](docs/dagster/catalog.mdx).

Take a support ticket. Use `classify` to pick one team to answer it, `label` to find every topic it mentions, or `extract` to get a record for each product. You choose the model, decide when to send uncertain answers for review, and track usage on each asset.

## Build a context pipeline

A support agent can search past tickets without processing the whole inbox on every request. Start with a `tickets` asset containing redacted messages. Add one asset for topic labels and another for embeddings.

```python
from dagster_ai import AI


@AI.asset
def ticket_topics(tickets, ai: AI):
    return ai.label(tickets, ["billing", "pricing", "security"])


@AI.asset
def ticket_embeddings(tickets, ai: AI):
    return ai.embed(tickets)
```

- **Filter by topic.** “Does pricing include a security review?” gets both `pricing` and `security`. [`label`](docs/functions/label.mdx) returns every matching topic for each ticket.
- **Search by meaning.** A search for *past invoices* finds “Where can I see my billing history?” even though neither word appears in the ticket. [`embed`](docs/modeling/embeddings.mdx) gives each question a vector you can compare with the search query.

Use [`@AI.asset`](docs/dagster/assets.mdx#show-ai-in-lineage) to define a Dagster asset with the AI badge shown in the graph. Dagster passes both functions the same messages and a shared [`AI` resource](docs/dagster/assets.mdx#resources). Configure the models once. When you add a new topic, rerun `ticket_topics` and reuse the saved embeddings.

## Build the same pipeline with Components

Each operation has a [Dagster Component](COMPONENTS.md). In a project with the Dagster+ editor enabled, choose **Embed**, select the text column and name the output asset. You can also [run the complete catalog locally](docs/dagster/catalog.mdx) from YAML. Both approaches use the same AI resource and record model usage in Dagster.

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

The [AI resource](docs/dagster/assets.mdx#register-the-resource-in-a-project) accepts [Pydantic AI model IDs](docs/providers/generation.mdx). Set only the defaults you need.

- `llm` writes summaries and extracts open-ended fields.
- `decision_model` handles Booleans, categories, labels, and scores. Choose a [decision model](docs/providers/generation.mdx#decision-models) or [connect your own classifier](docs/providers/custom.mdx).
- `embedding_model` creates vectors for documents and queries.

You can override a default for one call or [one field](docs/modeling/routing.mdx). Booleans, classifications, labels, and scores always use a decision model, including nested fields and fallbacks. External requests require [explicit configuration](docs/operations/configuration.mdx).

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
