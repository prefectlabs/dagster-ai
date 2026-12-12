# A home for Marvin’s verbs in Dagster

*Private proposal for the Dagster team*

A customer asks about a migration. On the call, someone says, “Maybe Liv could put together a migration plan?” An agent searching for migration should find that passage. An agent sending reminders should leave Liv alone. She never agreed.

We can prepare both answers from the same transcript. One asset holds passages for search. Another holds commitments with evidence of acceptance. A third incorporates later messages so a completed task drops out of the queue. The agent can read the approved result and request a refresh when the data changes.

![The customer pipeline in Dagster](docs/images/lineage.png)

## What we learned at Prefect

In Marvin, we kept coming back to a handful of operations. Their names told you what kind of answer to expect. The [move toward functions](https://github.com/PrefectHQ/marvin/pull/726) made those operations directly callable. The [tutorial](https://github.com/PrefectHQ/marvin/blob/65731e6f0194e277e31795f9cc815923203caac4/docs/welcome/tutorial.md) taught them with one input and a result you could inspect.

That work has a natural home in a pipeline. A data engineer needs to know whether a transformation can multiply rows, whether an answer can be absent and whether a returned ID actually exists. Each verb makes a different promise.

- `cast` interprets one input as one value. `extract` finds every supported occurrence. Keeping [groups by source](https://github.com/PrefectHQ/marvin/pull/845) preserves documents with zero findings.
- `classify` selects one of the [original objects](https://github.com/PrefectHQ/marvin/pull/907). A queue can come straight from yesterday’s directory table. `label` returns any subset, including an empty one.
- `decide` answers yes or no. `score` places a record on an ordered scale. Low confidence can send a case to review. An unknown answer stays unknown.
- `enrich` adds columns without changing the input rows. `summarize` writes previews. `embed` adds vectors for search.

## Where Dagster comes in

The first thing to show is an ordinary asset. The upstream table contains tickets. The downstream table needs all applicable topics for each ticket.

```python
import dagster as dg
from dagster_context import AI


@dg.asset
def ticket_topics(tickets, ai: AI):
    return ai.label(tickets, ["billing", "pricing", "security"])
```

Dagster already [captures OpenAI usage](https://github.com/dagster-io/dagster/blob/master/python_modules/libraries/dagster-openai/dagster_openai/resources.py) and supports custom assets and checks. The proposal is a shared contract for what the model does to data. It should work with the same Python types, field rules, evidence and usage counters across providers.

Dagster continues to own materialization, partitions, persistence, scheduling, checks and history. Pydantic AI resolves provider IDs. The independent library owns the typed transformations and reports their work. The prototype requires no changes to Dagster core. It leaves agents, speech interfaces and function decorators outside the package.

## What to show live

1. **Start with the two tickets.** Show the topic asset and its Events tab. Two calls answer six membership questions. The DuckDB table adds a vector column. A search for “past invoices” returns “Where can I see my billing history?”
2. **Show a wrong answer.** In the customer demo a deliberately faulty classifier says Liv agreed. A native check catches the mismatch and blocks publication. Fixing the classifier repeats three decisions with zero new generations. A later email refresh runs two status decisions. The approved queue now has one item.
3. **Open the usage event.** An offline Pydantic AI test run calls the same operation twice. Dagster shows one model call, one hit and 66 simulated tokens. A missing price stays unknown. The private trace lives separately from the asset event.

## What I’d ask the team to try

Pilot the package on one existing document pipeline. Have a second engineer add a field, change its model and explain a failed run from Dagster. Measure time to the second asset, incorrect automatic decisions, review volume, calls avoided and cost per accepted row. Compare with the existing implementation using reviewed examples and a pinned model.

The local demo proves the execution path using synthetic data. It cannot establish production accuracy, calibration, latency or savings. Start with an optional integration. Consider core changes only when a concrete workflow needs them.
