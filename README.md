# Dagster Context

Describe the information you want. Keep it current as Dagster assets.

This private Python library turns unstructured text and existing candidates into typed records. A generator can discover tasks. A decision model must answer every inferred Boolean, single choice and set of labels. Python verifies the evidence. Dagster handles partitions, storage, history and native checks.

```python
from dagster_context import AI

ai = AI(decision_model="fixture:decisions-v1")
turn = "Priya: I’ll send Acme the security packet by Friday."
assert ai.decide(turn, question="Did Priya commit?") is True
assert ai.classify(turn, choices=["promise", "request", "other"]) == "promise"
assert ai.label(turn, labels=["security", "pricing", "deadline"]) == ["security", "deadline"]
```

The default has no bound provider. All demo routes are deterministic, synthetic fixtures. No inference credentials, Checkmate checkout, Dagster fork or hosted service are needed. Do not use fixture predictions to contact anyone.

## First run

Use uv and a POSIX shell. Install dependencies once, then run the demo offline. Skip reset and seed to inspect an already populated checkout.

```bash
cd example
uv sync --locked
source env.sh
uv run dg check defs
uv run --offline --frozen python -m customer_intelligence.demo reset
uv run --offline --frozen python -m customer_intelligence.demo seed
uv run dg dev --host 127.0.0.1 --port 3137
```

Open [reminder events](http://127.0.0.1:3137/assets/reminder_queue?view=events). Priya owes Acme the security packet by Friday. The deliberately failed acceptance check remains visible in [history](http://127.0.0.1:3137/assets/follow_ups?view=checks). The [walkthrough](docs/start/demo.mdx) explains all eleven runs. Reset archives the existing demo state beside it. Stop the server before resetting. Repeated seed runs require a reset. A plain build can use a warm cache.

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

The 30 Mintlify pages live in [docs](docs/docs.json). Use Node 22 or 24 and npm from the repository root.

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

- [Planner](src/dagster_context/plan.py), [execution](src/dagster_context/runtime.py), [adapters](src/dagster_context/adapters.py) and [public types](src/dagster_context/types.py).
- [Models](example/src/customer_intelligence/models.py), [assets and checks](example/src/customer_intelligence/pipeline.py), [DuckDB I/O](example/src/customer_intelligence/storage.py) and [agent tools](example/src/customer_intelligence/agent.py).
- [YAML instance](example/src/customer_intelligence/defs/extraction/defs.yaml) and [alternate location](example/src/customer_intelligence/component_location.py). Run it with `uv run python -m customer_intelligence.demo component` from the initialized example.
- [Costs](docs/operations/costs.mdx), [privacy](docs/operations/privacy.mdx), [failures](docs/operations/failures.mdx) and [troubleshooting](docs/reference/troubleshooting.mdx).

Private development only. The local stores, recordings and generated reports are ignored by Git.
