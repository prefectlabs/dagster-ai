"""A local token-accounting probe. Pydantic AI TestModel emits synthetic usage."""

import os

import dagster as dg
from pydantic_ai import models

from dagster_context import AI


@dg.asset
def ticket_summaries(ai: AI):
    """Measure an initial summary and immediate cache hit with offline test data."""
    ticket = "Does pricing include a security review?"
    summary = ai.summarize(ticket)
    cached = ai.summarize(ticket)
    assert cached == summary
    return summary


def probe():
    # Pydantic AI's built-in test model estimates tokens and emits placeholder output.
    ai = AI(llm="test", allow_external=True, allowed_models=["test"])
    with (
        models.override_allow_model_requests(False),
        dg.DagsterInstance.get()
        if os.getenv("DAGSTER_HOME")
        else dg.DagsterInstance.ephemeral() as instance,
    ):
        run = dg.materialize([ticket_summaries], resources={"ai": ai}, instance=instance)
        event = run.asset_materializations_for_node("ticket_summaries")[0]
        return {
            "run": run.run_id,
            **{k: v.value for k, v in event.metadata.items() if k.startswith("ai/")},
        }


if __name__ == "__main__":
    import json

    print(json.dumps(probe(), indent=2))
