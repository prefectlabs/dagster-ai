"""Compare reported token usage on a request and a cache hit."""

import os

import dagster as dg

from dagster_ai import AI


@dg.asset
def ticket_summaries(ai: AI):
    """Measure an initial summary and immediate cache hit with a sample ticket."""
    ticket = "Does pricing include a security review?"
    summary = ai.summarize(ticket)
    cached = ai.summarize(ticket)
    assert cached == summary
    return summary


def probe():
    ai = AI()
    with (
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
