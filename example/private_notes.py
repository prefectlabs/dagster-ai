"""Run the local two-pass redaction example on a synthetic support note."""

import json
import os
from pathlib import Path

import dagster as dg

from dagster_context import AI


@dg.asset
def support_notes(ai: AI) -> str:
    """Keep the customer's request and deadline for the support assistant."""
    note = (
        "Pat Lee needs an invoice. pat@example.com\n"
        "We negotiated a 20% discount.\n"
        "Send it by Friday."
    )
    return ai.redact(
        note,
        detector="fixture:pii-v1",
        question="Does this line disclose a negotiated discount?",
    )


def run():
    root = Path(os.environ.get("TICKET_HOME", Path(__file__).parent / ".state-tickets"))
    ai = AI(
        decision_model="fixture:discounts-v1",
        require_redaction=True,
        cache_path=str(root / "redaction.sqlite"),
    )
    with (
        dg.DagsterInstance.get()
        if os.getenv("DAGSTER_HOME")
        else dg.DagsterInstance.ephemeral() as instance
    ):
        result = dg.materialize([support_notes], resources={"ai": ai}, instance=instance)
        event = result.asset_materializations_for_node("support_notes")[0]
        return {
            "run": result.run_id,
            "note": result.output_for_node("support_notes"),
            "metadata": {k: v.value for k, v in event.metadata.items() if k.startswith("ai/")},
        }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
