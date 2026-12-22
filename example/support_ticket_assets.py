"""Save each operation's result so later runs can use it independently."""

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
def support_ticket(context, team, orders, summary):
    ticket = {"team": team, "orders": orders, "summary": summary}
    # The example uses a synthetic email so we can show the ticket in Events.
    context.add_output_metadata({"Ticket": dg.MetadataValue.json(ticket)})
    return ticket


defs = dg.Definitions(
    assets=[email, redact, team, orders, summary, support_ticket],
    resources={"ai": AI()},
)
