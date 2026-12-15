from collections import Counter

import dagster as dg

from dagster_ai import AI


@dg.asset(kinds={"python", "redact", "AI"})
def tickets(ai: AI):
    """Remove customer contact details."""
    inbox = [
        "Where can I see my billing history? pat@example.com",
        "Does pricing include a security review? 202-555-0148",
    ]
    return ai.redact.map(inbox)


ticket_topics = AI.asset.label.map(
    tickets,
    ["billing", "pricing", "security"],
    name="ticket_topics",
    kinds={"label"},
    description="Label tickets by topic.",
)


if __name__ == "__main__":
    result = dg.materialize_to_memory(
        [tickets, ticket_topics],
        resources={"ai": AI(decision_model="fixture:decisions-v1", require_redaction=True)},
    )
    for ticket in result.output_for_node("tickets"):
        print(ticket)
    topics = result.output_for_node("ticket_topics")
    counts = Counter(topic for labels in topics for topic in labels)
    print(dict(counts))
