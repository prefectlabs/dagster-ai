import dagster as dg

from dagster_context import AI, redact


@dg.asset
def tickets():
    inbox = [
        "Where can I see my billing history? pat@example.com",
        "Does pricing include a security review? 202-555-0148",
    ]
    return redact(inbox)


@dg.asset
def ticket_topics(tickets):
    ai = AI(
        decision_model="fixture:decisions-v1",
        require_redaction=True,
    )
    return ai.label(tickets, ["billing", "pricing", "security"])


if __name__ == "__main__":
    from collections import Counter

    result = dg.materialize_to_memory([tickets, ticket_topics])
    for ticket in result.output_for_node("tickets"):
        print(ticket)
    topics = result.output_for_node("ticket_topics")
    counts = Counter(topic for labels in topics for topic in labels)
    print(dict(counts))
