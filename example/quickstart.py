import dagster as dg

from dagster_context import label


@dg.asset
def tickets():
    return [
        "Where can I see my billing history?",
        "Does pricing include a security review?",
    ]


@dg.asset
def ticket_topics(tickets):
    return label(
        tickets,
        labels=["billing", "pricing", "security"],
        decision_model="fixture:decisions-v1",
    )


if __name__ == "__main__":
    result = dg.materialize_to_memory([tickets, ticket_topics])
    print(result.output_for_node("ticket_topics"))
