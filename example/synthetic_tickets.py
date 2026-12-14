"""Try a ticket router with two synthetic questions and inspect the model calls."""

import dagster as dg

from dagster_ai import AI


@dg.asset(kinds={"AI", "generate"})
def sample_tickets(ai: AI) -> list[str]:
    """Create a reusable set of synthetic support questions."""
    return ai.generate(n=2, instructions="Support questions")


@dg.asset(kinds={"AI", "classify"})
def assigned_teams(sample_tickets: list[str], ai: AI) -> list[str]:
    """Route each question to one team."""
    return ai.classify.map(sample_tickets, ["billing", "security", "other"])


assets = [sample_tickets, assigned_teams]
resources = {"ai": AI(llm="fixture:examples-v1", decision_model="fixture:decisions-v1")}
defs = dg.Definitions(assets=assets, resources=resources)


if __name__ == "__main__":
    run = dg.materialize_to_memory(assets, resources=resources)
    for team, ticket in zip(
        run.output_for_node("assigned_teams"), run.output_for_node("sample_tickets"), strict=True
    ):
        print(team, "→", ticket)
    for asset in assets:
        event = run.asset_materializations_for_node(asset.key.to_user_string())[0]
        data = event.metadata
        print(data["ai/operations"].value, "calls", data["ai/model_calls"].value)
