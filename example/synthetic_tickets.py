"""Try a ticket router with two synthetic questions and inspect the model calls."""

import dagster as dg

from dagster_ai import AI

sample_tickets = AI.asset.generate(
    n=2,
    instructions="Support questions",
    name="sample_tickets",
    kinds={"generate"},
    description="Create a reusable set of synthetic support questions.",
)
assigned_teams = AI.asset.classify.map(
    sample_tickets,
    ["billing", "security", "other"],
    name="assigned_teams",
    kinds={"classify"},
    description="Route each question to one team.",
)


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
