"""Produce a typed incident brief from a status update and a run-time audience."""

from typing import Literal

import dagster as dg
from pydantic import BaseModel, Field

from dagster_context import AI


class Brief(BaseModel):
    subject: str
    team: Literal["billing", "support"] = Field(description="Who owns the incident?")


@dg.asset
def incident_update():
    return {
        "audience": "support team",
        "message": "Invoice exports are delayed. Billing is on it.",
    }


@dg.asset(kinds={"AI", "prompt"})
def incident_brief(incident_update, ai: AI) -> Brief:
    """Route the incident and write a subject line."""
    audience = incident_update["audience"]
    return ai.prompt(
        f"Write a subject for {audience} and pick a team.",
        result_type=Brief,
        context=incident_update["message"],
    )


assets = [incident_update, incident_brief]
resources = {"ai": AI(llm="fixture:text-v1", decision_model="fixture:decisions-v1")}
defs = dg.Definitions(assets=assets, resources=resources)


if __name__ == "__main__":
    result = dg.materialize_to_memory(assets, resources=resources)
    brief = result.output_for_node("incident_brief")
    metadata = result.asset_materializations_for_node("incident_brief")[0].metadata
    print(brief.model_dump())
    print("Generations", metadata["ai/generation_calls"].value)
    print("Decisions", metadata["ai/decisions"].value)
