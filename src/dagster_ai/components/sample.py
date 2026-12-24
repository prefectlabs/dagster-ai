from typing import Annotated

import dagster as dg
from pydantic import field_validator

from .base import AIAsset, ComponentScaffolder, control
from .typed import result_type


@dg.scaffold_with(ComponentScaffolder)
class SampleComponent(AIAsset):
    """Create synthetic examples."""

    example = dict(
        asset_key="sample_questions",
        instructions="Write three customer support questions.",
        vary_by="topic and urgency",
        n=3,
    )
    instructions: Annotated[str, control("Describe the examples", multiline=True)]
    vary_by: Annotated[str, control("How the examples should differ")] = ""
    n: Annotated[int, control("Number of examples")] = 1
    result_type: Annotated[str, control("Item type or schema name")] = "str"
    model_id: Annotated[str, control("Language model override", advanced=True)] = ""
    decision_model: Annotated[str, control("Decision model override", advanced=True)] = ""

    @field_validator("n")
    @classmethod
    def positive_count(cls, value):
        if value < 1:
            raise ValueError("Sample at least one example")
        return value

    @field_validator("instructions")
    @classmethod
    def require_instructions(cls, value):
        if not value.strip():
            raise ValueError("Describe the examples")
        return value

    def build_defs(self, context: dg.ComponentLoadContext) -> dg.Definitions:
        target = result_type(context, self.result_type)

        @dg.asset(**self.asset_options(context))
        def sampled(context):
            items = self.resource(context).sample(
                target,
                n=self.n,
                instructions=self.instructions,
                vary_by=self.vary_by or None,
                model=self.model_id or None,
                decision_model=self.decision_model or None,
            )
            context.add_output_metadata({"dagster/row_count": len(items), "ai/synthetic": True})
            return items

        return dg.Definitions(assets=[sampled])
