from typing import Annotated

import dagster as dg
from pydantic import field_validator

from .base import ComponentScaffolder, control
from .typed import TypedColumn, column_value


@dg.scaffold_with(ComponentScaffolder)
class PromptComponent(TypedColumn):
    """Run a fixed instruction once per row with the text as separate context."""

    example = dict(
        asset_key="incident_notices",
        upstream_asset_key="incidents",
        input_column="report",
        prompt="Write an email subject for the incident.",
        output_column="subject",
    )
    prompt: Annotated[str, control("Instruction", multiline=True)]
    output_column: Annotated[str, control("Result column")] = "response"

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value):
        if not value.strip():
            raise ValueError("Enter an instruction")
        return value

    def evaluate(self, context, ai, texts, *, target):
        # Check the whole column against the input size and privacy policies first.
        sources, _ = ai._sources(texts)
        return [
            (column_value(ai.prompt(self.prompt, result_type=target, context=s, **self.models())),)
            for s in sources
        ]
