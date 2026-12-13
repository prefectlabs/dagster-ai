from typing import Annotated

import dagster as dg

from .base import ComponentScaffolder, control
from .typed import TypedColumn, column_value


@dg.scaffold_with(ComponentScaffolder)
class CastComponent(TypedColumn):
    """Convert each text into one typed value, such as a number or a list."""

    example = dict(
        asset_key="survey_amounts",
        upstream_asset_key="survey",
        input_column="response",
        output_column="amount",
        result_type="float",
    )
    instructions: Annotated[str, control("Conversion rules", multiline=True)] = ""
    output_column: Annotated[str, control("Result column")] = "value"

    def evaluate(self, context, ai, texts, *, target):
        values = ai.cast(texts, target, instructions=self.instructions, **self.models())
        return [(column_value(v),) for v in values]
