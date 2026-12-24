from typing import Annotated

import dagster as dg

from .base import ColumnAsset, ComponentScaffolder, control


@dg.scaffold_with(ComponentScaffolder)
class SummarizeComponent(ColumnAsset):
    """Write one summary per row."""

    example = dict(
        asset_key="incident_summaries",
        upstream_asset_key="incidents",
        input_column="report",
        instructions="Write one sentence for the status page.",
    )
    output_column: Annotated[str, control("Summary column")] = "summary"
    instructions: Annotated[str, control("Audience and format", multiline=True)] = ""
    model_id: Annotated[str, control("Language model override", advanced=True)] = ""

    def evaluate(self, context, ai, texts):
        summaries = ai.summarize.map(
            texts, instructions=self.instructions, model=self.model_id or None
        ).outputs()
        return [(s,) for s in summaries]
