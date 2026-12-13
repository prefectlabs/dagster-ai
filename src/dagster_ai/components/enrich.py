from typing import Annotated

import dagster as dg

from ..types import ConfigurationError
from .base import ComponentScaffolder, UpstreamAsset, control
from .typed import record_type


@dg.scaffold_with(ComponentScaffolder)
class EnrichComponent(UpstreamAsset):
    """Extend a batch of typed records while preserving every original field."""

    example = dict(
        asset_key="assigned_promises",
        upstream_asset_key="promises",
        output_type="AssignedCommitment",
    )
    output_type: Annotated[str, control("Extended record schema")]
    instructions: Annotated[str, control("Instructions for new fields", multiline=True)] = ""
    model_id: Annotated[str, control("Language model override", advanced=True)] = ""
    decision_model: Annotated[str, control("Decision model override", advanced=True)] = ""

    def bind(self, context):
        output = record_type(context, self.output_type)

        def compute(ctx, ai, records):
            if not isinstance(records, (list, tuple)):
                raise ConfigurationError("Expected a batch of typed records")
            rows = ai.enrich(
                records,
                output,
                instructions=self.instructions,
                model=self.model_id or None,
                decision_model=self.decision_model or None,
            )
            ctx.add_output_metadata({"dagster/row_count": len(rows)})
            return rows

        return compute
