from typing import Annotated

import dagster as dg

from ..types import InvalidResponse
from .base import ColumnAsset, ComponentScaffolder, control


@dg.scaffold_with(ComponentScaffolder)
class EmbedComponent(ColumnAsset):
    """Add a vector column for similarity search."""

    example = dict(
        asset_key="searchable_tickets",
        upstream_asset_key="tickets",
        input_column="question",
        space_column="space",
    )
    output_column: Annotated[str, control("Embedding column")] = "embedding"
    space_column: Annotated[str, control("Vector space column", advanced=True)] = ""
    model_id: Annotated[str, control("Embedding model override", advanced=True)] = ""

    def output_names(self):
        return [self.output_column] + ([self.space_column] if self.space_column else [])

    def evaluate(self, context, ai, texts):
        vectors = ai.embed.map(texts, model=self.model_id or None).outputs()
        if vectors:
            spaces = {(v.space, v.dimensions) for v in vectors}
            if len(spaces) != 1:
                raise InvalidResponse("Incompatible embedding spaces in one column")
            space, dimensions = spaces.pop()
            context.add_output_metadata({"ai/vector_space": space, "ai/dimensions": dimensions})
        return [(v.values, v.space) if self.space_column else (v.values,) for v in vectors]
