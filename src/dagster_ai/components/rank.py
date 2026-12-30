from typing import Annotated

import dagster as dg
from pydantic import model_validator

from ..types import ConfigurationError
from .base import ComponentScaffolder, UpstreamAsset, column_text, control


@dg.scaffold_with(ComponentScaffolder)
class RankComponent(UpstreamAsset):
    """Order rows by relevance to a query or by a priority."""

    example = dict(
        asset_key="incident_queue",
        upstream_asset_key="incidents",
        input_column="report",
        instructions="Put the incident affecting the most customers first.",
    )
    input_column: Annotated[str, control("Text column")]
    query: Annotated[str, control("Search query")] = ""
    instructions: Annotated[str, control("Ordering rule", multiline=True)] = ""
    k: Annotated[int | None, control("Maximum number of rows")] = None
    score_column: Annotated[str, control("Score column", advanced=True)] = ""
    model_id: Annotated[str, control("Ranking model override", advanced=True)] = ""

    @model_validator(mode="after")
    def validate_ranking(self):
        if bool(self.query.strip()) == bool(self.instructions.strip()):
            raise ValueError("Enter either a search query or an ordering rule")
        if self.k is not None and self.k < 1:
            raise ValueError("Keep at least one row")
        if not self.input_column.strip() or (self.score_column and not self.score_column.strip()):
            raise ValueError("Column names must be nonempty")
        if self.score_column == self.input_column:
            raise ValueError("Column names must be distinct")
        return self

    def bind(self, context):
        def compute(ctx, ai, rows):
            values = column_text(rows, self.input_column, ai)
            if self.score_column:
                for index, row in enumerate(rows):
                    if self.score_column in row:
                        raise ConfigurationError(f"Output column already exists at row {index}")
            present = [i for i, text in enumerate(values) if text is not None]
            ranked = ai.rank(
                [values[i] for i in present],
                query=self.query or None,
                instructions=self.instructions or None,
                k=self.k,
                details=True,
                model=self.model_id or None,
            )
            order = [(present[r.index], r.score) for r in ranked]
            order += [(i, None) for i, text in enumerate(values) if text is None]
            result = [
                dict(rows[i]) | ({self.score_column: score} if self.score_column else {})
                for i, score in order[: self.k]
            ]
            ctx.add_output_metadata(
                {"dagster/row_count": len(result), "ai/null_inputs": len(rows) - len(present)}
            )
            return result

        return compute
