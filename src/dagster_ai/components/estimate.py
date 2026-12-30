import math
from typing import Annotated

import dagster as dg
from pydantic import AfterValidator, field_validator

from .base import ColumnAsset, ComponentScaffolder, control, require_text


@dg.scaffold_with(ComponentScaffolder)
class EstimateComponent(ColumnAsset):
    """Predict a number and a range of likely values per row."""

    example = dict(
        asset_key="payment_estimates",
        upstream_asset_key="invoices",
        input_column="terms",
        question="Days until payment",
        bounds=[0.0, 120.0],
    )
    question: Annotated[str, AfterValidator(require_text), control("Quantity and unit to predict")]
    bounds: Annotated[list[float], control("Lowest and highest possible values")]
    output_column: Annotated[str, control("Median column")] = "median"
    low_column: Annotated[str, control("10th percentile column")] = "p10"
    high_column: Annotated[str, control("90th percentile column")] = "p90"
    model_id: Annotated[str, control("Quantile model override", advanced=True)] = ""

    @field_validator("bounds")
    @classmethod
    def validate_bounds(cls, value):
        if len(value) != 2 or not all(map(math.isfinite, value)) or value[0] >= value[1]:
            raise ValueError("Enter two finite numbers in increasing order")
        return value

    def output_names(self):
        return [self.output_column, *filter(None, [self.low_column, self.high_column])]

    def evaluate(self, context, ai, texts):
        estimates = ai.estimate.map(
            texts, self.question, bounds=self.bounds, model=self.model_id or None
        ).outputs()
        return [
            (
                e.median,
                *([e.p10] if self.low_column else []),
                *([e.p90] if self.high_column else []),
            )
            for e in estimates
        ]
