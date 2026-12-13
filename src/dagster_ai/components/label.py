from typing import Annotated

import dagster as dg
from pydantic import model_validator

from ..plan import vocabulary
from .base import ComponentScaffolder, control
from .decisions import DecisionColumn


@dg.scaffold_with(ComponentScaffolder)
class LabelComponent(DecisionColumn):
    """Tag each row with every matching label in the supplied order."""

    example = dict(
        asset_key="ticket_topics",
        upstream_asset_key="tickets",
        input_column="question",
        labels=["billing", "pricing", "security"],
        output_column="topics",
    )
    labels: Annotated[list[str], control("Possible labels")]
    output_column: Annotated[str, control("Labels column")] = "labels"
    threshold: Annotated[float | None, control("Membership threshold", advanced=True)] = None

    @model_validator(mode="after")
    def validate_labels(self):
        vocabulary(self.labels)
        return self

    def evaluate(self, context, ai, texts):
        matches = ai.label(texts, self.labels, threshold=self.threshold, **self.options())
        return [(labels,) for labels in matches]
