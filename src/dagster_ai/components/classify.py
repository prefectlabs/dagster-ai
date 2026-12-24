from typing import Annotated

import dagster as dg
from pydantic import model_validator

from ..types import vocabulary
from .base import ComponentScaffolder, control
from .decisions import ConfidenceColumn


@dg.scaffold_with(ComponentScaffolder)
class ClassifyComponent(ConfidenceColumn):
    """Choose one category per row."""

    example = dict(
        asset_key="assigned_tickets",
        upstream_asset_key="tickets",
        input_column="question",
        choices=["billing", "security", "other"],
        output_column="team",
        min_confidence=0.8,
        confidence_column="confidence",
        nullable=True,
    )
    choices: Annotated[list[str], control("Categories")]
    output_column: Annotated[str, control("Category column")] = "category"

    @model_validator(mode="after")
    def validate_choices(self):
        vocabulary(self.choices)
        return self

    def evaluate(self, context, ai, texts):
        decisions = ai.classify.map(
            texts, self.choices, min_confidence=self.min_confidence, details=True, **self.options()
        ).outputs()
        return self.project_answers(decisions, "confidence")
