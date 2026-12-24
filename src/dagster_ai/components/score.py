from typing import Annotated

import dagster as dg
from pydantic import model_validator

from ..types import Rubric
from .base import ComponentScaffolder, control
from .decisions import ConfidenceColumn


@dg.scaffold_with(ComponentScaffolder)
class ScoreComponent(ConfidenceColumn):
    """Rate each row on an ordered scale."""

    example = dict(
        asset_key="incident_severity",
        upstream_asset_key="incidents",
        input_column="report",
        levels=["No disruption", "Slower service", "Full outage"],
        output_column="severity",
        confidence_column="confidence",
    )
    levels: Annotated[list[str], control("Levels from lowest to highest")]
    output_column: Annotated[str, control("Score column")] = "score"

    @model_validator(mode="after")
    def validate_scale(self):
        Rubric(*self.levels)
        return self

    def evaluate(self, context, ai, texts):
        decisions = ai.score.map(
            texts, self.levels, min_confidence=self.min_confidence, details=True, **self.options()
        ).outputs()
        return self.project_answers(decisions, "confidence")
