from typing import Annotated

import dagster as dg

from ..signatures import SentimentMode
from .base import ComponentScaffolder, control
from .decisions import ConfidenceColumn


@dg.scaffold_with(ComponentScaffolder)
class SentimentComponent(ConfidenceColumn):
    """Judge how positive or negative each row sounds."""

    example = dict(
        asset_key="review_tone",
        upstream_asset_key="reviews",
        input_column="review",
        output_column="tone",
    )
    output_column: Annotated[str, control("Sentiment column")] = "sentiment"
    mode: Annotated[SentimentMode, control("Labels or a score from -1 to 1")] = "label"

    def evaluate(self, context, ai, texts):
        decisions = ai.sentiment.map(
            texts,
            mode=self.mode,
            min_confidence=self.min_confidence,
            details=True,
            **self.options(),
        ).outputs()
        return self.project_answers(decisions, "confidence")
