from typing import Annotated

import dagster as dg
from pydantic import field_validator

from .base import ComponentScaffolder, control
from .decisions import ReviewColumn


@dg.scaffold_with(ComponentScaffolder)
class DecideComponent(ReviewColumn):
    """Ask a yes-or-no question about each row and optionally keep the probability of yes."""

    example = dict(
        asset_key="agreements",
        upstream_asset_key="replies",
        input_column="text",
        question="Did the speaker agree to send the report?",
        output_column="agreed",
        nullable=True,
        probability_column="p_yes",
    )
    question: Annotated[str, control("Yes-or-no question", multiline=True)]
    output_column: Annotated[str, control("Answer column")] = "answer"
    probability_column: Annotated[str, control("Probability of yes column", advanced=True)] = ""
    threshold: Annotated[float | None, control("Decision threshold", advanced=True)] = None

    @field_validator("question")
    @classmethod
    def check_question(cls, value):
        if not value.strip():
            raise ValueError("Enter a yes-or-no question")
        return value

    def output_names(self):
        return [self.output_column] + ([self.probability_column] if self.probability_column else [])

    def evaluate(self, context, ai, texts):
        decisions = ai.decide(
            texts, self.question, threshold=self.threshold, details=True, **self.options()
        )
        return self.project_answers(decisions, "p_yes")
