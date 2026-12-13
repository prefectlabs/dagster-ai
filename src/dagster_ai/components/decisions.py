"""Shared model restrictions for decisions over a text column."""

from typing import Annotated

from pydantic import model_validator

from .base import ColumnAsset, control


class DecisionColumn(ColumnAsset):
    instructions: Annotated[str, control("Instructions", multiline=True, advanced=True)] = ""
    model_id: Annotated[str, control("Decision model override", advanced=True)] = ""
    fallback: Annotated[str, control("Fallback decision model", advanced=True)] = ""
    retry_uncertain: Annotated[bool, control("Retry uncertain answers", advanced=True)] = False

    @model_validator(mode="after")
    def validate_fallback(self):
        if self.retry_uncertain and not self.fallback:
            raise ValueError("Retrying uncertainty requires a fallback model")
        return self

    def options(self):
        return dict(
            instructions=self.instructions,
            model=self.model_id or None,
            fallback=self.fallback,
            retry_uncertain=self.retry_uncertain or None,
        )


class ReviewColumn(DecisionColumn):
    nullable: Annotated[bool, control("Allow unresolved answers")] = False

    def project_answers(self, decisions, metric):
        from ..types import Unresolved

        include_metric = len(self.output_names()) == 2
        results = []
        for decision in decisions:
            if not decision.resolved and not self.nullable:
                raise Unresolved("required answer unresolved")
            row = (
                (decision.value, getattr(decision, metric)) if include_metric else (decision.value,)
            )
            results.append(row)
        return results
