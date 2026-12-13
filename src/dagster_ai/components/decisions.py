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
