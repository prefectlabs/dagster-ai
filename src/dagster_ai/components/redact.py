from typing import Annotated

import dagster as dg
from pydantic import model_validator

from ..types import ConfigurationError
from .base import ColumnAsset, ComponentScaffolder, control


@dg.scaffold_with(ComponentScaffolder)
class RedactComponent(ColumnAsset):
    """Mask sensitive text and keep only explicitly selected columns."""

    example = dict(
        asset_key="tickets",
        upstream_asset_key="inbox",
        input_column="question",
        output_column="question",
        keep_columns=["id"],
    )
    output_column: Annotated[str, control("Clean text column")] = "clean_text"
    keep_columns: Annotated[list[str], control("Other columns to keep")] = []
    detector: Annotated[str, control("Local span detector", advanced=True)] = ""
    question: Annotated[
        str, control("Which lines should be hidden?", advanced=True, multiline=True)
    ] = ""
    model_id: Annotated[str, control("Local decision model override", advanced=True)] = ""
    threshold: Annotated[float | None, control("Decision threshold", advanced=True)] = None

    @model_validator(mode="after")
    def validate_policy(self):
        names = self.keep_columns
        if any(not n.strip() or n in (self.input_column, self.output_column) for n in names) or len(
            set(names)
        ) != len(names):
            raise ValueError("Keep only distinct columns other than the input and output")
        if (self.model_id or self.threshold is not None) and not self.question.strip():
            raise ValueError("A line policy requires a question")
        return self

    def project(self, row):
        if any(k not in row for k in self.keep_columns):
            raise ConfigurationError("Missing retained column")
        return {name: row[name] for name in self.keep_columns}

    def evaluate(self, context, ai, texts):
        clean = ai.redact(
            texts,
            detector=self.detector or None,
            question=self.question or None,
            model=self.model_id or None,
            threshold=self.threshold,
        )
        return [(text,) for text in clean]
