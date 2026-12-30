from typing import Annotated

import dagster as dg
from pydantic import model_validator

from ..types import ConfigurationError
from .base import ComponentScaffolder, column_text, control, key
from .decisions import ConfidenceColumn


@dg.scaffold_with(ComponentScaffolder)
class MatchComponent(ConfidenceColumn):
    """Find the row of another table that refers to the same thing."""

    example = dict(
        asset_key="matched_charges",
        upstream_asset_key="charges",
        input_column="memo",
        candidates_asset_key="vendors",
        candidates_column="name",
        candidates_id_column="id",
        output_column="vendor_id",
    )
    candidates_asset_key: Annotated[str, control("Candidate table")]
    candidates_column: Annotated[str, control("Candidate text column")]
    candidates_id_column: Annotated[str, control("Candidate ID column")] = ""
    output_column: Annotated[str, control("Match column")] = "match"
    group_size: Annotated[int, control("Candidates per question", advanced=True)] = 100

    @model_validator(mode="after")
    def validate_candidates(self):
        if key(self.candidates_asset_key) in (key(self.asset_key), key(self.upstream_asset_key)):
            raise ValueError("Candidates must come from a different asset")
        if not self.candidates_column.strip() or (
            self.candidates_id_column and not self.candidates_id_column.strip()
        ):
            raise ValueError("Column names must be nonempty")
        if self.group_size < 2:
            raise ValueError("Compare at least two candidates per question")
        return self

    def lookups(self):
        return {"candidates": self.candidates_asset_key}

    def evaluate(self, context, ai, texts, candidates):
        names = column_text(candidates, self.candidates_column, ai)
        result = self.candidates_id_column or self.candidates_column
        for index, row in enumerate(candidates):
            if result not in row:
                raise ConfigurationError(f"Missing candidate ID at row {index}")
        # Compare the value to return, so rows that repeat an ID stay interchangeable.
        entries = [
            (name, row[result])
            for name, row in zip(names, candidates, strict=True)
            if name is not None
        ]
        matches = ai.match.map(
            texts,
            entries,
            key=lambda entry: entry[0],
            group_size=self.group_size,
            min_confidence=self.min_confidence,
            details=True,
            **self.options(),
        ).outputs()
        rows = self.project_answers(matches, "confidence")
        return [(entry and entry[1], *metric) for entry, *metric in rows]
