"""Record types available to authors in this code location."""

from typing import Literal

from pydantic import Field

from .models import Commitment


class AssignedCommitment(Commitment):
    team: Literal["billing", "security", "other"] = Field(
        description="Which team handles the task?"
    )


SCHEMAS = {"Commitment": Commitment, "AssignedCommitment": AssignedCommitment}
