from typing import Literal

from pydantic import BaseModel, Field

from dagster_context import AI, Citation


class Commitment(BaseModel):
    """A task from one speaker turn. Preserve owner, original deadline and exact evidence."""

    owner: str | None
    task: str
    due: str | None
    evidence: Citation
    accepted: bool | None = Field(description="Did the owner explicitly agree to this task?")


class TrackedCommitment(Commitment):
    status: Literal["proposed", "open", "completed", "withdrawn", "uncertain"] = Field(
        description="Start open. Resolve against later account messages. Conflicts are uncertain."
    )
    update: Citation | None


class Candidate(BaseModel):
    id: str
    owner: str
    task: str
    evidence: str


class Reviewed(Candidate):
    accepted: bool | None = Field(description="Did this owner agree to this task?")
    team: Literal["security", "billing", "other"] = Field(
        description="Which team handles the task?"
    )
    topics: list[Literal["security", "pricing", "deadline"]] = Field(
        description="Which topics does the task mention?"
    )


CRM = dict(
    decision_model="fixture:decisions-v1",
    field_models={
        "Reviewed.accepted": "fixture:jev-acceptance-v1",
        "Reviewed.team": "fixture:local-routing-v3",
        "Reviewed.topics": "fixture:jev-topics-v2",
    },
    field_inputs={
        "Reviewed.accepted": ["owner", "task", "evidence"],
        "Reviewed.team": ["task"],
        "Reviewed.topics": ["task"],
    },
)
candidate = Candidate(
    id="t17",
    owner="Priya",
    task="Send the security packet",
    evidence="Priya: I’ll send the security packet.",
)


def crm():
    ai = AI(**CRM)
    review = ai.enrich(candidate, Reviewed)
    assert review.accepted and review.team == "security" and review.topics == ["security"]
    assert (
        ai.stats.calls == 3 and ai.stats.generations == 0 and sum(ai.stats.judgments.values()) == 5
    )
    return ai.plan(Reviewed, Candidate), review, ai.stats
