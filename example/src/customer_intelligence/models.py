from typing import Literal

from pydantic import BaseModel, Field

from dagster_ai import AI, Citation


class Commitment(BaseModel):
    """Include proposals and promises. Preserve owner, original deadline and exact speaker turn."""

    owner: str | None
    task: str = Field(description="Include proposals and promises, even without acceptance.")
    due: str | None = Field(description="Original deadline wording, if present.")
    evidence: Citation = Field(description="Complete speaker turn including the speaker name.")
    accepted: bool | None = Field(description="Did the owner explicitly agree to this task?")


class TrackedCommitment(Commitment):
    status: Literal["proposed", "open", "completed", "withdrawn", "uncertain"]
    update: Citation | None


class Candidate(BaseModel):
    id: str
    owner: str
    task: str
    evidence: str


class Reviewed(Candidate):
    accepted: bool | None
    team: Literal["security", "billing", "other"]
    topics: list[Literal["security", "pricing", "deadline"]]


candidate = Candidate(
    id="t17",
    owner="Priya",
    task="Send the security packet",
    evidence="Priya: I’ll send the security packet.",
)


def crm():
    ai = AI(field_inputs={"decide": ["owner", "task", "evidence"]})
    review = Reviewed(
        **candidate.model_dump(),
        accepted=ai.decide(
            candidate.model_dump(include={"owner", "task", "evidence"}),
            question="Did this owner agree to this task?",
            nullable=True,
        ),
        team=ai.classify(
            candidate.task,
            choices=["security", "billing", "other"],
        ),
        topics=ai.label(
            candidate.task,
            labels=["security", "pricing", "deadline"],
        ),
    )
    assert review.accepted and review.team == "security" and review.topics == ["security"]
    assert (
        ai.stats.calls == 3 and ai.stats.generations == 0 and sum(ai.stats.judgments.values()) == 5
    )
    return review, ai.stats
