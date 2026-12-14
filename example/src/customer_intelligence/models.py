from typing import Literal

from pydantic import BaseModel, Field

from dagster_ai import AI, Citation


class Commitment(BaseModel):
    """A task from one speaker turn. Preserve owner, original deadline and exact evidence."""

    owner: str | None
    task: str
    due: str | None
    evidence: Citation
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
    ai = AI(decision_model="fixture:decisions-v1")
    review = Reviewed(
        **candidate.model_dump(),
        accepted=ai.decide(
            candidate.model_dump(include={"owner", "task", "evidence"}),
            question="Did this owner agree to this task?",
            nullable=True,
            model="fixture:jev-acceptance-v1",
        ),
        team=ai.classify(
            candidate.task,
            choices=["security", "billing", "other"],
            model="fixture:local-routing-v3",
        ),
        topics=ai.label(
            candidate.task,
            labels=["security", "pricing", "deadline"],
            model="fixture:jev-topics-v2",
        ),
    )
    assert review.accepted and review.team == "security" and review.topics == ["security"]
    assert (
        ai.stats.calls == 3 and ai.stats.generations == 0 and sum(ai.stats.judgments.values()) == 5
    )
    return review, ai.stats
