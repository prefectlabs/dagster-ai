"""Run with mypy to verify the installed inline overloads."""

from typing import assert_type

from customer_intelligence.models import Candidate, Reviewed

from dagster_context import AI, Source, Vector, classify, decide, enrich, label


def verify(ai: AI, candidate: Candidate, source: Source) -> None:
    assert_type(ai.decide("one", question="ok?"), bool)
    assert_type(ai.decide([source], question="ok?"), list[bool])
    assert_type(ai.classify("one", choices=["a", "b"]), str)
    assert_type(ai.classify(["one"], choices=["a", "b"]), list[str])
    assert_type(ai.label("one", labels=["a"]), list[str])
    assert_type(ai.label(["one"], labels=["a"]), list[list[str]])
    assert_type(ai.enrich(candidate, Reviewed), Reviewed)
    assert_type(ai.enrich([candidate], Reviewed), list[Reviewed])
    assert_type(ai.embed(source), Vector)
    assert_type(ai.embed([source]), list[Vector])
    assert_type(label("x", labels=["a"]), list[str])
    assert_type(classify("x", choices=["a"]), str)
    assert_type(decide(["x"], question="?"), list[bool])
    assert_type(enrich([candidate], Reviewed), list[Reviewed])


def verify_operations(ai: AI, source: Source) -> None:
    from dagster_context import Decision, cast, extract, score, summarize

    assert_type(ai.cast("text", int), int)
    assert_type(cast(["text"], int), list[int])
    assert_type(extract(source, float), list[float])
    assert_type(ai.extract.map([source], int), list[list[int]])
    assert_type(extract.map([source], instructions="Find emails"), list[list[str]])
    assert_type(summarize(["one"]), list[str])
    assert_type(ai.classify("x", ["one", "two"], details=True), Decision[str])
    assert_type(ai.label(["x"], ["one", "two"], details=True), list[Decision[list[str]]])
    assert_type(decide("text", "yes?", details=True), Decision[bool])
    assert_type(ai.score("text", ["low", "high"]), float)
    assert_type(score(["text"], ["low", "high"], details=True), list[Decision[float]])


def verify_redaction(ai: AI, source: Source) -> None:
    from dagster_context import redact

    assert_type(redact("hello"), str)
    assert_type(ai.redact(source), Source)
    assert_type(redact([source]), list[Source])
    assert_type(ai.redact(["contact"]), list[str])
    assert_type(ai.redact([source], detector="pii", question="Private?"), list[Source])
    assert_type(redact("contact", detector="pii"), str)


def verify_nullable(ai: AI, source: Source) -> None:
    assert_type(ai.decide("one", "ok?", nullable=True), bool | None)
    assert_type(ai.decide([source], "ok?", nullable=True), list[bool | None])
    assert_type(ai.classify("one", bool, question="ok?", nullable=True), bool | None)
    assert_type(ai.classify([source], ["a", "b"], nullable=True), list[str | None])
    assert_type(decide(["x"], "ok?", nullable=True), list[bool | None])
    assert_type(classify("x", ["a"], nullable=True), str | None)


def verify_prompt(ai: AI) -> None:
    from typing import Literal

    from dagster_context import prompt

    assert_type(ai.prompt("Write an update"), str)
    assert_type(ai.prompt("What changed?", result_type=list[str]), list[str])
    assert_type(ai.prompt("Is it ready?", result_type=bool | None), bool | None)
    assert_type(ai.prompt("Assign a team", result_type=Literal["a", "b"]), Literal["a", "b"])
    assert_type(prompt("Describe a candidate", result_type=Candidate), Candidate)
