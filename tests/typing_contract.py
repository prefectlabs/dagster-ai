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
