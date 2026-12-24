"""Run with mypy to verify the installed inline overloads."""

from typing import assert_type

import dagster as dg
from customer_intelligence.models import Candidate

from dagster_ai import AI, Source, Vector, classify, decide, label
from dagster_ai.operations import operation


def verify_flattened_results(ai: AI, flag: bool) -> None:
    from dagster_ai import Citation, Image, Mask, Ranked, Track, prompt

    rows = ["one", "two"]
    by_id = {1: "one", 2: "two"}
    assert_type(ai.label.map(rows, rows, flatten=False), list[list[str]])
    assert_type(label.map(rows, rows, flatten=True), list[str])
    assert_type(ai.label.map(rows, rows, flatten=flag), list[list[str]] | list[str])
    assert_type(ai.label.map(by_id, rows, flatten=flag), dict[int, list[str]] | list[str])
    assert_type(ai.label.map(by_id, rows, flatten=True), list[str])
    assert_type(ai.prompt.map("Find", list[Candidate], context=rows), list[list[Candidate]])
    assert_type(
        prompt.map("Find", list[Candidate], context=rows, tools=[], flatten=True), list[Candidate]
    )
    assert_type(
        ai.prompt.map("Find", list[Candidate], context=by_id, flatten=flag),
        dict[int, list[Candidate]] | list[Candidate],
    )
    assert_type(
        ai.prompt.map("Group", list[list[int]], context=rows, flatten=True), list[list[int]]
    )
    assert_type(ai.extract.map(rows, int, flatten=True), list[int])
    assert_type(ai.extract.map(by_id, instructions="Emails", flatten=True), list[str])
    assert_type(ai.cast.map(by_id, list[int], flatten=True), list[int])
    assert_type(ai.sample.map(Candidate, context=rows, flatten=True), list[Candidate])
    assert_type(ai.sample.map(instructions="Cities", context=rows, flatten=True), list[str])
    assert_type(ai.forecast.map([[1.0]], horizon=1, flatten=True), list[float])
    assert_type(ai.locate.map(by_id, "terms", flatten=True), list[Citation])
    assert_type(ai.rank.map([rows], query="one", flatten=True, details=True), list[Ranked[str]])
    assert_type(ai.rank.map({1: rows}, query="one", flatten=True), list[str])
    frame = Image(b"frame")
    assert_type(ai.segment.map([frame], "cat", flatten=True), list[Mask])
    assert_type(ai.track.map([[frame]], "cat", flatten=True), list[Track])
    assert_type(AI.asset.label.map("inbox", rows, name="labels", flatten=True), dg.AssetsDefinition)
    assert_type(
        AI.asset.prompt.map("Find", list[Candidate], context="sites", name="posts", flatten=True),
        dg.AssetsDefinition,
    )


def verify_inferred_operation() -> None:
    class Client(AI):
        @operation()
        def lengths(self, inputs: list[str]) -> list[int]:
            return [len(s) for s in inputs]

        @operation()
        def words(self, inputs: list[str]) -> list[list[str]]:
            return [s.split() for s in inputs]

    assert_type(Client.words.map(["one two"], flatten=True), list[str])
    assert_type(Client.words.map(["one two"]), list[list[str]])
    assert_type(Client.lengths("abc"), int)
    assert_type(Client().lengths.map(iter(["abc"])), list[int])


def verify_asset_factories() -> None:
    @dg.asset
    def cleaned(ai: AI) -> str:
        return ai.redact("pat@example.com")

    topics = AI.asset.label(cleaned, ["billing", "security"], name="topics", group_name="support")
    owners = AI.asset.classify.map(topics, ["support", "sales"], name="owners", model="test")
    assert_type(topics, dg.AssetsDefinition)
    assert_type(owners, dg.AssetsDefinition)
    assert_type(AI.asset.sentiment.map(cleaned, mode="score", name="ratings"), dg.AssetsDefinition)
    assert_type(AI.asset.prompt.map("Explain", context=owners, name="notes"), dg.AssetsDefinition)
    assert_type(AI.asset.forecast("sales", horizon=3, name="prediction"), dg.AssetsDefinition)
    amounts = AI.asset.extract.map(
        "receipts", float, instructions="Monetary amounts", name="amounts", group_name="billing"
    )
    assert_type(amounts, dg.AssetsDefinition)
    assert_type(
        AI.asset.cast(cleaned, bool, name="urgent", threshold=0.9, model="test"),
        dg.AssetsDefinition,
    )


def verify(ai: AI, source: Source) -> None:
    messages = {(41, 1): "billing"}
    assert_type(classify.map(messages, ["billing"]), dict[tuple[int, int], str])
    assert_type(ai.label.map(messages, ["billing"]), dict[tuple[int, int], list[str]])
    assert_type(ai.embed.map(messages), dict[tuple[int, int], Vector])
    assert_type(ai.prompt.map("Title", context=messages), dict[tuple[int, int], str])
    assert_type(decide.map(messages, "Agreed?"), dict[tuple[int, int], bool])
    assert_type(ai.decide("one", question="ok?"), bool)
    assert_type(ai.decide.map([source], question="ok?"), list[bool])
    assert_type(ai.classify("one", choices=["a", "b"]), str)
    assert_type(ai.classify.map(["one"], choices=["a", "b"]), list[str])
    assert_type(ai.label("one", labels=["a"]), list[str])
    assert_type(ai.label.map(["one"], labels=["a"]), list[list[str]])
    assert_type(ai.embed(source), Vector)
    assert_type(ai.embed.map([source]), list[Vector])
    assert_type(label("x", labels=["a"]), list[str])
    assert_type(classify("x", choices=["a"]), str)
    assert_type(decide.map(["x"], question="?"), list[bool])


def verify_operations(ai: AI, source: Source) -> None:
    from dagster_ai import Decision, cast, extract, score, sentiment, summarize

    assert_type(ai.cast("text", int), int)
    assert_type(cast.map(["text"], int), list[int])
    assert_type(extract(source, float), list[float])
    assert_type(ai.extract.map([source], int), list[list[int]])
    assert_type(extract.map([source], instructions="Find emails"), list[list[str]])
    assert_type(summarize.map(["one"]), list[str])
    assert_type(ai.classify("x", ["one", "two"], details=True), Decision[str])
    assert_type(ai.label.map(["x"], ["one", "two"], details=True), list[Decision[list[str]]])
    assert_type(decide("text", "yes?", details=True), Decision[bool])
    assert_type(ai.score("text", ["low", "high"]), float)
    assert_type(score.map(["text"], ["low", "high"], details=True), list[Decision[float]])
    assert_type(ai.sentiment("text"), str)
    assert_type(sentiment("text", mode="score"), float)
    assert_type(sentiment("text", mode="binary", details=True), Decision[str])
    assert_type(ai.sentiment.map([source], mode="score", details=True), list[Decision[float]])
    assert_type(sentiment.map({1: "text"}, mode="binary"), dict[int, str])
    assert_type(ai.sentiment.map({1: "text"}, mode="score"), dict[int, float])


def verify_redaction(ai: AI, source: Source) -> None:
    from dagster_ai import redact

    assert_type(redact("hello"), str)
    assert_type(ai.redact(source), Source)
    assert_type(redact.map([source]), list[Source])
    assert_type(ai.redact.map(["contact"]), list[str])
    assert_type(ai.redact.map([source], detector="pii", question="Private?"), list[Source])
    assert_type(redact("contact", detector="pii"), str)


def verify_nullable(ai: AI, source: Source) -> None:
    assert_type(ai.decide.map({41: source}, "ok?", nullable=True), dict[int, bool | None])
    assert_type(ai.decide("one", "ok?", nullable=True), bool | None)
    assert_type(ai.decide.map([source], "ok?", nullable=True), list[bool | None])
    assert_type(ai.classify("one", bool, question="ok?", nullable=True), bool | None)
    assert_type(ai.classify.map([source], ["a", "b"], nullable=True), list[str | None])
    assert_type(decide.map(["x"], "ok?", nullable=True), list[bool | None])
    assert_type(classify("x", ["a"], nullable=True), str | None)


def verify_prompt(ai: AI) -> None:
    from typing import Literal

    from dagster_ai import prompt
    from dagster_ai.tools import WEB, WEB_FETCH, WEB_SEARCH, Tool

    def lookup_project(name: str) -> str:
        return name

    assert_type(WEB, list[Tool])
    assert_type(WEB_FETCH, list[Tool])
    assert_type(WEB_SEARCH, list[Tool])
    assert_type(ai.prompt("Check releases", tools=WEB + [lookup_project]), str)

    assert_type(ai.prompt("Write an update"), str)
    assert_type(ai.prompt("Look up candidates", list[Candidate], tools=WEB), list[Candidate])
    assert_type(
        ai.prompt.map("Look up", Candidate, context={1: "x"}, tools=[]), dict[int, Candidate]
    )
    assert_type(ai.prompt("What changed?", result_type=list[str]), list[str])
    assert_type(ai.prompt("Is it ready?", result_type=bool | None), bool | None)
    assert_type(ai.prompt("Assign a team", result_type=Literal["a", "b"]), Literal["a", "b"])
    assert_type(prompt("Describe a candidate", result_type=Candidate), Candidate)


def verify_examples(ai: AI, source: Source) -> None:
    from dagster_ai import cast, sample

    assert_type(ai.sample.map(int, context=["a", "b"], vary_by="magnitude"), list[list[int]])
    assert_type(AI.asset.sample(int, n=3, vary_by="magnitude", name="numbers"), dg.AssetsDefinition)

    assert_type(ai.sample(int, n=3), list[int])
    assert_type(ai.sample(instructions="Subject lines"), list[str])
    assert_type(sample(Candidate, 2), list[Candidate])
    assert_type(sample(n=3, instructions="Example tickets"), list[str])
    assert_type(ai.cast(source, list[int]), list[int])
    assert_type(cast.map([source], list[float]), list[list[float]])
    assert_type(ai.cast(source, bool | None), bool | None)


def verify_specialists(ai: AI, source: Source) -> None:
    from dagster_ai import Box, Citation, Document, Estimate, Image, Mask, Ranked, Track
    from dagster_ai.ops import locate

    frame = Image(b"image")
    assert_type(ai.locate(source, "terms"), list[Citation])
    assert_type(locate.map([source], "terms"), list[list[Citation]])
    assert_type(ai.locate(frame, "box"), Box)
    assert_type(ai.rank(["x"], query="x", details=True), list[Ranked[str]])
    assert_type(ai.rank.map({1: ["x"]}, instructions="Urgent first"), dict[int, list[str]])
    assert_type(
        ai.rank([{"title": "A"}], key=lambda row: row["title"], instructions="Urgent first"),
        list[dict[str, str]],
    )
    assert_type(ai.estimate("x", "days", bounds=(0, 90)), Estimate)
    assert_type(ai.estimate.map([source], "days", bounds=(0, 90)), list[Estimate])
    assert_type(ai.forecast([1.0], horizon=2), list[float])
    assert_type(ai.parse(b"pdf"), Document)
    assert_type(ai.segment(frame, "box"), list[Mask])
    assert_type(ai.track([frame], "box"), list[Track])
    assert_type(ai.locate.map([frame], "box"), list[Box])
    assert_type(ai.rank.map([["x"]], query="x", details=True), list[list[Ranked[str]]])
    assert_type(ai.forecast.map([[1.0]], horizon=2), list[list[float]])
    assert_type(ai.parse.map([b"pdf"]), list[Document])
    assert_type(ai.segment.map([frame], "box"), list[list[Mask]])
    assert_type(ai.track.map([[frame]], "box"), list[list[Track]])


def verify_decision_inputs(ai: AI, candidate: Candidate) -> None:
    from dataclasses import dataclass

    from dagster_ai import Decision, DecisionInput

    @dataclass
    class Purchase:
        item: str

    row = {"item": "lunch", "amount": 10}
    assert_type(ai.decide(row, "Meal?"), bool)
    assert_type(decide.map([row], "Meal?", nullable=True), list[bool | None])
    assert_type(ai.decide(candidate, "Meal?", details=True), Decision[bool])
    assert_type(decide.map([candidate], "Meal?"), list[bool])
    assert_type(ai.decide(Purchase("lunch"), "Meal?", nullable=True), bool | None)
    assert_type(decide.map([Purchase("lunch")], "Meal?", details=True), list[Decision[bool]])
    assert_type(ai.decide(7, "Positive?"), bool)
    assert_type(decide.map([], "Meal?"), list[bool])
    item = DecisionInput(identity="a", field="dining", question="Meal?", revision="1", evidence=row)
    assert_type(ai.decide.map([item], on_error="record", details=True), list[Decision[bool]])


def verify_explicit_map(ai: AI) -> None:
    from dagster_ai import cast, prompt, sample, score

    rows = ["a", "b"]
    assert_type(ai.decide(rows, "Agreed?"), bool)
    assert_type(ai.classify(rows, ["one", "two"]), str)
    assert_type(ai.label(rows, ["one", "two"]), list[str])
    assert_type(score(rows, ["low", "high"]), float)
    assert_type(cast(rows, list[int]), list[int])
    assert_type(ai.summarize(rows), str)
    assert_type(prompt.map("Label", context=rows), list[str])
    assert_type(ai.prompt.map("Agreed?", result_type=bool | None, context=rows), list[bool | None])
    assert_type(sample.map(Candidate, context=rows), list[list[Candidate]])
    assert_type(ai.sample.map(instructions="Examples", context=rows), list[list[str]])
