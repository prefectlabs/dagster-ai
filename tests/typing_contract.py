"""Run with mypy to verify the installed inline overloads."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Never, assert_type

import dagster as dg
from customer_intelligence.models import Candidate

from dagster_ai import (
    AI,
    Chunk,
    MappedResult,
    MapResults,
    PredictionCache,
    Source,
    Vector,
    classify,
    decide,
    label,
)
from dagster_ai.operations import operation
from dagster_ai.signatures import Document as DocumentInput


def verify_flattened_results(ai: AI, flag: bool) -> None:
    from dagster_ai import Citation, Image, Mask, Ranked, Track, prompt

    rows = ["one", "two"]
    by_id = {1: "one", 2: "two"}
    assert_type(ai.label.map(rows, rows, flatten=False), MapResults[str, list[str]])
    assert_type(label.map(rows, rows, flatten=True), MapResults[str, str])
    assert_type(
        ai.label.map(rows, rows, flatten=flag), MapResults[str, list[str]] | MapResults[str, str]
    )
    assert_type(
        ai.label.map(by_id, rows, flatten=flag), dict[int, list[str]] | MapResults[str, str]
    )
    assert_type(ai.label.map(by_id, rows, flatten=True), MapResults[str, str])
    assert_type(
        ai.prompt.map(rows, list[Candidate], instructions="Find"), MapResults[str, list[Candidate]]
    )
    assert_type(
        prompt.map(rows, list[Candidate], instructions="Find", tools=[], flatten=True),
        MapResults[str, Candidate],
    )
    assert_type(
        ai.prompt.map(by_id, list[Candidate], instructions="Find", flatten=flag),
        dict[int, list[Candidate]] | MapResults[str, Candidate],
    )
    assert_type(
        ai.prompt.map(rows, list[list[int]], instructions="Group", flatten=True),
        MapResults[str, list[int]],
    )
    assert_type(ai.extract.map(rows, int, flatten=True), MapResults[str, int])
    assert_type(ai.extract.map(by_id, instructions="Emails", flatten=True), MapResults[str, str])
    assert_type(ai.cast.map(by_id, list[int], flatten=True), MapResults[str, int])
    assert_type(ai.sample.map(rows, Candidate, flatten=True), MapResults[str, Candidate])
    assert_type(ai.sample.map(rows, instructions="Cities", flatten=True), MapResults[str, str])
    assert_type(
        ai.forecast.map([[1.0]], horizon=1, flatten=True), MapResults[Iterable[float], float]
    )
    assert_type(ai.locate.map(by_id, "terms", flatten=True), MapResults[str, Citation])
    assert_type(
        ai.rank.map([rows], query="one", flatten=True, details=True),
        MapResults[Iterable[str], Ranked[str]],
    )
    assert_type(ai.rank.map({1: rows}, query="one", flatten=True), MapResults[Iterable[str], str])
    frame = Image(b"frame")
    assert_type(ai.segment.map([frame], "cat", flatten=True), MapResults[Image, Mask])
    assert_type(ai.track.map([[frame]], "cat", flatten=True), MapResults[Iterable[Image], Track])
    assert_type(AI.asset.label.map("inbox", rows, name="labels", flatten=True), dg.AssetsDefinition)
    assert_type(
        AI.asset.prompt.map(
            "sites", list[Candidate], instructions="Find", name="posts", flatten=True
        ),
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

    assert_type(Client.words.map(["one two"], flatten=True), MapResults[str, str])
    assert_type(Client.words.map(["one two"]), MapResults[str, list[str]])
    assert_type(Client.lengths("abc"), int)
    assert_type(Client().lengths.map(iter(["abc"])), MapResults[str, int])


def verify_asset_factories() -> None:
    @dg.asset
    def cleaned(ai: AI) -> str:
        return ai.redact("pat@example.com")

    topics = AI.asset.label(cleaned, ["billing", "security"], name="topics", group_name="support")
    owners = AI.asset.classify.map(topics, ["support", "sales"], name="owners", model="test")
    assert_type(topics, dg.AssetsDefinition)
    assert_type(owners, dg.AssetsDefinition)
    assert_type(AI.asset.sentiment.map(cleaned, mode="score", name="ratings"), dg.AssetsDefinition)
    assert_type(
        AI.asset.prompt.map(owners, instructions="Explain", name="notes"), dg.AssetsDefinition
    )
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
    assert_type(ai.prompt.map(messages, instructions="Title"), dict[tuple[int, int], str])
    assert_type(decide.map(messages, "Agreed?"), dict[tuple[int, int], bool])
    assert_type(ai.decide("one", question="ok?"), bool)
    assert_type(ai.decide.map([source], question="ok?"), MapResults[Source, bool])
    assert_type(ai.classify("one", choices=["a", "b"]), str)
    assert_type(ai.classify.map(["one"], choices=["a", "b"]), MapResults[str, str])
    assert_type(ai.label("one", labels=["a"]), list[str])
    assert_type(ai.label.map(["one"], labels=["a"]), MapResults[str, list[str]])
    assert_type(ai.embed(source), Vector)
    assert_type(ai.embed.map([source]), MapResults[str | Source | Chunk, Vector])
    assert_type(label("x", labels=["a"]), list[str])
    assert_type(classify("x", choices=["a"]), str)
    assert_type(decide.map(["x"], question="?"), MapResults[str, bool])


def verify_operations(ai: AI, source: Source) -> None:
    from dagster_ai import Decision, cast, extract, score, sentiment, summarize

    assert_type(ai.cast("text", int), int)
    assert_type(cast.map(["text"], int), MapResults[str, int])
    assert_type(extract(source, float), list[float])
    assert_type(ai.extract.map([source], int), MapResults[Source, list[int]])
    assert_type(extract.map([source], instructions="Find emails"), MapResults[Source, list[str]])
    assert_type(summarize.map(["one"]), MapResults[DocumentInput, str])
    assert_type(ai.classify("x", ["one", "two"], details=True), Decision[str])
    assert_type(
        ai.label.map(["x"], ["one", "two"], details=True), MapResults[str, Decision[list[str]]]
    )
    assert_type(decide("text", "yes?", details=True), Decision[bool])
    assert_type(ai.score("text", ["low", "high"]), float)
    assert_type(
        score.map(["text"], ["low", "high"], details=True), MapResults[str, Decision[float]]
    )
    assert_type(ai.sentiment("text"), str)
    assert_type(sentiment("text", mode="score"), float)
    assert_type(sentiment("text", mode="binary", details=True), Decision[str])
    assert_type(
        ai.sentiment.map([source], mode="score", details=True), MapResults[Source, Decision[float]]
    )
    assert_type(sentiment.map({1: "text"}, mode="binary"), dict[int, str])
    assert_type(ai.sentiment.map({1: "text"}, mode="score"), dict[int, float])


def verify_match(ai: AI, source: Source, vendors: list[Candidate]) -> None:
    from dagster_ai import Match, match

    assert_type(ai.match(source, vendors, key=lambda v: str(v)), Candidate | None)
    assert_type(match("text", ["a"]), str | None)
    assert_type(match("text", ["a"], details=True), Match[str])
    assert_type(ai.match.map(["text"], ["a"]), MapResults[str, str | None])
    assert_type(ai.match.map([source], ["a"], details=True), MapResults[Source, Match[str]])
    assert_type(match.map({1: "text"}, ["a"]), dict[int, str | None])
    assert_type(AI.asset.match.map("charges", "vendors", name="matched"), dg.AssetsDefinition)


def verify_redaction(ai: AI, source: Source) -> None:
    from dagster_ai import redact

    assert_type(redact("hello"), str)
    assert_type(ai.redact(source), Source)
    assert_type(redact.map([source]), MapResults[Source, Source])
    assert_type(ai.redact.map(["contact"]), MapResults[str, str])
    assert_type(
        ai.redact.map([source], detector="pii", question="Private?"), MapResults[Source, Source]
    )
    assert_type(redact("contact", detector="pii"), str)


def verify_nullable(ai: AI, source: Source) -> None:
    assert_type(ai.decide.map({41: source}, "ok?", nullable=True), dict[int, bool | None])
    assert_type(ai.decide("one", "ok?", nullable=True), bool | None)
    assert_type(ai.decide.map([source], "ok?", nullable=True), MapResults[Source, bool | None])
    assert_type(ai.classify("one", bool, question="ok?", nullable=True), bool | None)
    assert_type(
        ai.classify.map([source], ["a", "b"], nullable=True), MapResults[Source, str | None]
    )
    assert_type(decide.map(["x"], "ok?", nullable=True), MapResults[str, bool | None])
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
        ai.prompt.map({1: "x"}, Candidate, instructions="Look up", tools=[]), dict[int, Candidate]
    )
    assert_type(ai.prompt("What changed?", result_type=list[str]), list[str])
    assert_type(ai.prompt("Is it ready?", result_type=bool | None), bool | None)
    assert_type(ai.prompt("Assign a team", result_type=Literal["a", "b"]), Literal["a", "b"])
    assert_type(prompt("Describe a candidate", result_type=Candidate), Candidate)


def verify_examples(ai: AI, source: Source) -> None:
    from dagster_ai import cast, sample

    assert_type(ai.sample.map(["a", "b"], int, vary_by="magnitude"), MapResults[str, list[int]])
    assert_type(AI.asset.sample(int, n=3, vary_by="magnitude", name="numbers"), dg.AssetsDefinition)

    assert_type(ai.sample(int, n=3), list[int])
    assert_type(ai.sample(instructions="Subject lines"), list[str])
    assert_type(sample(Candidate, 2), list[Candidate])
    assert_type(sample(n=3, instructions="Example tickets"), list[str])
    assert_type(ai.cast(source, list[int]), list[int])
    assert_type(cast.map([source], list[float]), MapResults[Source, list[float]])
    assert_type(ai.cast(source, bool | None), bool | None)


def verify_specialists(ai: AI, source: Source) -> None:
    from dagster_ai import Box, Citation, Document, Estimate, Image, Mask, Ranked, Track
    from dagster_ai.ops import locate

    frame = Image(b"image")
    assert_type(ai.locate(source, "terms"), list[Citation])
    assert_type(locate.map([source], "terms"), MapResults[Source, list[Citation]])
    assert_type(ai.locate(frame, "box"), Box)
    assert_type(ai.rank(["x"], query="x", details=True), list[Ranked[str]])
    assert_type(ai.rank.map({1: ["x"]}, instructions="Urgent first"), dict[int, list[str]])
    assert_type(
        ai.rank([{"title": "A"}], key=lambda row: row["title"], instructions="Urgent first"),
        list[dict[str, str]],
    )
    assert_type(ai.estimate("x", "days", bounds=(0, 90)), Estimate)
    assert_type(ai.estimate.map([source], "days", bounds=(0, 90)), MapResults[Source, Estimate])
    assert_type(ai.forecast([1.0], horizon=2), list[float])
    assert_type(ai.parse(b"pdf"), Document)
    assert_type(ai.segment(frame, "box"), list[Mask])
    assert_type(ai.track([frame], "box"), list[Track])
    assert_type(ai.locate.map([frame], "box"), MapResults[Image, Box])
    assert_type(
        ai.rank.map([["x"]], query="x", details=True), MapResults[Iterable[str], list[Ranked[str]]]
    )
    assert_type(ai.forecast.map([[1.0]], horizon=2), MapResults[Iterable[float], list[float]])
    assert_type(ai.parse.map([b"pdf"]), MapResults[bytes, Document])
    assert_type(ai.segment.map([frame], "box"), MapResults[Image, list[Mask]])
    assert_type(ai.track.map([[frame]], "box"), MapResults[Iterable[Image], list[Track]])


def verify_decision_inputs(ai: AI, candidate: Candidate) -> None:
    from dataclasses import dataclass

    from dagster_ai import Decision, DecisionInput

    @dataclass
    class Purchase:
        item: str

    row = {"item": "lunch", "amount": 10}
    assert_type(ai.decide(row, "Meal?"), bool)
    assert_type(
        decide.map([row], "Meal?", nullable=True), MapResults[dict[str, object], bool | None]
    )
    assert_type(ai.decide(candidate, "Meal?", details=True), Decision[bool])
    assert_type(decide.map([candidate], "Meal?"), MapResults[Candidate, bool])
    assert_type(ai.decide(Purchase("lunch"), "Meal?", nullable=True), bool | None)
    assert_type(
        decide.map([Purchase("lunch")], "Meal?", details=True), MapResults[Purchase, Decision[bool]]
    )
    assert_type(ai.decide(7, "Positive?"), bool)
    assert_type(decide.map([], "Meal?"), MapResults[Never, bool])
    item = DecisionInput(identity="a", field="dining", question="Meal?", revision="1", evidence=row)
    assert_type(
        ai.decide.map([item], on_error="record", details=True),
        MapResults[DecisionInput, Decision[bool]],
    )


def verify_explicit_map(ai: AI) -> None:
    from dagster_ai import cast, prompt, sample, score

    rows = ["a", "b"]
    assert_type(ai.decide(rows, "Agreed?"), bool)
    assert_type(ai.classify(rows, ["one", "two"]), str)
    assert_type(ai.label(rows, ["one", "two"]), list[str])
    assert_type(score(rows, ["low", "high"]), float)
    assert_type(cast(rows, list[int]), list[int])
    assert_type(ai.summarize(rows), str)
    assert_type(prompt.map(rows, instructions="Label"), MapResults[str, str])
    assert_type(
        ai.prompt.map(rows, result_type=bool | None, instructions="Agreed?"),
        MapResults[str, bool | None],
    )
    assert_type(sample.map(rows, Candidate), MapResults[str, list[Candidate]])
    assert_type(ai.sample.map(rows, instructions="Examples"), MapResults[str, list[str]])


def verify_mapped_inputs(ai: AI, projects: list[str]) -> None:
    groups = ai.prompt.map(projects, list[Candidate], instructions="Find candidates")
    assert_type(groups, MapResults[str, list[Candidate]])
    items = groups.flatten()
    assert_type(items[0], MappedResult[str, Candidate])
    assert_type(items.inputs(), list[str])
    assert_type(items.outputs(), list[Candidate])
    assert_type(ai.decide.map(items, "Ready?"), MapResults[Candidate, bool])
    assert_type(ai.decide(items[0], "Ready?"), bool)
    assert_type(ai.prompt.map(items, instructions="Summarize"), MapResults[Candidate, str])
    cities = ai.cast.map(projects, str, instructions="Name a city")
    assert_type(ai.decide.map(cities, "On the coast?"), MapResults[str, bool])
    assert_type(ai.cast(cities[0], int, instructions="Population"), int)
    assert_type(ai.classify.map(cities, ["A", "B"]), MapResults[str, str])


def verify_preflight(ai: AI, rows: list[str]) -> None:
    assert_type(ai.preflight(ai.classify.map, rows, rows).run(), MapResults[str, str])
    assert_type(ai.preflight(ai.decide, "text", "Is it?").run(), bool)
    assert_type(ai.preflight(ai.decide, "text", "Is it?").estimated_cost, float | None)


def verify_prediction_cache(memory: PredictionCache) -> None:
    class Memory:
        def get_many(self, scope: str, keys: Sequence[str]) -> dict[str, str]:
            return {}

        def set_many(self, scope: str, entries: Mapping[str, str]) -> None: ...

    AI(cache=Memory())
    AI(cache=memory)
    AI()
