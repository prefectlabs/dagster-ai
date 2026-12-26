"""A call describes one task. Mapping preserves input order and keys."""

from collections.abc import Iterable, Mapping
from dataclasses import replace
from inspect import Parameter, signature

import pytest
from pydantic import BaseModel, Field

import dagster_ai as dai
from dagster_ai import AI, BudgetExceeded, ConfigurationError, DecisionAdapter, DecisionInput, Reply
from dagster_ai.operations import K, operation

pytestmark = pytest.mark.usefixtures("test_bindings")


MODEL = "fixture:decisions-v1"
WRITER = "fixture:text-v1"
SETTINGS = dict(decision_model=MODEL, llm=WRITER, embedding_model="fixture:tickets-v1")


class Message(BaseModel):
    text: str


def test_one_declaration_supplies_both_call_shapes():
    class Client(AI):
        @operation()
        def lengths(self, inputs: list[str]) -> list[int]:
            return [len(s) for s in inputs]

    for op in (Client.lengths, Client().lengths):
        assert op("one") == 3
        assert op.map(iter(["one", "four"])).outputs() == [3, 4]
        assert signature(op).parameters["inputs"].annotation is str
        assert signature(op).return_annotation is int
        assert signature(op.map).parameters["inputs"].annotation == Mapping[K, str] | Iterable[str]
        assert signature(op.map).return_annotation == dict[K, int] | dai.MapResults[str, int]


def test_annotated_list_result_infers_flatten_support():
    class Client(AI):
        @operation()
        def words(self, inputs: list[str]) -> list[list[str]]:
            return [s.split() for s in inputs]

    assert Client.words.map(["one two", "", "three"], flatten=True).outputs() == [
        "one",
        "two",
        "three",
    ]
    assert (
        signature(Client.words.map).return_annotation
        == dict[K, list[str]] | dai.MapResults[str, list[str]] | dai.MapResults[str, str]
    )


def test_mapped_signatures_show_shared_options_and_require_inputs():
    assert signature(dai.decide.map).parameters["on_error"].default == "raise"
    assert next(iter(signature(AI().prompt).parameters)) == "instructions"
    assert signature(AI().prompt.map).parameters["data"].default is Parameter.empty
    assert signature(AI().prompt.map).parameters["instructions"].default is Parameter.empty


@pytest.mark.parametrize(
    "name, value, args, options",
    [
        ("cast", "one two", (list[int],), {}),
        ("classify", "billing", (["billing", "other"],), {}),
        ("decide", {"evidence": "yes"}, ("Agreed?",), {}),
        ("embed", "billing", (), {}),
        ("extract", "$10", (int,), {"instructions": "All numbers"}),
        ("sample", "tickets", (), {"model": "fixture:examples-v1", "instructions": "Questions"}),
        ("label", "billing", (["billing", "security"],), {}),
        ("prompt", "billing", (), {"instructions": "Write a subject"}),
        ("redact", "a@example.org", (), {}),
        ("score", "outage", (["low", "high"],), {}),
        ("sentiment", "excellent", (), {"mode": "binary"}),
        ("sentiment", "outage", (), {"mode": "score"}),
        ("summarize", "First. Second.", (), {}),
    ],
)
@pytest.mark.parametrize("standalone", [True, False])
def test_map_matches_one_call_and_retains_empty_and_singleton_shapes(
    name, value, args, options, standalone
):
    operation = getattr(dai if standalone else AI(**SETTINGS), name)
    if standalone:
        options = {**SETTINGS, **options}

    def run(fn, data):
        # Generative operations take data only when mapped.
        if name in ("prompt", "sample") and fn.__name__ != f"{name}.map":
            if name == "prompt":
                return fn(options["instructions"], context=data, **without_instructions)
            return fn(*args, context=data, **options)
        return fn(data, *args, **options)

    without_instructions = {k: v for k, v in options.items() if k != "instructions"}

    assert run(operation.map, {}) == {}
    assert run(operation.map, {(42, 1): value}) == {(42, 1): run(operation, value)}
    assert run(operation.map, []).outputs() == []
    assert run(operation.map, iter([value])).outputs() == [run(operation, value)]


def test_flatten_keeps_immediate_input_and_chaining_starts_a_new_pair():
    ai = AI(**SETTINGS)
    messages = ["security and billing", "neither", "billing"]
    labels = ["billing", "security"]
    groups = ai.label.map(iter(messages), labels)
    assert isinstance(groups, dai.MapResults)
    assert groups.inputs() == messages
    assert groups[1] == dai.MappedResult(input="neither", output=[])
    flat = groups.flatten()
    assert flat.inputs() == [messages[0], messages[0], messages[2]]
    assert flat.outputs() == ["billing", "security", "billing"]
    assert ai.stats.calls == 3 and ai.stats.hits == 0
    assert flat == ai.label.map(messages, labels, flatten=True)
    assert ai.stats.calls == 3 and ai.stats.hits == 3

    owners = ai.classify.map(flat, labels)
    assert owners.inputs() == flat.outputs()
    assert owners[1] == dai.MappedResult(input="security", output="security")
    assert owners == ai.classify.map(iter(flat), labels)
    assert owners[1].output == ai.classify(flat[1], labels)
    with pytest.raises(ConfigurationError, match="list result"):
        owners.flatten()


def test_flatten_keeps_inputs_across_nested_outputs_and_empty_groups():
    groups = dai.MapResults(
        [
            dai.MappedResult("a", [[1, 2], []]),
            dai.MappedResult("b", []),
            dai.MappedResult("c", [[3]]),
        ]
    )
    assert groups.flatten().outputs() == [[1, 2], [], [3]]
    assert groups.flatten().flatten().inputs() == ["a", "a", "c"]
    assert groups.flatten().flatten().outputs() == [1, 2, 3]
    assert groups.inputs() == ["a", "b", "c"]
    assert dai.MapResults().flatten().outputs() == []


def test_only_last_map_flattens():
    class Client(AI):
        @operation()
        def words(self, inputs: list[str]) -> list[list[str]]:
            return [s.split() for s in inputs]

        @operation()
        def capitals(self, inputs: list[list[str]]) -> list[list[str]]:
            return [[word.upper() for word in group] for group in inputs]

    words = Client.words.map(["a b", "", "c"])
    upper = Client.capitals.map(words)
    flat = Client.capitals.map(upper, flatten=True)
    assert flat.inputs() == [["A", "B"], ["A", "B"], ["C"]]
    assert flat.outputs() == ["A", "B", "C"]


def test_flatten_joins_outputs_in_order_without_changing_requests():
    ai = AI(**SETTINGS)
    messages = ["security and billing", "neither", "billing"]
    labels = ["billing", "security"]
    grouped = [["billing", "security"], [], ["billing"]]
    assert ai.label.map(messages, labels).outputs() == grouped
    assert ai.label.map(iter(messages), labels, flatten=True).outputs() == [
        "billing",
        "security",
        "billing",
    ]
    assert ai.stats.calls == 3 and ai.stats.hits == 3
    assert ai.label.map(messages, labels, flatten=False).outputs() == grouped
    assert ai.label.map([], labels, flatten=True).outputs() == []
    assert ai.label.map(["neither"], labels, flatten=True).outputs() == []
    assert ai.label.map({}, labels, flatten=True).outputs() == []


def test_flatten_preserves_nested_inputs_and_only_joins_one_level():
    ai = AI(**SETTINGS)
    groups = [["$10", "$20"], ["none"], ["$10", "$20"]]
    assert ai.extract.map(groups, int, instructions="All numbers", flatten=True).outputs() == [
        10,
        20,
        10,
        20,
    ]
    assert ai.stats.calls == 2
    assert ai.cast.map({2: "two", 1: "one two"}, list[int], flatten=True).outputs() == [2, 1, 2]
    assert dai.label.map(
        ["billing"], ["billing"], flatten=True, decision_model=MODEL
    ).outputs() == ["billing"]


def test_flatten_requires_list_outputs_before_any_model_call():
    ai = AI(**SETTINGS)
    assert "flatten" not in signature(ai.label).parameters
    assert signature(ai.label.map).parameters["flatten"].default is False
    with pytest.raises(TypeError, match="flatten"):
        ai.decide.map(["yes"], "Agreed?", flatten=True)
    with pytest.raises(TypeError, match="flatten"):
        ai.cast("yes", bool, flatten=True)
    with pytest.raises(ConfigurationError, match="boolean"):
        ai.label.map(["one"], ["one"], flatten="yes")
    with pytest.raises(ConfigurationError, match="list result"):
        ai.label.map(["one"], ["one"], details=True, flatten=True)
    with pytest.raises(ConfigurationError, match="list result"):
        ai.prompt.map(["one"], instructions="Summarize", flatten=True)
    with pytest.raises(ConfigurationError, match="list result"):
        ai.cast.map([], int, flatten=True)
    assert ai.stats.calls == 0


def test_classify_collection_and_each_member_have_different_requests():
    requests = []

    class Judge(DecisionAdapter):
        def invoke(self, request):
            requests.append(request)
            return Reply(key=request.key, value="group" if "items" in request.state else "single")

    class Client(AI):
        def adapters(self):
            return {"judge": Judge("v1")}

    ai = Client(decision_model="judge")
    choices = ["group", "single"]
    rows = [Message(text="one"), Message(text="two")]
    assert ai.classify(rows, choices) == "group"
    assert requests[0].state == {"items": [{"text": "one"}, {"text": "two"}]}
    assert ai.classify.map(data=rows, choices=choices).outputs() == ["single", "single"]
    assert sorted(r.state["text"] for r in requests[1:]) == ["one", "two"]
    assert all(r.options == tuple(choices) for r in requests)
    assert ai.classify.map([rows, rows[:1]], choices).outputs() == ["group", "group"]
    assert ai.stats.hits == 1
    assert ai.classify({"subject": "three"}, choices) == "single"
    assert requests[-1].state == {"subject": "three"}
    assert ai.classify.map({41: {"subject": "three"}}, choices) == {41: "single"}
    assert ai.stats.hits == 2


def test_list_targets_and_choices_are_shared():
    ai = AI(**SETTINGS)
    assert ai.cast(["one", "two"], list[int]) == [1, 2]
    assert ai.cast.map(["one", "two"], list[int]).outputs() == [[1], [2]]
    assert ai.label(["security", "billing"], ["billing", "security"]) == ["billing", "security"]
    assert ai.label.map(["security", "billing"], ["billing", "security"]).outputs() == [
        ["security"],
        ["billing"],
    ]
    assert ai.score(["fine", "outage"], ["low", "high"]) == 1.0
    assert ai.score.map(["fine", "outage"], ["low", "high"]).outputs() == [0.0, 1.0]
    assert ai.summarize(["First. Details.", "Second. Details."]) == "First."
    assert ai.summarize.map(["First. Details.", "Second. Details."]).outputs() == [
        "First.",
        "Second.",
    ]


def test_extract_map_keeps_groups_for_repeated_inputs():
    ai = AI(**SETTINGS)
    inputs = ["$10", "$20"]
    assert ai.extract(inputs, int, instructions="All numbers") == [10, 20]
    assert ai.stats.calls == 1
    amounts = ai.extract.map([*inputs, "$10"], int, instructions="All numbers").outputs()
    assert amounts == [[10], [20], [10]]
    assert ai.stats.calls == 3
    assert amounts[0] is not amounts[2]


def test_extract_map_reuses_repeated_groups_of_strings():
    ai = AI(**SETTINGS)
    group = ["$10", "$20"]
    amounts = ai.extract.map([group, ["none"], group], int, instructions="All numbers").outputs()
    assert amounts == [[10, 20], [], [10, 20]]
    assert amounts[0] is not amounts[2]
    assert ai.stats.calls == 2
    assert ai.extract(group, int, instructions="All numbers") == [10, 20]
    assert ai.stats.hits == 1


def test_extract_still_rejects_duplicate_explicit_source_ids():
    ai = AI(**SETTINGS)
    source = dai.Source(id="x", version="1", text="$10")
    with pytest.raises(ConfigurationError, match="duplicate sources"):
        ai.extract.map([source, source.model_copy(update={"version": "2"})], int)
    assert ai.stats.calls == 0


@pytest.mark.parametrize("invalid", [{}, {"document": "text"}, Message(text="text"), 5])
def test_extract_rejects_non_documents(invalid):
    ai = AI(**SETTINGS)
    with pytest.raises(ConfigurationError, match="collection"):
        ai.extract.map([invalid], int)
    assert ai.stats.calls == 0


def test_question_records_are_ordinary_decision_inputs():
    item = DecisionInput(
        identity="same",
        field="Review.answer",
        revision="1",
        question="Agreed?",
        evidence={"evidence": "yes"},
    )
    other = replace(item, question="Refused?", evidence={"evidence": "no"})
    assert dai.decide(item, decision_model=MODEL)
    assert dai.decide.map([item, other], decision_model=MODEL, max_rows=1).outputs() == [
        True,
        False,
    ]
    with pytest.raises(ConfigurationError, match="details"):
        dai.decide.map([item], on_error="record", decision_model=MODEL)
    with pytest.raises(ConfigurationError, match="map"):
        dai.decide([item], "Agreed?", decision_model=MODEL)


@pytest.mark.parametrize("value", ["one", b"bytes", Message(text="one"), 123])
def test_map_rejects_scalar_inputs_instead_of_iterating_them(value):
    with pytest.raises(ConfigurationError, match="iterable"):
        dai.decide.map(value, "Agreed?", decision_model=MODEL)


def test_map_bounded_before_evaluation():
    ai = AI(**SETTINGS, max_rows=1)
    values = iter(["one", "two", "three"])
    with pytest.raises(BudgetExceeded):
        ai.cast.map(values, list[int])
    assert next(values) == "three"
    assert not ai.stats.calls


def test_repeated_questions_are_bounded_even_for_one_identity():
    item = DecisionInput(identity="r", field="f", revision="1", question="True?", evidence={})
    questions = iter([item] * 4)
    ai = AI(**SETTINGS, max_rows=1, max_bytes=4)
    with pytest.raises(BudgetExceeded, match="input limit"):
        ai.decide.map(questions)
    assert next(questions) is item
    assert ai.stats.calls == 0


@pytest.mark.parametrize(
    "run",
    [
        lambda ai: ai.prompt.map(["one", "two"], instructions="Write a title"),
        lambda ai: ai.summarize.map(["one", "two"]),
        lambda ai: ai.classify.map(["one", "two"], ["a", "b"]),
        lambda ai: ai.embed.map(["one", "two"]),
        lambda ai: ai.sample.map(
            ["one", "two"], n=1, instructions="Questions", model="fixture:examples-v1"
        ),
        lambda ai: ai.extract.map(["one", "two"], int, instructions="All numbers"),
    ],
)
def test_each_stage_preflights_the_whole_map_including_retries(run):
    ai = AI(**SETTINGS, retries=1, max_requests=3)
    with pytest.raises(BudgetExceeded, match="request"):
        run(ai)
    assert ai.stats.calls == 0


def test_prompt_contexts_do_not_cross_during_nested_decisions():
    class Notice(BaseModel):
        subject: str
        agreed: bool = Field(description="Agreed?")

    ai = AI(**SETTINGS, field_inputs={"Notice.agreed": ["context"]})
    results = ai.prompt.map(["I'll help.", "No."], Notice, instructions="Summarize").outputs()
    assert [row.agreed for row in results] == [True, False]
    assert ai.stats.calls == 4


def test_mapped_prompt_reuses_the_same_requests_as_single_calls():
    ai = AI(**SETTINGS, max_requests=2)
    assert ai.prompt("Agreed?", bool, context="yes")
    assert ai.prompt.map(["yes", "no", "yes"], bool, instructions="Agreed?").outputs() == [
        True,
        False,
        True,
    ]
    assert ai.stats.calls == 2 and ai.stats.hits == 1


def test_cached_low_confidence_reserves_fallback_before_other_misses():
    ai = AI(**SETTINGS, max_requests=2)
    choices = ["billing", "support"]
    ai.classify("unsure billing", choices)
    with pytest.raises(BudgetExceeded):
        ai.classify.map(
            ["other", "unsure billing"],
            choices,
            fallback="fixture:local-routing-v3",
            min_confidence=0.8,
            retry_uncertain=True,
        )
    assert ai.stats.calls == 1


def test_keys_stay_out_of_requests_and_cache_identity():
    ai = AI(**SETTINGS, require_redaction=True)
    teams = ["billing", "security"]
    messages = {"pat@example.com": "Security review", 41: "Billing question"}
    owners = ai.classify.map(messages, teams)
    assert list(owners.items()) == [("pat@example.com", "security"), (41, "billing")]
    assert ai.classify.map({42: "Billing question"}, teams) == {42: "billing"}
    assert ai.stats.calls == 2 and ai.stats.hits == 1


def test_keyed_map_preflights_rows():
    ai = AI(**SETTINGS, max_rows=1)
    with pytest.raises(BudgetExceeded, match="row limit"):
        ai.classify.map({41: "billing", 42: "billing"}, ["billing", "other"])
    assert ai.stats.calls == 0
