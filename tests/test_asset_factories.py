from inspect import signature

import dagster as dg
import pytest
from model_doubles import Decisions

from dagster_ai import AI, MapResults, Source, classify
from dagster_ai.asset_factories import AssetFactories
from dagster_ai.operations import Operation

pytestmark = pytest.mark.usefixtures("test_bindings")


MODEL = "fixture:decisions-v1"


def test_namespace_covers_every_operation():
    assert not callable(AI.asset)
    assert not hasattr(AI.asset, "fn")
    operations = {k: v for k, v in vars(AI).items() if isinstance(v, Operation)}
    assert operations.keys() == vars(AI.asset).keys() == AssetFactories.__annotations__.keys()
    for name, operation in operations.items():
        factory = getattr(AI.asset, name)
        for call, public in [(factory, operation.single), (factory.map, operation.mapped)]:
            sig = signature(call)
            assert sig.return_annotation is dg.AssetsDefinition
            assert sig.parameters["name"].kind == sig.parameters["name"].KEYWORD_ONLY
            for key, param in public.parameters.items():
                if key not in (operation.over, "context", "candidates"):
                    assert sig.parameters[key] == param


def test_flattened_asset_counts_individual_results():
    @dg.asset
    def tickets():
        return {"second": "billing and security", "first": "billing"}

    topics = AI.asset.label.map(tickets, ["billing", "security"], name="topics", flatten=True)
    run = dg.materialize_to_memory([tickets, topics], resources={"ai": AI(decision_model=MODEL)})
    assert run.output_for_node("topics").inputs() == [
        "billing and security",
        "billing and security",
        "billing",
    ]
    assert run.output_for_node("topics").outputs() == ["billing", "security", "billing"]
    metadata = run.asset_materializations_for_node("topics")[0].metadata
    assert metadata["ai/inputs"].value == 2
    assert metadata["ai/outputs"].value == 3


def test_materialization_resolves_partitioned_inputs_and_preserves_order(monkeypatch):
    calls = []
    invoke = Decisions.invoke

    def record(self, request):
        calls.append(self.revision)
        return invoke(self, request)

    monkeypatch.setattr(Decisions, "invoke", record)
    days = dg.StaticPartitionsDefinition(["today"])

    @dg.asset(key_prefix="support", partitions_def=days)
    def tickets(context):
        return ["security", "billing " + context.partition_key]

    teams = ["billing", "security"]
    owners = AI.asset.classify.map(tickets, teams, name="owners", partitions_def=days)
    overall = AI.asset.classify(
        tickets.key, teams, name="overall", partitions_def=days, model="fixture:corrected-v2"
    )

    @dg.asset(partitions_def=days)
    def report(owners: MapResults, overall):
        return owners.outputs(), overall

    ai = AI(models=[MODEL])
    defs = dg.Definitions(assets=[tickets, owners, overall, report], resources={"ai": ai})
    dg.Definitions.validate_loadable(defs)
    assert owners.dependency_keys == overall.dependency_keys == {tickets.key}
    assert calls == []
    run = dg.materialize_to_memory(
        [tickets, owners, overall, report], resources={"ai": ai}, partition_key="today"
    )
    assert sorted(calls) == ["corrected-v2", "decisions-v1", "decisions-v1"]
    assert run.output_for_node("report") == (
        ["security", "billing"],
        classify(["security", "billing today"], teams, model=MODEL),
    )
    for name, count in [("owners", 2), ("overall", 1)]:
        meta = run.asset_materializations_for_node(name)[0].metadata
        assert meta["ai/inputs"].value == meta["ai/model_calls"].value == count
        assert meta["ai/operations"].value == "classify"


def test_prompt_maps_over_redacted_outputs():
    @dg.asset
    def messages():
        return ["pat@example.com", "hello"]

    cleaned = AI.asset.redact.map(messages, name="cleaned")
    notes = AI.asset.prompt.map(cleaned, instructions="Summarize", name="notes")
    ai = AI(generator="test")
    run = dg.materialize_to_memory([messages, cleaned, notes], resources={"ai": ai})
    assert run.output_for_node("cleaned").inputs() == ["pat@example.com", "hello"]
    assert run.output_for_node("notes").inputs() == ["[EMAIL]", "hello"]
    assert run.output_for_node("notes") == ai.prompt.map(
        ["[EMAIL]", "hello"], instructions="Summarize"
    )


def test_mapped_extraction_keeps_empty_groups_and_uses_the_resource_model():
    @dg.asset
    def receipts():
        return [
            Source(id="a", version="1", text="Paid $50 and $6 tax."),
            Source(id="b", version="1", text="Payment pending."),
            Source(id="c", version="1", text="Paid $12."),
        ]

    amounts = AI.asset.extract(receipts, float, instructions="Monetary amounts", name="amounts")
    grouped = AI.asset.extract.map(receipts, float, instructions="Monetary amounts", name="grouped")
    run = dg.materialize_to_memory(
        [receipts, amounts, grouped],
        resources={"ai": AI(llm="fixture:text-v1")},
    )
    assert run.output_for_node("amounts") == [50.0, 6.0, 12.0]
    assert run.output_for_node("grouped").outputs() == [[50.0, 6.0], [], [12.0]]


def test_prompt_can_run_without_upstream_asset():
    note = AI.asset.prompt(instructions="Write a greeting", name="note")
    assert not note.dependency_keys
    ai = AI(generator="test")
    run = dg.materialize_to_memory([note], resources={"ai": ai})
    assert run.output_for_node("note") == ai.prompt("Write a greeting")


def test_prompt_assets_take_context_and_mapped_data_from_upstream():
    @dg.asset
    def topics():
        return ["billing", "exports"]

    @dg.asset
    def audience():
        return "customers"

    note = AI.asset.prompt("Write a greeting", context=audience, name="note")
    notes = AI.asset.prompt.map(
        topics, instructions="Write a greeting", context=audience, name="notes"
    )
    assert note.dependency_keys == {audience.key}
    assert notes.dependency_keys == {topics.key, audience.key}
    run = dg.materialize_to_memory(
        [topics, audience, note, notes], resources={"ai": AI(generator="test")}
    )
    assert run.output_for_node("notes").inputs() == ["billing", "exports"]


def test_eager_calls_preserve_collection_semantics():
    teams = ["billing", "security"]
    tickets = ["security", "billing"]
    for call in (AI.classify, AI().classify, classify):
        assert call(tickets, teams, model=MODEL) in teams
        assert call.map(tickets, teams, model=MODEL).outputs() == tickets


def test_operation_description_is_not_consumed_as_asset_configuration():
    boxes = AI.asset.locate("images", description="a bicycle", name="boxes")
    assert boxes.descriptions_by_key.get(boxes.key) != "a bicycle"
