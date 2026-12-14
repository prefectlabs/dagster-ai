from inspect import signature

import dagster as dg

from dagster_ai import AI
from dagster_ai.assets import with_ai_kinds


def kinds(defs):
    return {
        spec.key.to_user_string(): spec.kinds
        for asset in defs.assets
        if isinstance(asset, dg.AssetsDefinition)
        for spec in asset.specs
    }


def test_mark_only_users_of_real_ai_resources():
    @dg.asset(kinds={"python", "redact"})
    def cleaned(models: AI):
        return models.redact("pat@example.com")

    @dg.asset(required_resource_keys={"ai"})
    def downstream(cleaned):
        return cleaned

    @dg.asset_check(asset=downstream)
    def safe(downstream):
        return dg.AssetCheckResult(passed=downstream == "[EMAIL]")

    defs = dg.Definitions(
        assets=[cleaned, downstream, dg.SourceAsset("external")],
        asset_checks=[safe],
        resources={"models": AI(), "ai": "unrelated"},
    )
    marked = with_ai_kinds(defs)
    dg.Definitions.validate_loadable(marked)
    assert kinds(defs)["cleaned"] == {"python", "redact"}
    assert kinds(marked) == {"cleaned": {"AI", "python", "redact"}, "downstream": set()}
    assert kinds(with_ai_kinds(marked)) == kinds(marked)
    assert dg.AssetKey("external") in marked.resolve_asset_graph().get_all_asset_keys()
    job = marked.resolve_implicit_global_asset_job_def()
    result = job.execute_in_process()
    assert result.output_for_node("downstream") == "[EMAIL]"
    assert result.get_asset_check_evaluations()[0].passed


def test_preserve_existing_kinds_and_multi_asset_dependencies():
    @dg.multi_asset(
        specs=[dg.AssetSpec("first", kinds={"a", "b", "c"}), dg.AssetSpec("second")],
        required_resource_keys={"client"},
    )
    def pair(context):
        yield dg.MaterializeResult(asset_key="first")
        yield dg.MaterializeResult(asset_key="second")

    result = with_ai_kinds(dg.Definitions(assets=[pair], resources={"client": AI()}))
    assert kinds(result) == {"first": {"a", "b", "c"}, "second": {"AI"}}


def test_local_client_is_invisible_at_definition_time():
    @dg.asset
    def local():
        return AI().redact("pat@example.com")

    defs = dg.Definitions(assets=[local], resources={"ai": AI()})
    assert with_ai_kinds(defs) is defs


def test_ai_asset_exposes_native_dagster_options():
    assert signature(AI.asset) == signature(dg.asset)


def test_ai_asset_counts_unique_kinds_across_tags_and_options():
    tags = {"dagster/kind/python": "", "dagster/kind/label": ""}

    @AI.asset(tags=tags, kinds={"duckdb"})
    def full():
        return []

    @AI.asset(tags=tags, kinds={"python"})
    def overlap():
        return []

    defs = dg.Definitions(assets=[full, overlap])
    dg.Definitions.validate_loadable(defs)
    assert kinds(defs) == {
        "full": {"python", "label", "duckdb"},
        "overlap": {"python", "label", "AI"},
    }


def test_ai_asset_marks_lineage_before_materialization_and_keeps_native_metadata():
    @dg.asset
    def tickets(models: AI):
        return models.redact.map(["Can I download my billing history?"])

    @AI.asset
    def topics(tickets, models: AI):
        return models.label.map(tickets, ["billing", "security"])

    existing = {"python", "label"}

    @AI.asset(kinds=existing, group_name="support", tags={"team": "service"})
    def more_topics(tickets, models: AI):
        return models.label.map(tickets, ["billing", "security"])

    defs = dg.Definitions(
        assets=[tickets, topics, more_topics],
        resources={"models": AI(decision_model="fixture:decisions-v1")},
    )
    dg.Definitions.validate_loadable(defs)
    assert kinds(defs) == {
        "tickets": set(),
        "topics": {"AI"},
        "more_topics": {"python", "label", "AI"},
    }
    assert existing == {"python", "label"}
    assert more_topics.group_names_by_key[more_topics.key] == "support"
    assert more_topics.tags_by_key[more_topics.key]["team"] == "service"

    result = defs.resolve_implicit_global_asset_job_def().execute_in_process()
    assert (
        result.asset_materializations_for_node("tickets")[0].metadata["ai/operations"].value
        == "redact"
    )
    for name in ("topics", "more_topics"):
        assert result.output_for_node(name) == [["billing"]]
        metadata = result.asset_materializations_for_node(name)[0].metadata
        assert metadata["ai/operations"].value == "label"
        assert metadata["ai/generation_calls"].value == 0


def test_ai_asset_works_with_local_clients_and_respects_full_kind_slots():
    @AI.asset()
    def local():
        return AI().redact("pat@example.com")

    @AI.asset(kinds={"a", "b", "c"})
    def full(local):
        return local

    assert kinds(dg.Definitions(assets=[local, full])) == {"local": {"AI"}, "full": {"a", "b", "c"}}
    result = dg.materialize_to_memory([local, full])
    assert result.output_for_node("full") == "[EMAIL]"
