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
    job = marked.get_implicit_global_asset_job_def()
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
