"""Exercise the first pipeline with an offline provider and a persistent Dagster instance."""

import ast
import runpy
from pathlib import Path

import dagster as dg
import pytest

ROOT = Path(__file__).parents[1]
EXAMPLE = ROOT / "example"
pytestmark = pytest.mark.usefixtures("example_provider")


def test_saved_results_survive_an_instruction_change(tmp_path, capsys):
    runpy.run_path(str(EXAMPLE / "support_ticket.py"), run_name="__main__")
    output = capsys.readouterr().out
    guide = (ROOT / "docs/start/pipeline.mdx").read_text()
    assert f"```text Output\n{output}```" in guide
    ticket = ast.literal_eval(output)
    assert ticket == {"team": "Billing", "orders": [4821], "summary": "Duplicate charge"}

    path = EXAMPLE / "support_ticket_assets.py"
    defs = runpy.run_path(str(path))["defs"]
    dg.Definitions.validate_loadable(defs)
    with dg.DagsterInstance.get() as instance:
        initial = dg.materialize(defs.assets, resources=defs.resources, instance=instance)
        assert initial.output_for_node("support_ticket") == ticket
        assert "sam@example.com" not in initial.output_for_node("redact")
        for name in ("redact", "team", "orders", "summary"):
            [event] = initial.asset_materializations_for_node(name)
            assert event.metadata["ai/model_calls"].value == (0 if name == "redact" else 1)
            assert "ai/elapsed_ms" in event.metadata

    # Reload the edited definitions and reopen the same Dagster instance.
    edited = tmp_path / path.name
    edited.write_text(
        path.read_text().replace(
            "Use a short issue title", "Write one sentence that includes the order number."
        )
    )
    updated = runpy.run_path(str(edited))["defs"]
    with dg.DagsterInstance.get() as instance:
        refresh = dg.materialize(
            updated.assets,
            resources=updated.resources,
            instance=instance,
            selection=["summary", "support_ticket"],
        )
        assert [
            event.asset_key.to_user_string() for event in refresh.get_asset_materialization_events()
        ] == ["summary", "support_ticket"]
        [summary] = refresh.asset_materializations_for_node("summary")
        assert summary.metadata["ai/model_calls"].value == 1
        revised = refresh.output_for_node("support_ticket")
        assert revised == {**ticket, "summary": "I was charged twice for order #4821."}
        history = instance.fetch_materializations(dg.AssetKey("support_ticket"), limit=2)
        assert [
            record.asset_materialization.metadata["Ticket"].value for record in history.records
        ] == [revised, ticket]
