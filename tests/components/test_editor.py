"""Exercise local Dagster's persisted app-managed component path, including a reload."""

import sys
from types import ModuleType

import dagster as dg
import pytest
import yaml
from dagster._core.definitions.definitions_load_context import (
    DefinitionsLoadContext,
    DefinitionsLoadType,
)
from dagster._core.storage.defs_state.base import set_defs_state_storage
from dagster.components.component.app_managed_state import (
    AppManagedComponentEntry,
    get_app_managed_component_ids,
    read_app_managed_component_entry,
    write_app_managed_component_entry,
)
from dagster.components.core.component_tree import ComponentTreeException
from dagster.components.scaffold.scaffold import get_scaffolder

from dagster_ai import ConfigurationError, LabelComponent

from .registry import COMPONENTS, DEMO, SPECIALIZED

pytestmark = pytest.mark.usefixtures("example_provider")


LOCATION = "customer_intelligence"


@pytest.fixture
def editor(tmp_path, monkeypatch):
    # No YAML definitions here. The only components in the tree come from the instance.
    package = tmp_path / "editor"
    package.mkdir()
    init = package / "__init__.py"
    init.touch()
    module = ModuleType(f"{LOCATION}.editor")
    module.__file__ = str(init)
    module.__path__ = [str(package)]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("DAGSTER_HOME", str(tmp_path))
    (tmp_path / "dagster.yaml").write_text("telemetry:\n  enabled: false\n")
    with dg.DagsterInstance.local_temp(str(tmp_path)) as instance:
        storage = instance.defs_state_storage

        def save(component, **overrides):
            data = component.example | overrides
            key = data["asset_key"]
            attributes = yaml.safe_dump(data, sort_keys=False)
            entry = AppManagedComponentEntry(
                component_type=f"dagster_ai.{component.__name__}", attributes=attributes
            )
            write_app_managed_component_entry(storage, LOCATION, key, entry)
            assert read_app_managed_component_entry(storage, LOCATION, key) == entry

        def load():
            with (
                set_defs_state_storage(storage),
                DefinitionsLoadContext.scoped(
                    DefinitionsLoadContext(DefinitionsLoadType.INITIALIZATION)
                ),
            ):
                tree = dg.ComponentTree(
                    defs_module=module, project_root=tmp_path, code_location_name=LOCATION
                )
                return tree.build_defs()

        yield instance, save, load


def test_saved_catalog_and_edited_labels(editor):
    from customer_intelligence import catalog

    instance, save, load = editor
    for component in DEMO:
        save(component)
    keys = {c.example["asset_key"] for c in DEMO}
    assert len(keys) == len(DEMO)
    assert get_app_managed_component_ids(instance.defs_state_storage, LOCATION) == keys
    assets = list(load().assets)
    assert {d.key.to_user_string() for d in assets} == keys
    upstream = [
        catalog.inbox,
        catalog.incidents,
        catalog.replies,
        catalog.reviews,
        catalog.charges,
        catalog.vendors,
        catalog.survey,
        catalog.call_notes,
    ]
    settings = dict(
        resources={"ai": catalog.client(), "inbox_io": catalog.Inbox()}, instance=instance
    )
    downstream = [catalog.assigned_promises, catalog.search_index]
    first = dg.materialize([*upstream, *assets, *downstream], **settings)
    assert first.success
    assert first.output_for_node("ticket_topics")[1]["topics"] == ["pricing", "security"]
    assert [row["tone"] for row in first.output_for_node("review_tone")] == ["positive", "negative"]
    assert first.output_for_node("incident_queue")[0]["report"].startswith("Outage")
    matched = first.output_for_node("matched_charges")
    assert [row["vendor_id"] for row in matched] == [2, 3, None]
    promise = first.output_for_node("promises")[0]
    assigned = first.output_for_node("assigned_promises")[0]
    assert assigned.team == "security"
    assert assigned.model_dump(exclude={"team"}) == promise.model_dump()
    assert "billing history" in catalog.search("past invoices")[0]

    save(LabelComponent, labels=["billing", "security"])
    refreshed = dg.materialize(
        [*upstream, *load().assets, *downstream],
        selection=["ticket_topics", "search_index"],
        **settings,
    )
    assert refreshed.output_for_node("ticket_topics")[1]["topics"] == ["security"]
    assert {e.asset_key.to_user_string() for e in refreshed.get_asset_materialization_events()} == {
        "ticket_topics",
        "search_index",
    }
    assert "billing history" in catalog.search("past invoices")[0]


def test_editor_loads_specialized_components(editor):
    _, save, load = editor
    for component in SPECIALIZED:
        save(component)
    keys = {c.example["asset_key"] for c in SPECIALIZED}
    assert {d.key.to_user_string() for d in load().assets} == keys


@pytest.mark.parametrize("component", COMPONENTS)
def test_scaffold_uses_form_example(tmp_path, component):
    name = f"dagster_ai.{component.__name__}"
    request = dg.ScaffoldRequest(
        type_name=name,
        target_path=tmp_path / name,
        scaffold_format="yaml",
        project_root=tmp_path,
        params=None,
    )
    get_scaffolder(component).scaffold(request)
    data = yaml.safe_load((request.target_path / "defs.yaml").read_text())
    assert data == {"type": name, "attributes": component.example}


@pytest.mark.parametrize("field", ["output_type", "partitions"])
def test_editor_never_resolves_legacy_import_paths(editor, field):
    from dagster_ai import ExtractComponent

    _, save, load = editor
    # These names are valid for the checked-in demo YAML, but unregistered for the UI.
    legacy = {
        "output_type": "customer_intelligence.models.Commitment",
        "partitions": "customer_intelligence.sources.accounts",
    }
    save(ExtractComponent, **{field: legacy[field]})
    with pytest.raises(ComponentTreeException) as error:
        load()
    cause = error.value.__cause__
    assert isinstance(cause, ConfigurationError)
    assert "Unknown" in str(cause)
