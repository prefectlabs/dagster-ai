from pathlib import Path

import pytest
import yaml
from dagster.components.resolved.form_schema import split_form_schema

from .registry import COMPONENTS

pytestmark = pytest.mark.usefixtures("test_bindings")


DEFS = Path(__file__).parents[2] / "example/src/customer_intelligence/ai_defs"


@pytest.mark.parametrize("component", COMPONENTS)
def test_editor_identity_and_resource(component):
    raw = component.get_model_cls().model_json_schema()
    schema, ui = split_form_schema(raw)
    assert raw["x-app-managed"] is True
    assert schema["title"] == component.operation()
    assert "asset_key" in schema["required"]
    assert schema["properties"]["asset_key"]["x-app-id-source"] is True
    assert schema["properties"]["resource_key"]["default"] == "ai"
    assert ui["resource_key"]["ui:advanced"] is True
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize("component", COMPONENTS)
def test_form_save_and_reopen(component):
    form = component.get_model_cls()
    saved = form.model_validate(component.example).model_dump_json()
    loaded = form.model_validate_json(saved).model_dump()
    assert component.resolve_from_dict(loaded) == component(**component.example)


@pytest.mark.parametrize("component", COMPONENTS)
def test_demo_yaml_resolves_like_python(component):
    path = DEFS / component.operation().lower() / "defs.yaml"
    data = yaml.safe_load(path.read_text())
    assert data["attributes"] == component.example
    assert data["type"] == f"dagster_ai.{component.__name__}"
    assert component.resolve_from_dict(data["attributes"]) == component(**data["attributes"])


def test_settings_guide_matches_the_runnable_catalog():
    import re

    guide = Path(__file__).parents[2] / "docs/dagster/component-settings.mdx"
    blocks = re.findall(r"```yaml[^\n]*\n(.*?)```", guide.read_text(), re.S)
    examples = [yaml.safe_load(block) for block in blocks]
    assert examples == sorted(
        [{"type": f"dagster_ai.{c.__name__}", "attributes": c.example} for c in COMPONENTS],
        key=lambda e: e["type"],
    )


def test_search_recipe_labels_and_embeds_the_same_tickets(run_component):
    import re

    from dagster_ai import AI, EmbedComponent, LabelComponent

    guide = Path(__file__).parents[2] / "docs/recipes/component-search.mdx"
    blocks = re.findall(r"```yaml[^\n]*\n(.*?)```", guide.read_text(), re.S)
    examples = [yaml.safe_load(block) for block in blocks]
    tickets = [
        {"question": "Does pricing include a security review?"},
        {"question": "Where can I see my billing history?"},
    ]
    ai = AI(decision_model="fixture:decisions-v1", embedding_model="fixture:tickets-v1")
    labels, embeddings = examples
    assert labels["type"] == "dagster_ai.LabelComponent"
    assert embeddings["type"] == "dagster_ai.EmbedComponent"
    topics, _ = run_component(LabelComponent.resolve_from_dict(labels["attributes"]), ai, tickets)
    rows, _ = run_component(EmbedComponent.resolve_from_dict(embeddings["attributes"]), ai, tickets)
    assert [row["topics"] for row in topics] == [["pricing", "security"], ["billing"]]
    query = ai.embed("past invoices", input_type="query")
    assert all(row["space"] == query.space for row in rows)
    scores = [
        sum(a * b for a, b in zip(query.values, row["embedding"], strict=True)) for row in rows
    ]
    assert scores[1] > scores[0]
