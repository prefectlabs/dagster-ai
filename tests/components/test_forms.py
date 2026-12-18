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


def test_operation_and_welcome_component_examples():
    """Resolve the YAML readers can copy from the first example on each guide."""
    import re

    root = Path(__file__).parents[2] / "docs"
    examples = {f"dagster_ai.{c.__name__}": c for c in COMPONENTS}
    overview = (root / "functions/overview.mdx").read_text()
    routes = re.findall(r"^\| \[`(\w+)`\]\(/([^)]+)\)", overview, re.M)
    seen = set()
    for operation, route in [*routes, ("classify", "welcome")]:
        text = (root / f"{route}.mdx").read_text()
        configs = re.findall(r"```yaml Dagster Component\n(.*?)```", text, re.S)
        kind = f"dagster_ai.{operation.capitalize()}Component"
        if kind not in examples:
            assert not configs
            continue
        [source] = configs
        data = yaml.safe_load(source)
        assert data["type"] == kind
        attrs = data["attributes"]
        cls = examples[kind]
        assert cls.resolve_from_dict(attrs) == cls(**attrs)
        if route != "welcome":
            assert f"def {attrs['asset_key']}(" in text
            seen.add(kind)
    assert seen == set(examples)


@pytest.mark.parametrize(
    ("route", "sample"),
    [
        ("functions/classify", "I was charged twice."),
        ("functions/decide", "I’ll send it tomorrow."),
        ("functions/label", "Can you send pricing and security information?"),
        ("functions/score", "Outage in all regions"),
        ("functions/cast", "three hundred dollars"),
        ("functions/summarize", "My export is empty. I tried it twice."),
        ("functions/redact", "Write to me at pat@example.com."),
        ("functions/prompt", "Exports are delayed. We expect a fix by noon."),
        ("modeling/embeddings", "Where can I see my billing history?"),
        ("functions/generate", None),
        ("modeling/fields", "Alex: I’ll send the report by Friday."),
    ],
)
def test_guide_component_matches_python_asset(
    route, sample, example_provider, run_component, monkeypatch
):
    """Materialize the documented Component and call the Python asset on the same data."""
    import re
    from types import SimpleNamespace

    from dagster_ai import AI, Source

    page = Path(__file__).parents[2] / f"docs/{route}.mdx"
    group = page.read_text().split("</CodeGroup>")[0]
    [source] = re.findall(r"```yaml Dagster Component\n(.*?)```", group, re.S)
    [code] = re.findall(r"```python Dagster asset\n(.*?)```", group, re.S)
    spec = yaml.safe_load(source)
    attrs = spec["attributes"]
    cls = next(c for c in COMPONENTS if spec["type"] == f"dagster_ai.{c.__name__}")
    component = cls.resolve_from_dict(attrs)
    ns = {"__name__": "guide"}
    exec(compile(code, str(page), "exec"), ns)
    asset = ns[attrs["asset_key"]]
    rows = None
    if "input_column" in attrs:
        rows = [{"id": 1, attrs["input_column"]: sample}]
    elif "output_type" in attrs:
        name = attrs["output_type"]
        registry = SimpleNamespace(SCHEMAS={name: ns[name]})
        monkeypatch.setattr("dagster_ai.components.base.import_module", lambda _: registry)
        rows = [Source(id="call", version="v1", text=sample)]
    data, _ = run_component(component, AI(), rows)
    inputs = {} if rows is None else {attrs["upstream_asset_key"]: rows}
    assert data
    assert data == asset(**inputs, ai=AI())
