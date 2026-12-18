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
    classes = {f"dagster_ai.{c.__name__}": c for c in COMPONENTS}
    assert [e["type"] for e in examples] == sorted(classes)
    for example in examples:
        cls = classes[example["type"]]
        # A guide may spell out a default explicitly, e.g. result_type: str.
        assert cls.resolve_from_dict(example["attributes"]) == cls(**cls.example)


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
        configs = re.findall(
            r'<Tab title="Dagster Component">\s*```yaml inline\n(.*?)```', text, re.S
        )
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
            seen.add(kind)
    assert seen == set(examples)


@pytest.mark.parametrize(
    ("route", "upstream", "sample", "name"),
    [
        ("functions/classify", "ticket", "I was charged twice.", "team"),
        ("functions/decide", "reply", "I’ll send it tomorrow.", "agreed"),
        ("functions/label", "message", "Can you send pricing and security information?", "matches"),
        ("functions/score", "report", "Outage in all regions", "severity"),
        ("functions/cast", "response", "three hundred dollars", "amount"),
        ("functions/summarize", "ticket", "My export is empty. I tried it twice.", "summary"),
        ("functions/redact", "ticket", "Write to me at pat@example.com.", "clean"),
        ("functions/prompt", "email", "Exports are delayed. We expect a fix by noon.", "subject"),
        ("modeling/embeddings", "ticket", "Where can I see my billing history?", "vector"),
        (
            "functions/generate",
            "email",
            "Exports are delayed. We expect a fix by noon.",
            "subjects",
        ),
        ("modeling/fields", "receipt", "Order 14 cost $300 with a $20 refund.", "amounts"),
    ],
)
def test_guide_operation_tabs(
    route, upstream, sample, name, example_provider, run_component, monkeypatch
):
    """Materialize both Dagster examples and compare their outputs where the inputs match."""
    import re
    from types import SimpleNamespace

    import dagster as dg
    from customer_intelligence.models import Commitment

    from dagster_ai import AI, Source

    page = Path(__file__).parents[2] / f"docs/{route}.mdx"
    group = page.read_text().split("<Tabs sync={false}>", 1)[1].split("</Tabs>", 1)[0]
    assert re.findall(r'<Tab title="([^"]+)">', group) == [
        "Python",
        "Dagster asset",
        "Dagster Component",
    ]
    python, code, source = re.findall(r"```(?:python|yaml) inline[^\n]*\n(.*?)```", group, re.S)
    standalone = {}
    exec(compile(python, str(page), "exec"), standalone)
    ns = {}
    exec(compile(code, str(page), "exec"), ns)

    @dg.asset(name=upstream)
    def input_asset():
        return sample

    asset = ns[name]
    assert asset.dependency_keys == {input_asset.key}
    result = dg.materialize_to_memory([input_asset, asset], resources={"ai": AI()})
    value = result.output_for_node(name)
    assert value == standalone[name]

    spec = yaml.safe_load(source)
    attrs = spec["attributes"]
    cls = next(c for c in COMPONENTS if spec["type"] == f"dagster_ai.{c.__name__}")
    component = cls.resolve_from_dict(attrs)
    if route == "modeling/fields":
        # The Component extracts records from versioned sources, not amounts from a receipt.
        registry = SimpleNamespace(SCHEMAS={"Commitment": Commitment})
        monkeypatch.setattr("dagster_ai.components.base.import_module", lambda _: registry)
        call = Source(id="call", version="v1", text="Alex: I’ll send the report by Friday.")
        records, _ = run_component(component, AI(), [call])
        [record] = records
        assert record.owner == "Alex" and record.evidence.verify(call)
    elif route == "functions/generate":
        # The Component contains the context in its instructions and has no upstream asset.
        subjects, _ = run_component(component, AI())
        assert len(subjects) == attrs["n"] == len(value)
        assert all(isinstance(subject, str) and subject for subject in subjects)
    else:
        rows = [{"id": 1, component.input_column: sample}]
        data, _ = run_component(component, AI(), rows)
        [row] = data
        if route == "modeling/embeddings":
            assert row[component.output_column] == value.values
            assert row[component.space_column] == value.space
        else:
            assert row[component.output_column] == value
