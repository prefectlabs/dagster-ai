import json
from pathlib import Path

import pytest

from dagster_ai.signatures import SentimentMode

from .registry import COMPONENTS

SNIPPET = Path(__file__).parents[2] / "docs/snippets/component-keys.mdx"
TYPES = {
    str: "string",
    int: "integer",
    bool: "boolean",
    list[str]: "list of strings",
    float | None: "number | null",
    int | None: "integer | null",
    list[float]: "list of numbers",
    SentimentMode: "label | binary | score",
}


def read_table(name):
    """Read the data used by the MDX renderer without requiring Node in Python CI."""
    source = SNIPPET.read_text().split(f"const {name} = ", 1)[1]
    return json.JSONDecoder().raw_decode(source)[0]


def test_component_inventory():
    assert set(read_table("components")) == {cls.operation().lower() for cls in COMPONENTS}


@pytest.mark.parametrize("component", COMPONENTS)
def test_component_key_docs(component):
    groups = read_table("groups")
    kind, names = read_table("components")[component.operation().lower()]
    assert kind == f"dagster_ai.{component.__name__}"

    rows = [row for name in names for row in groups[name]]
    fields = component.model_fields
    assert len(rows) == len(fields)
    assert {row[0] for row in rows} == set(fields)
    required = {name for name, field in fields.items() if field.is_required()}
    assert {row[0] for row in rows[: len(required)]} == required
    for key, data_type, default, description in rows:
        field = fields[key]
        assert data_type == TYPES[field.annotation], key
        expected = "required" if field.is_required() else field.default
        assert json.dumps(default) == json.dumps(expected), key
        assert description.strip(), key
