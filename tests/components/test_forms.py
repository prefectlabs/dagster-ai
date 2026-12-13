from pathlib import Path

import pytest
import yaml
from dagster.components.resolved.form_schema import split_form_schema

from .registry import COMPONENTS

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
    examples = [
        yaml.safe_load(code) for code in re.findall(r"```yaml\n(.*?)```", guide.read_text(), re.S)
    ]
    assert examples == sorted(
        [{"type": f"dagster_ai.{c.__name__}", "attributes": c.example} for c in COMPONENTS],
        key=lambda e: e["type"],
    )
