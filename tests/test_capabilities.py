"""Agreement between the public API, docs and optional local MCP tools."""

import json
import re
from pathlib import Path

import pytest
import yaml

from dagster_ai import AI, ops

# The scripts live outside the installed package, including in non-editable builds.
with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(Path(__file__).parents[1])
    from scripts.discovery.generate import COMPONENTS, DOCS, INDEX, catalog
    from scripts.discovery.server import describe, discover, validate_component


def test_catalog_tracks_public_operations_and_components():
    published = json.loads(INDEX.read_text(encoding="utf-8"))
    assert published == catalog(), "Regenerate with python scripts/discovery/generate.py"
    entries = published["capabilities"]
    assert set(entries) == set(ops.__all__) == set(discover())
    assert {entry["component"]["type"] for entry in entries.values() if entry["component"]} == set(
        COMPONENTS
    )
    directory = (DOCS / "functions/overview.mdx").read_text(encoding="utf-8")
    for name, entry in entries.items():
        assert callable(getattr(AI.asset, name))
        assert entry["map_over"] == getattr(AI, name).operation.over
        guide = (DOCS / f"{entry['docs'][1:]}.mdx").read_text(encoding="utf-8")
        intro = guide.split("## API reference")[0]
        row = next(line for line in directory.splitlines() if line.startswith(f"| [`{name}`]"))
        supported = entry["component"] is not None
        assert ('<Tab title="Dagster Component">' in intro) == supported, name
        assert (f"](/dagster/component-settings#{name})" in row) == supported, name
        if component := entry["component"]:
            route, anchor = component["docs"][1:].split("#")
            page = (DOCS / f"{route}.mdx").read_text(encoding="utf-8")
            assert f"## {anchor}\n" in page.casefold()


def test_sample_is_the_only_synthetic_data_operation():
    import dagster_ai

    assert "generate" not in discover()
    for source in (dagster_ai, ops, AI, AI.asset):
        assert hasattr(source, "sample")
        assert not hasattr(source, "generate")
    assert not hasattr(dagster_ai, "GenerateComponent")
    assert describe("sample")["component"]["type"] == "dagster_ai.SampleComponent"
    assert "vary_by" in describe("sample")["component"]["optional"]


def test_discovery_preserves_differences_between_calls_and_components():
    assert set(discover("AI.sentiment")) == {"sentiment"}
    assert describe("sentiment")["alternate"] == "str → float"
    assert describe("classify")["result"] == "T"
    assert describe("classify")["component"]["mode"] == "column"
    assert describe("sample")["map_over"] == "context"
    assert "output_type" in describe("extract")["component"]["required"]
    for name in ("sentiment", "rank"):
        assert describe(name)["component"] is None
        assert not validate_component(
            {"type": f"dagster_ai.{name.capitalize()}Component", "attributes": {}}
        )["valid"]


@pytest.mark.parametrize("name", COMPONENTS)
def test_validation_accepts_scaffolds_and_rejects_unknown_fields(name):
    attributes = COMPONENTS[name].example
    assert validate_component({"type": name, "attributes": attributes})["valid"]
    assert not validate_component({"type": name, "attributes": {**attributes, "typo": 123}})[
        "valid"
    ]


def test_validation_applies_native_rules_without_resolving_resources():
    duplicate = {**COMPONENTS["dagster_ai.ClassifyComponent"].example, "choices": ["x", "x"]}
    assert not validate_component(
        {"type": "dagster_ai.ClassifyComponent", "attributes": duplicate}
    )["valid"]
    assert not validate_component(
        {
            "type": "dagster_ai.SampleComponent",
            "attributes": {"asset_key": "samples", "n": 0, "instructions": "Draft questions"},
        }
    )["valid"]
    assert not validate_component({"type": "arbitrary.ProjectComponent", "attributes": {}})["valid"]


def test_validator_accepts_documented_components():
    seen = set()
    for page in DOCS.rglob("*.mdx"):
        text = page.read_text(encoding="utf-8")
        for block in re.findall(r"^```yaml[^\n]*\n(.*?)^```$", text, re.MULTILINE | re.DOTALL):
            if not any(line.startswith("type: dagster_ai.") for line in block.splitlines()):
                continue
            for config in yaml.safe_load_all(block):
                result = validate_component(config)
                assert result["valid"], (page, result)
                seen.add(config["type"])
    assert seen == set(COMPONENTS)
