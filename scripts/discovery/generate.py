"""Build the operation index from the public API, reference cards, and Components."""

import inspect
import json
import re
from pathlib import Path

import dagster_ai
from dagster_ai import AI
from dagster_ai.components.base import ColumnAsset, ValueAsset
from dagster_ai.routing import OPERATIONS

DOCS = Path(__file__).resolve().parents[2] / "docs"
INDEX = DOCS / "capabilities.json"

COMPONENTS = {
    f"dagster_ai.{name}": getattr(dagster_ai, name)
    for name in dagster_ai.__all__
    if name.endswith("Component")
}


def component_info(name):
    component_type = f"dagster_ai.{name.capitalize()}Component"
    component = COMPONENTS[component_type]
    if issubclass(component, ColumnAsset):
        mode = "column"
    elif issubclass(component, ValueAsset):
        mode = "one input or a collection"
    elif component is dagster_ai.RankComponent:
        mode = "ranked rows"
    elif component is dagster_ai.ExtractComponent:
        mode = "versioned sources"
    elif component is dagster_ai.SampleComponent:
        mode = "batch without an upstream asset"
    else:
        raise ValueError(f"Document the input shape of {component_type}")
    schema = component.model_json_schema()
    return {
        "type": component_type,
        "mode": mode,
        "summary": component.__doc__,
        "required": schema.get("required", []),
        "optional": sorted(set(schema["properties"]) - set(schema.get("required", []))),
        "docs": f"/dagster/component-settings#{name}",
    }


def operation_info(name, route):
    operation = getattr(AI, name)
    sig = inspect.signature(operation)
    # The operation cards give the result types for overloaded calls. Keep parameter
    # names and defaults from the runtime signature, independent of Python's repr of types.
    parameters = [p.replace(annotation=p.empty) for p in sig.parameters.values()]
    sig = sig.replace(parameters=parameters, return_annotation=sig.empty)
    page = (DOCS / f"{route.lstrip('/')}.mdx").read_text(encoding="utf-8")
    card = page.split("<OperationCard", 1)[1].split("\n>", 1)[0]
    fields = dict(re.findall(r'^\s*(signature|alternate|model)="([^"]+)"', card, re.M))
    summary = re.search(rf"^`ai\.{name}` .+?\.(?=\s|$)", page, re.M)
    inputs = dict(re.findall(r'<ParamField body="(\w+)" type="([^"]+)"', page))
    over = operation.operation.over
    if not summary:
        raise ValueError(f"Missing operation summary on {route}")
    aliases = [f"AI.{name}", f"dagster_ai.ops.{name}"]
    if name in dagster_ai.__all__:
        aliases.append(f"dagster_ai.{name}")
    entry = {
        "kind": "operation",
        "aliases": aliases,
        "signature": f"ai.{name}{sig}".replace("<class 'str'>", "str"),
        "summary": summary.group().replace("`", ""),
        # Generative operations take data only when mapped.
        "unit": inputs.get(over, "object"),
        "result": fields["signature"].split(" → ")[1],
        "model": fields["model"],
        "map_over": over,
        "asset": f"AI.asset.{name}",
        "docs": route,
        "component": component_info(name),
    }
    if "alternate" in fields:
        entry["alternate"] = fields["alternate"]
    return entry


def catalog():
    overview = (DOCS / "functions/overview.mdx").read_text(encoding="utf-8")
    routes = dict(re.findall(r"^\| \[`(\w+)`\]\((/[^)]+)\)", overview, re.M))
    return {
        "schema_version": 1,
        "library": "dagster-ai",
        "capabilities": {name: operation_info(name, routes[name]) for name in sorted(OPERATIONS)},
    }


if __name__ == "__main__":
    INDEX.write_text(json.dumps(catalog(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
