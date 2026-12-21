"""Read-only local discovery over stdio. Only checked-in Component types are trusted."""

import json
from typing import Any

from pydantic import ValidationError

from dagster_ai import ConfigurationError
from scripts.discovery.generate import COMPONENTS, INDEX

CAPABILITIES = json.loads(INDEX.read_text(encoding="utf-8"))["capabilities"]


def discover(query: str = "") -> dict[str, Any]:
    """Find Dagster AI capabilities by name, aliases or keywords. Empty query lists them all."""
    query = query.strip().casefold()
    terms = query.split()
    matches, exact = {}, {}
    for name, entry in CAPABILITIES.items():
        text = " ".join(
            [
                name,
                *entry["aliases"],
                entry["summary"],
                entry["unit"],
                entry["result"],
                entry.get("alternate", ""),
                entry["asset"],
                entry["model"],
                (entry["component"] or {}).get("type", ""),
                (entry["component"] or {}).get("summary", ""),
            ]
        )
        if all(term in text.casefold() for term in terms):
            matches[name] = {
                "kind": entry["kind"],
                "summary": entry["summary"],
                "docs": entry["docs"],
                "component": entry["component"] and entry["component"]["mode"],
            }
            if query in (key.casefold() for key in (name, *entry["aliases"])):
                exact[name] = matches[name]
    return exact or matches


def describe(name: str) -> dict[str, Any]:
    """Show the signature, result and Component support for an exact name from discover."""
    if name not in CAPABILITIES:
        raise ValueError("Unknown capability. Choose a name returned by discover.")
    return CAPABILITIES[name]


def validate_component(component: dict[str, Any]) -> dict[str, Any]:
    """Check one parsed defs.yaml object (type and attributes). Use placeholders for secrets.

    Static attributes only. No project registry lookups, asset builds or model calls.
    """
    if set(component) != {"type", "attributes"} or not isinstance(component["attributes"], dict):
        return {"valid": False, "errors": ["Expected type and attributes."]}
    name = component["type"]
    if not isinstance(name, str) or name not in COMPONENTS:
        return {"valid": False, "errors": ["Unknown Dagster AI Component type."]}
    try:
        COMPONENTS[name].model_validate(component["attributes"])
    except ConfigurationError as exc:
        return {"valid": False, "errors": [str(exc)]}
    except ValidationError as exc:
        errors = [
            f"{'.'.join(map(str, e['loc'])) or 'attributes'}: {e['msg']}"
            for e in exc.errors(include_input=False, include_url=False)
        ]
        return {"valid": False, "errors": errors}
    return {
        "valid": True,
        "scope": "Static attributes only. No project registry lookups, asset builds or model calls.",
    }


if __name__ == "__main__":
    from mcp.server import MCPServer
    from mcp.types import ToolAnnotations

    server = MCPServer("Dagster AI discovery")
    hints = ToolAnnotations(read_only_hint=True, open_world_hint=False)
    for tool in (discover, describe, validate_component):
        server.tool(annotations=hints)(tool)
    server.run(transport="stdio")
