"""Definition-time helpers for AI assets."""

import dagster as dg

from .client import AI


def with_ai_kinds(defs: dg.Definitions) -> dg.Definitions:
    """Mark each output of an asset that requires a shared AI resource.

    Return a new set of definitions. Preserve existing kinds, including all
    three when the spec is already at Dagster's limit. For a resource created
    inside the function, add the kind explicitly on the asset instead.
    """
    ai_keys = {
        name for name, resource in (defs.resources or {}).items() if isinstance(resource, AI)
    }
    outputs = {
        key
        for asset in defs.assets or ()
        if isinstance(asset, dg.AssetsDefinition) and asset.required_resource_keys & ai_keys
        for key in asset.keys
    }
    if not outputs:
        return defs

    def mark(spec: dg.AssetSpec) -> dg.AssetSpec:
        if spec.key not in outputs or len(spec.kinds) >= 3 or "AI" in spec.kinds:
            return spec
        return spec.merge_attributes(kinds={"AI"})

    return defs.permissive_map_resolved_asset_specs(func=mark, selection=None)
