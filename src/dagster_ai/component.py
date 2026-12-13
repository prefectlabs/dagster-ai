"""A thin factory shared by Python and YAML definitions."""

import importlib
import re
from pathlib import Path

import dagster as dg
from pydantic import BaseModel

from .types import Source, digest


def report(context, ai, count, rows, output):
    stats = ai.stats
    metadata = {
        "inputs": count,
        "outputs": len(rows),
        "model_calls": stats.calls,
        "generation_calls": stats.generations,
        "judgments": sum(stats.judgments.values()),
        "cache_hits": stats.hits,
        "unresolved": stats.unresolved,
        "elapsed_ms": round(stats.elapsed_ms, 3),
        "errors": stats.errors,
        "tokens": stats.tokens if stats.tokens is not None else "unknown",
        "estimated_cost": stats.estimated_cost if stats.estimated_cost is not None else "unknown",
        "schema_version": digest(output.model_json_schema())[:16],
        "prompt_version": ai.prompt_version,
        "models": sorted({t["model"] + "@" + t["revision"] for t in ai.trace}),
        "provenance": digest([context.run.run_id, [t["key"] for t in ai.trace]]),
    }
    ai.runtime.store.put("runs", metadata["provenance"], ai.trace)
    context.add_output_metadata(metadata)


def extraction_asset(asset_key, upstream_asset_key, output, partitions, resource_key="ai"):
    @dg.asset(
        name=asset_key,
        ins={"sources": dg.AssetIn(key=dg.AssetKey(upstream_asset_key))},
        required_resource_keys={resource_key},
        partitions_def=partitions,
        dagster_type=list[output],
        description="Extract typed records, verify source spans and route bounded judgments.",
    )
    def extracted(context, sources: list[Source]):
        ai = getattr(context.resources, resource_key).for_partition(context.partition_key)
        rows = ai.extract(sources, output)
        report(context, ai, len(sources), rows, output)
        return rows

    return extracted


def resolve(path, root):
    module, _, name = path.rpartition(".")
    if module.split(".")[0] != root or any(
        not re.fullmatch(r"[A-Za-z]\w*", p) for p in path.split(".")
    ):
        raise ValueError("references must be in the trusted project package")
    return getattr(importlib.import_module(module), name)


class ExtractScaffolder(dg.Scaffolder):
    def scaffold(self, request):
        import tomllib

        config = tomllib.loads((Path(request.project_root) / "pyproject.toml").read_text())
        root = config["tool"]["dg"]["project"]["root_module"]
        request.target_path.mkdir(parents=True, exist_ok=True)
        (request.target_path / "defs.yaml").write_text(f"""type: {request.type_name}
attributes:
  asset_key: follow_ups
  upstream_asset_key: transcripts
  output_type: {root}.models.Commitment
  resource_key: ai
  partitions: {root}.sources.accounts
""")


@dg.scaffold_with(ExtractScaffolder)
class ExtractComponent(dg.Component, dg.Model, dg.Resolvable):
    """Extract versioned text into typed records with a configured AI resource."""

    asset_key: str
    upstream_asset_key: str
    output_type: str
    resource_key: str = "ai"
    partitions: str

    def build_defs(self, context: dg.ComponentLoadContext) -> dg.Definitions:
        root = context.defs_module_name.split(".")[0]
        output = resolve(self.output_type, root)
        partitions = resolve(self.partitions, root)
        if not issubclass(output, BaseModel) or not isinstance(partitions, dg.PartitionsDefinition):
            raise ValueError("expected Pydantic model and Dagster partitions")
        return dg.Definitions(
            assets=[
                extraction_asset(
                    self.asset_key, self.upstream_asset_key, output, partitions, self.resource_key
                )
            ]
        )
