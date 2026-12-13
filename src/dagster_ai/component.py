"""A thin factory shared by Python and YAML definitions."""

import importlib
import re
from pathlib import Path
from typing import Annotated

import dagster as dg
from dagster.components.core.defs_module import ComponentPath
from pydantic import BaseModel, model_validator

from .components.base import AIAsset, control, key
from .components.typed import record_type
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


def extraction_asset(
    asset_key,
    upstream_asset_key,
    output,
    partitions,
    resource_key="ai",
    *,
    instructions="",
    model=None,
    decision_model=None,
):
    @dg.asset(
        key=key(asset_key),
        kinds={"AI", "extract"},
        ins={"sources": dg.AssetIn(key=key(upstream_asset_key))},
        required_resource_keys={resource_key},
        partitions_def=partitions,
        dagster_type=list[output],
        description="Extract typed records, verify source spans and route bounded judgments.",
    )
    def extracted(context, sources: list[Source]):
        ai = getattr(context.resources, resource_key)
        if partitions is not None:
            ai = ai.for_partition(context.partition_key)
        rows = ai.extract(
            sources, output, instructions=instructions, model=model, decision_model=decision_model
        )
        context.add_output_metadata({"dagster/row_count": len(rows)})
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
class ExtractComponent(AIAsset):
    """Find typed records in versioned sources and verify the supporting text."""

    example = dict(
        asset_key="promises",
        upstream_asset_key="call_notes",
        output_type="Commitment",
        model_id="fixture:tasks-v1",
    )
    upstream_asset_key: Annotated[str, control("Upstream asset")]
    output_type: Annotated[str, control("Record schema")]
    instructions: Annotated[str, control("Extraction instructions", multiline=True)] = ""
    model_id: Annotated[str, control("Language model override", advanced=True)] = ""
    decision_model: Annotated[str, control("Decision model override", advanced=True)] = ""

    @model_validator(mode="after")
    def validate_source(self):
        if key(self.asset_key) == key(self.upstream_asset_key):
            raise ValueError("Output and upstream assets must be different")
        return self

    def build_defs(self, context: dg.ComponentLoadContext) -> dg.Definitions:
        # Only a checked-in definition may use legacy project module paths.
        local_file = isinstance(context.component_loc, ComponentPath)
        root = context.defs_module_name.split(".")[0]
        if local_file and "." in self.output_type:
            output = resolve(self.output_type, root)
            if not isinstance(output, type) or not issubclass(output, BaseModel):
                raise ValueError("Expected a Pydantic record class")
        else:
            output = record_type(context, self.output_type)
        if local_file and "." in self.partitions:
            partitions = resolve(self.partitions, root)
            if not isinstance(partitions, dg.PartitionsDefinition):
                raise ValueError("Expected a Dagster partitions definition")
        else:
            partitions = self.partition_definition(context)
        return dg.Definitions(
            assets=[
                extraction_asset(
                    self.asset_key,
                    self.upstream_asset_key,
                    output,
                    partitions,
                    self.resource_key,
                    instructions=self.instructions,
                    model=self.model_id or None,
                    decision_model=self.decision_model or None,
                )
            ]
        )
