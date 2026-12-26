"""Shared editor metadata and runtime for single-output AI components."""

from abc import abstractmethod
from collections.abc import Mapping
from importlib import import_module
from typing import Annotated, Any, ClassVar

import dagster as dg
import yaml
from dagster.components.resolved.form_config import ComponentFormConfig
from pydantic import model_validator

from ..client import AI
from ..types import BudgetExceeded, ConfigurationError, InvalidResponse, exceeds


def control(label: str, **options):
    return dg.Resolver.default(form_config=ComponentFormConfig(label=label, **options))


def registered(context, group: str, name: str, expected: type):
    """Only the project selects the module. Editor fields select keys in its mappings."""
    root = context.defs_module_name.split(".")[0]
    module = f"{root}.dagster_ai_registry"
    try:
        registry = import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name not in {module, root}:
            raise
        raise ConfigurationError(f"Define {group} in {module}") from exc
    value = getattr(registry, group, {}).get(name)
    if not isinstance(value, expected):
        raise ConfigurationError(f"Unknown {group} entry in {root}.dagster_ai_registry")
    return value


def key(path: str) -> dg.AssetKey:
    if any(not s or s.strip() != s for s in path.split("/")):
        raise ValueError("Use nonempty asset key segments separated by /")
    return dg.AssetKey(path.split("/"))


class ComponentScaffolder(dg.Scaffolder):
    def scaffold(self, request):
        import dagster_ai

        component = getattr(dagster_ai, request.type_name.split(".")[-1])
        request.target_path.mkdir(parents=True, exist_ok=True)
        data = {"type": request.type_name, "attributes": component.example}
        (request.target_path / "defs.yaml").write_text(yaml.safe_dump(data, sort_keys=False))


class AIAsset(dg.Component, dg.Model, dg.Resolvable):
    """A materialization uses the worker's AI resource and the project's I/O manager."""

    example: ClassVar[dict[str, Any]]
    asset_key: Annotated[str, control("Output asset", id_source=True)]
    resource_key: Annotated[str, control("AI resource", advanced=True)] = "ai"
    partitions: Annotated[str, control("Account partitions", advanced=True)] = ""

    @classmethod
    def operation(cls):
        return cls.__name__.removesuffix("Component")

    @classmethod
    def get_form_config(cls):
        return ComponentFormConfig(label=cls.operation(), editable=True)

    @classmethod
    def resolve_from_model(cls, context, model):
        # Editor-authored text is data, including any template expressions.
        return cls(**model.model_dump())

    @model_validator(mode="after")
    def validate_binding(self):
        key(self.asset_key)
        if not self.resource_key.isidentifier() or self.resource_key.startswith("_"):
            raise ValueError("Expected a public resource key")
        return self

    def partition_definition(self, context):
        if self.partitions:
            return registered(context, "PARTITIONS", self.partitions, dg.PartitionsDefinition)
        return None

    def resource(self, context) -> AI:
        ai = getattr(context.resources, self.resource_key)
        if not isinstance(ai, AI):
            raise ConfigurationError("Bind the component resource key to an AI resource")
        return ai.for_partition(context.partition_key) if self.partitions else ai

    def asset_options(self, context):
        return dict(
            key=key(self.asset_key),
            required_resource_keys={self.resource_key},
            partitions_def=self.partition_definition(context),
            kinds={"AI", self.operation().lower()},
            description=type(self).__doc__,
        )


class UpstreamAsset(AIAsset):
    upstream_asset_key: Annotated[str, control("Upstream asset")]

    @model_validator(mode="after")
    def validate_upstream(self):
        if key(self.upstream_asset_key) == key(self.asset_key):
            raise ValueError("Output and upstream assets must be different")
        return self

    def build_defs(self, context: dg.ComponentLoadContext) -> dg.Definitions:
        transform = self.bind(context)

        @dg.asset(
            **self.asset_options(context),
            ins={"upstream": dg.AssetIn(key=key(self.upstream_asset_key))},
        )
        def transformed(context, upstream):
            return transform(context, self.resource(context), upstream)

        return dg.Definitions(assets=[transformed])

    @abstractmethod
    def bind(self, context):
        """Resolve project-owned settings once when definitions load."""


class ColumnAsset(UpstreamAsset):
    """Transform a text column in a concrete, ordered batch of named rows."""

    input_column: Annotated[str, control("Text column")]

    output_column: str

    def output_names(self) -> list[str]:
        return [self.output_column]

    @model_validator(mode="after")
    def validate_columns(self):
        names = self.output_names()
        if any(not c.strip() for c in [self.input_column, *names]) or len(set(names)) != len(names):
            raise ValueError("Column names must be nonempty and distinct")
        return self

    def project(self, row):
        return dict(row)

    def parameters(self, context):
        return {}

    def bind(self, context):
        names = self.output_names()
        parameters = self.parameters(context)

        def compute(ctx, ai, rows):
            if not isinstance(rows, (list, tuple)):
                raise ConfigurationError("Expected an ordered list of row mappings")
            if exceeds(len(rows), ai.max_rows):
                raise BudgetExceeded("input row limit")
            texts, result = [], []
            for index, row in enumerate(rows):
                if not isinstance(row, Mapping) or self.input_column not in row:
                    raise ConfigurationError(f"Missing input column at row {index}")
                value = row[self.input_column]
                if value is not None and not isinstance(value, str):
                    raise ConfigurationError(f"Expected text or null at row {index}")
                projected = self.project(row)
                if any(c in projected for c in names):
                    raise ConfigurationError(f"Output column already exists at row {index}")
                result.append(projected)
                if value is not None:
                    texts.append(value)

            outputs = iter(self.evaluate(ctx, ai, texts, **parameters))
            for row, original in zip(result, rows, strict=True):
                values = (
                    (None,) * len(names)
                    if original[self.input_column] is None
                    else next(outputs, None)
                )
                if values is None or len(values) != len(names):
                    raise InvalidResponse("Incomplete column result")
                row.update(zip(names, values, strict=True))
            if next(outputs, None) is not None:
                raise InvalidResponse("Unexpected extra column result")
            ctx.add_output_metadata(
                {"dagster/row_count": len(result), "ai/null_inputs": len(rows) - len(texts)}
            )
            return result

        return compute

    @abstractmethod
    def evaluate(self, context, ai: AI, texts: list[str]):
        """Return a tuple of output values per non-null input, in order."""
