"""Maintain typed information as Dagster assets."""

from collections.abc import Iterable
from typing import overload

from pydantic import BaseModel

from .adapters import DecisionAdapter, Embedder, Generator, Jev, StructuredGenerator
from .client import AI, Input, T, chunk
from .component import ExtractComponent, extraction_asset, report
from .types import (
    BudgetExceeded,
    Chunk,
    Citation,
    ConfigurationError,
    ContextError,
    ExecutionError,
    InvalidResponse,
    Reply,
    Request,
    Source,
    Stats,
    TransientError,
    Unresolved,
    Vector,
)


def _client(kwargs):
    return AI(**{k: kwargs.pop(k) for k in list(kwargs) if k in AI.model_fields})


def extract(inputs: Input | Iterable[Source], output: type[T], **kwargs) -> list[T]:
    return _client(kwargs).extract(inputs, output, **kwargs)


@overload
def enrich(records: BaseModel, output: type[T], **kwargs) -> T: ...
@overload
def enrich(records: Iterable[BaseModel], output: type[T], **kwargs) -> list[T]: ...
def enrich(records, output, **kwargs):
    return _client(kwargs).enrich(records, output, **kwargs)


@overload
def decide(inputs: Input, **kwargs) -> bool: ...
@overload
def decide(inputs: Iterable[Input], **kwargs) -> list[bool]: ...
def decide(inputs, **kwargs):
    return _client(kwargs).decide(inputs, **kwargs)


@overload
def classify(inputs: Input, **kwargs) -> str: ...
@overload
def classify(inputs: Iterable[Input], **kwargs) -> list[str]: ...
def classify(inputs, **kwargs):
    return _client(kwargs).classify(inputs, **kwargs)


@overload
def label(inputs: Input, **kwargs) -> list[str]: ...
@overload
def label(inputs: Iterable[Input], **kwargs) -> list[list[str]]: ...
def label(inputs, **kwargs):
    return _client(kwargs).label(inputs, **kwargs)


@overload
def embed(inputs: Input | Chunk, **kwargs) -> Vector: ...
@overload
def embed(inputs: Iterable[Input | Chunk], **kwargs) -> list[Vector]: ...
def embed(inputs, **kwargs):
    return _client(kwargs).embed(inputs, **kwargs)


__all__ = [
    "AI",
    "chunk",
    "Source",
    "Citation",
    "Chunk",
    "Vector",
    "Request",
    "Reply",
    "Stats",
    "ConfigurationError",
    "ContextError",
    "ExecutionError",
    "TransientError",
    "InvalidResponse",
    "BudgetExceeded",
    "Unresolved",
    "DecisionAdapter",
    "Generator",
    "Embedder",
    "Jev",
    "StructuredGenerator",
    "extract",
    "enrich",
    "decide",
    "classify",
    "label",
    "embed",
]
__all__ += ["ExtractComponent", "extraction_asset", "report"]
