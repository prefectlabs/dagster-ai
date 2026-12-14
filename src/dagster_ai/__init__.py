"""AI operations for data pipelines in Dagster."""

from collections.abc import Iterable, Sequence
from typing import Literal, overload

from pydantic import BaseModel
from typing_extensions import TypeForm

from .adapters import DecisionAdapter, Embedder, Generator, Jev, StructuredGenerator
from .client import AI, Extraction, Input, T, V, _client, chunk
from .component import ExtractComponent, extraction_asset, report
from .components.cast import CastComponent
from .components.classify import ClassifyComponent
from .components.decide import DecideComponent
from .components.embed import EmbedComponent
from .components.enrich import EnrichComponent
from .components.generate import GenerateComponent
from .components.label import LabelComponent
from .components.prompt import PromptComponent
from .components.redact import RedactComponent
from .components.score import ScoreComponent
from .components.summarize import SummarizeComponent
from .decisions import DecisionInput, Evidence
from .redaction import PrivacyFilter, SensitiveDataError, SpanDetector, Text
from .retrieval import Passage, pack, retrieve
from .telemetry import metadata_for
from .types import (
    BudgetExceeded,
    Chunk,
    Citation,
    ConfigurationError,
    ContextError,
    Decision,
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

# Compatibility for the original explicit import. New code uses dagster_ai.types.
from .types import Rubric as Rubric


@overload
def redact(inputs: Text, *, terms: Iterable[str] = ..., **kwargs) -> Text: ...  # type: ignore[overload-overlap]
@overload
def redact(inputs: Iterable[Text], *, terms: Iterable[str] = ..., **kwargs) -> list[Text]: ...
def redact(inputs, *, terms=(), **kwargs):
    """Locally replace recognized sensitive spans in one item or an ordered batch."""
    return _client(kwargs).redact(inputs, terms=terms, **kwargs)


@overload
def prompt(prompt: str, result_type: TypeForm[V], *, context: object = None, **kwargs) -> V: ...
@overload
def prompt(prompt: str, *, context: object = None, **kwargs) -> str: ...
def prompt(prompt, result_type=str, *, context=None, **kwargs):
    """Run one instruction using explicit model settings."""
    return _client(kwargs).prompt(prompt, result_type=result_type, context=context, **kwargs)


extract = Extraction()


@overload
def generate(
    target: type[V], n: int = 1, instructions: str = "", *, context: object = None, **kwargs
) -> list[V]: ...
@overload
def generate(*, n: int = 1, instructions: str, context: object = None, **kwargs) -> list[str]: ...
def generate(target=str, n=1, instructions="", *, context=None, **kwargs):
    """Create a fixed-size batch of synthetic examples with an explicit model."""
    return _client(kwargs).generate(target, n, instructions, context=context, **kwargs)


@overload
def cast(inputs: Input, target: TypeForm[V], **kwargs) -> V: ...
@overload
def cast(inputs: Iterable[Input], target: TypeForm[V], **kwargs) -> list[V]: ...
@overload
def cast(inputs: Input, *, instructions: str, **kwargs) -> str: ...
@overload
def cast(inputs: Iterable[Input], *, instructions: str, **kwargs) -> list[str]: ...
def cast(inputs, target=str, *, instructions="", model=None, **kwargs):
    return _client(kwargs).cast(inputs, target, instructions=instructions, model=model, **kwargs)


@overload
def summarize(inputs: Input, **kwargs) -> str: ...
@overload
def summarize(inputs: Iterable[Input], **kwargs) -> list[str]: ...
def summarize(inputs, *, instructions="", model=None, **kwargs):
    return _client(kwargs).summarize(inputs, instructions=instructions, model=model, **kwargs)


@overload
def enrich(records: BaseModel, output: type[T], **kwargs) -> T: ...
@overload
def enrich(records: Iterable[BaseModel], output: type[T], **kwargs) -> list[T]: ...
def enrich(records, output, **kwargs):
    return _client(kwargs).enrich(records, output, **kwargs)


@overload
def decide(
    inputs: Evidence,
    question: str,
    *,
    details: Literal[False] = ...,
    nullable: Literal[False] = ...,
    **kw,
) -> bool: ...
@overload
def decide(
    inputs: Iterable[Evidence],
    question: str,
    *,
    details: Literal[False] = ...,
    nullable: Literal[False] = ...,
    **kw,
) -> list[bool]: ...
@overload
def decide(
    inputs: Evidence, question: str, *, details: Literal[False] = ..., nullable: Literal[True], **kw
) -> bool | None: ...
@overload
def decide(
    inputs: Iterable[Evidence],
    question: str,
    *,
    details: Literal[False] = ...,
    nullable: Literal[True],
    **kw,
) -> list[bool | None]: ...
@overload
def decide(inputs: Evidence, question: str, *, details: Literal[True], **kw) -> Decision[bool]: ...
@overload
def decide(
    inputs: Iterable[Evidence], question: str, *, details: Literal[True], **kw
) -> list[Decision[bool]]: ...
def decide(
    inputs,
    question,
    *,
    instructions="",
    details=False,
    nullable=False,
    model=None,
    fallback="",
    threshold=None,
    retry_uncertain=None,
    **kw,
):
    """Return a Boolean. With nullable=True, abstentions and uncertain answers return None."""
    return _client(kw).decide(
        inputs,
        question,
        instructions=instructions,
        details=details,
        nullable=nullable,
        model=model,
        fallback=fallback,
        threshold=threshold,
        retry_uncertain=retry_uncertain,
        **kw,
    )


@overload
def classify(
    inputs: Input,
    choices: Sequence[V] | type[V],
    *,
    details: Literal[False] = ...,
    nullable: Literal[False] = ...,
    **kw,
) -> V: ...
@overload
def classify(
    inputs: Iterable[Input],
    choices: Sequence[V] | type[V],
    *,
    details: Literal[False] = ...,
    nullable: Literal[False] = ...,
    **kw,
) -> list[V]: ...
@overload
def classify(
    inputs: Input,
    choices: Sequence[V] | type[V],
    *,
    details: Literal[False] = ...,
    nullable: Literal[True],
    **kw,
) -> V | None: ...
@overload
def classify(
    inputs: Iterable[Input],
    choices: Sequence[V] | type[V],
    *,
    details: Literal[False] = ...,
    nullable: Literal[True],
    **kw,
) -> list[V | None]: ...
@overload
def classify(
    inputs: Input, choices: Sequence[V] | type[V], *, details: Literal[True], **kw
) -> Decision[V]: ...
@overload
def classify(
    inputs: Iterable[Input], choices: Sequence[V] | type[V], *, details: Literal[True], **kw
) -> list[Decision[V]]: ...
def classify(
    inputs,
    choices,
    *,
    instructions="",
    key=None,
    question=None,
    threshold=None,
    details=False,
    nullable=False,
    model=None,
    fallback="",
    min_confidence=None,
    retry_uncertain=None,
    **kw,
):
    """Select one supplied choice, or use bool for a yes-or-no decision."""
    return _client(kw).classify(
        inputs,
        choices,
        instructions=instructions,
        key=key,
        question=question,
        threshold=threshold,
        details=details,
        nullable=nullable,
        model=model,
        fallback=fallback,
        min_confidence=min_confidence,
        retry_uncertain=retry_uncertain,
        **kw,
    )


@overload
def label(
    inputs: Input, labels: Sequence[V] | type[V], *, details: Literal[False] = ..., **kw
) -> list[V]: ...
@overload
def label(
    inputs: Iterable[Input], labels: Sequence[V] | type[V], *, details: Literal[False] = ..., **kw
) -> list[list[V]]: ...
@overload
def label(
    inputs: Input, labels: Sequence[V] | type[V], *, details: Literal[True], **kw
) -> Decision[list[V]]: ...
@overload
def label(
    inputs: Iterable[Input], labels: Sequence[V] | type[V], *, details: Literal[True], **kw
) -> list[Decision[list[V]]]: ...
def label(
    inputs,
    labels,
    *,
    instructions="",
    key=None,
    question="Which labels apply?",
    details=False,
    model=None,
    fallback="",
    threshold=None,
    retry_uncertain=None,
    **kw,
):
    """Return every applicable label in vocabulary order, including an empty list."""
    return _client(kw).label(
        inputs,
        labels,
        instructions=instructions,
        key=key,
        question=question,
        details=details,
        model=model,
        fallback=fallback,
        threshold=threshold,
        retry_uncertain=retry_uncertain,
        **kw,
    )


@overload
def score(
    inputs: Input, levels: Sequence[str], *, details: Literal[False] = ..., **kw
) -> float: ...
@overload
def score(
    inputs: Iterable[Input], levels: Sequence[str], *, details: Literal[False] = ..., **kw
) -> list[float]: ...
@overload
def score(
    inputs: Input, levels: Sequence[str], *, details: Literal[True], **kw
) -> Decision[float]: ...
@overload
def score(
    inputs: Iterable[Input], levels: Sequence[str], *, details: Literal[True], **kw
) -> list[Decision[float]]: ...
def score(
    inputs,
    levels,
    *,
    instructions="",
    question="Score against these ordered levels",
    details=False,
    model=None,
    fallback="",
    min_confidence=None,
    retry_uncertain=None,
    **kw,
):
    """Return the expected score over ordered levels starting at zero."""
    return _client(kw).score(
        inputs,
        levels,
        instructions=instructions,
        question=question,
        details=details,
        model=model,
        fallback=fallback,
        min_confidence=min_confidence,
        retry_uncertain=retry_uncertain,
        **kw,
    )


@overload
def embed(inputs: Input | Chunk, **kwargs) -> Vector: ...
@overload
def embed(inputs: Iterable[Input | Chunk], **kwargs) -> list[Vector]: ...
def embed(inputs, **kwargs):
    return _client(kwargs).embed(inputs, **kwargs)


__all__ = [
    "AI",
    "prompt",
    "generate",
    "redact",
    "SensitiveDataError",
    "PrivacyFilter",
    "SpanDetector",
    "Passage",
    "pack",
    "retrieve",
    "Decision",
    "DecisionInput",
    "score",
    "cast",
    "summarize",
    "metadata_for",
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
__all__ += [
    "EmbedComponent",
    "EnrichComponent",
    "GenerateComponent",
    "PromptComponent",
    "CastComponent",
    "SummarizeComponent",
    "ScoreComponent",
    "ClassifyComponent",
    "DecideComponent",
    "LabelComponent",
    "RedactComponent",
    "ExtractComponent",
    "extraction_asset",
    "report",
]
