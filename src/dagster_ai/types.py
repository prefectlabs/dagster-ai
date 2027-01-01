"""Boundary types. No vendor objects are stored in user records."""

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field


class ContextError(Exception):
    pass


class ConfigurationError(ContextError):
    pass


class Unresolved(ContextError):
    pass


class ExecutionError(ContextError):
    pass


class CacheError(ContextError):
    """The prediction cache failed or returned an entry that can't be used."""


class InvalidResponse(ExecutionError):
    pass


def exceeds(value: float, limit: float | None) -> bool:
    """Whether a value is over an optional client limit."""
    return limit is not None and value > limit


class BudgetExceeded(ExecutionError):
    pass


class TransientError(ExecutionError):
    pass


def vocabulary(values):
    if isinstance(values, str):
        raise ConfigurationError("supply a vocabulary, not a string")
    values = tuple(v.value if isinstance(v, Enum) else v for v in values)
    if (
        not values
        or any(type(v) is not str or not v.strip() for v in values)
        or len(set(values)) != len(values)
    ):
        raise ConfigurationError("expected distinct nonempty string options")
    return values


@dataclass(frozen=True, init=False)
class Rubric:
    """Ordered levels for an Annotated float. The first level scores zero."""

    levels: tuple[str, ...]

    def __init__(self, *levels: str):
        if len(levels) < 2:
            raise ConfigurationError("score requires at least two levels")
        object.__setattr__(self, "levels", vocabulary(levels))


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


class Source(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    text: str
    account: str = ""
    timestamp: int = 0

    @classmethod
    def local(cls, text: str):
        return cls(id=digest(text), version="local", text=text)

    def cite(self, quote: str) -> "Citation":
        start = self.text.find(quote)
        if not quote.strip() or start < 0 or self.text.find(quote, start + 1) >= 0:
            raise Unresolved(f"{digest(self.id)[:12]}: absent or ambiguous evidence")
        return self.cite_at(start, start + len(quote))

    def cite_at(self, start: int, end: int) -> "Citation":
        """Identify a particular occurrence using Python string offsets."""
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(self.text)
            or not self.text[start:end].strip()
        ):
            raise Unresolved("invalid evidence positions")
        return Citation(
            source_id=self.id,
            version=self.version,
            start=start,
            end=end,
            quote=self.text[start:end],
            account=self.account,
            timestamp=self.timestamp,
        )


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    source_id: str
    version: str
    start: int
    end: int
    quote: str
    account: str = ""
    timestamp: int = 0

    def verify(self, source: Source) -> bool:
        try:
            return self == source.cite_at(self.start, self.end)
        except Unresolved:
            return False


class Chunk(BaseModel):
    source: Source
    start: int
    end: int

    @property
    def text(self):
        return self.source.text[self.start : self.end]


class Vector(BaseModel):
    source_id: str
    version: str
    model: str
    dimensions: int
    values: list[float]
    start: int
    end: int
    space: str
    fingerprint: str = ""
    input_type: str = "document"
    account: str = ""

    def similarity(self, other: "Vector") -> float:
        if (self.space, self.dimensions) != (other.space, other.dimensions):
            raise ConfigurationError("incompatible vector spaces")
        return sum(a * b for a, b in zip(self.values, other.values, strict=True))


@dataclass(frozen=True)
class Request:
    key: str
    operation: str
    state: dict[str, Any]
    question: str = ""
    options: tuple[str, ...] = ()
    schema: dict[str, Any] = field(default_factory=dict)
    timeout: float = 30
    max_tokens: int = 4096


class Reply(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    key: str
    value: Any
    confidence: float | None = Field(default=None, ge=0, le=1)
    probabilities: dict[str, float] | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    tokens: int | None = Field(default=None, ge=0)
    cost: float | None = Field(default=None, ge=0)  # US dollars
    revision: str = ""
    finish: str = "complete"


@dataclass
class Stats:
    requests: dict[str, int] = field(default_factory=dict)
    judgments: dict[str, int] = field(default_factory=dict)
    hits: int = 0
    unresolved: int = 0
    errors: int = 0
    elapsed_ms: float = 0
    input_tokens: int | None = 0
    output_tokens: int | None = 0
    tokens: int | None = 0
    estimated_cost: float | None = 0

    @property
    def calls(self):
        return sum(self.requests.values())

    @property
    def generations(self):
        return self.judgments.get("generate", 0)


V = TypeVar("V")


@dataclass(frozen=True)
class Decision(Generic[V]):
    """Optional answer details. Missing evidence and a negative answer are distinct."""

    value: V | None
    model: str
    cached: bool
    confidence: float | None = None
    probabilities: dict[str, float] | None = None
    p_yes: float | dict[str, float | None] | None = None
    reason: str | None = None
    configured_revision: str = ""
    reported_revision: str = ""
    identity: str | None = None
    error: str | None = None

    @property
    def resolved(self) -> bool:
        return self.value is not None


@dataclass(frozen=True)
class Match(Decision[V]):
    """The matching candidate and its position. A resolved match can find no candidate."""

    index: int | None = None

    @property
    def resolved(self) -> bool:
        return self.reason is None and self.error is None
