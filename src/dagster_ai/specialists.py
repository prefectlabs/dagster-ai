"""Specialized operations use the same planning, privacy and validation path as generation."""

import base64
import math
from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from .operations import bounded, collection
from .plan import Job, Step
from .retrieval import Passage
from .routing import choose
from .types import (
    BudgetExceeded,
    ConfigurationError,
    InvalidResponse,
    Source,
    Unresolved,
    digest,
)

T = TypeVar("T", str, Passage)


class Result(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class Span(Result):
    start: int
    end: int
    text: str


class Rank(Result):
    index: int = Field(ge=0)
    score: float


@dataclass(frozen=True)
class Ranked(Generic[T]):
    item: T
    index: int
    score: float


class Estimate(Result):
    p10: float
    median: float
    p90: float

    @model_validator(mode="after")
    def ordered(self):
        if not self.p10 <= self.median <= self.p90:
            raise ValueError("unordered prediction quantiles")
        return self


@dataclass(frozen=True)
class Image:
    """Encoded image bytes. Strings always mean text."""

    data: bytes


class Box(Result):
    left: float
    top: float
    right: float
    bottom: float

    @model_validator(mode="after")
    def normalized(self):
        if not (0 <= self.left < self.right <= 1 and 0 <= self.top < self.bottom <= 1):
            raise ValueError("expected normalized box edges")
        return self


class Mask(Result):
    """Nonempty foreground runs [start, end) in row-major pixel order."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    runs: list[list[int]] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_runs(self):
        previous = 0
        for run in self.runs:
            if len(run) != 2 or not previous <= run[0] < run[1] <= self.width * self.height:
                raise ValueError("invalid pixel run")
            previous = run[1]
        return self


class Track(Result):
    id: int = Field(ge=0)
    frames: list[Mask | None]


class Page(Result):
    index: int = Field(ge=0)
    markdown: str
    blocks: list[dict[str, JsonValue]] = Field(default_factory=list)


class Document(Result):
    source: Source
    pages: list[Page]


_spans = TypeAdapter(list[Span])
_ranks = TypeAdapter(list[Rank])
_pages = TypeAdapter(list[Page])
_masks = TypeAdapter(list[Mask])
_tracks = TypeAdapter(list[Track])


def _items(ai, values):
    if isinstance(values, (set, frozenset)):
        raise ConfigurationError("expected an ordered collection")
    return bounded(collection(values), ai.max_rows)


def _job(ai, verb, model, question, state, identity, validate, *, capability=None):
    """Prepare one request. The shared runtime validates the whole batch before dispatch."""
    if not isinstance(question, str) or not question.strip():
        raise ConfigurationError(f"{verb}: supply a nonempty instruction")
    name, op = choose(ai, verb, model, capability=capability)
    step = Step(verb, op, name, tuple(state), question)

    def checked(value):
        try:
            return validate(value)
        except (ValidationError, Unresolved, ValueError, TypeError):
            raise InvalidResponse(f"invalid {verb} response") from None

    return Job(step, state, identity, validate=checked)


def _text_job(ai, verb, model, question, source, validate, **settings):
    state = {"text": source.text, **settings}
    identity = [source.account, source.id, source.version, source.timestamp]
    return _job(ai, verb, model, question, state, identity, validate)


def _binary(ai, data):
    if ai.require_redaction:
        raise ConfigurationError("binary inputs cannot be checked by the text redaction guard")
    if not isinstance(data, bytes) or not data:
        raise ConfigurationError("expected nonempty bytes")
    if len(data) > ai.max_bytes:
        raise BudgetExceeded("input limit")
    return base64.b64encode(data).decode("ascii")


def box(ai, image, description, model):
    state = {"image": _binary(ai, image.data)}
    return _job(ai, "locate", model, description, state, [], Box.model_validate, capability="box")


def spans(ai, source, description, model):
    def validate(value):
        spans = _spans.validate_python(value, strict=True)
        if len(spans) > ai.max_rows:
            raise BudgetExceeded("span limit")
        found = {}
        for span in spans:
            citation = source.cite_at(span.start, span.end)
            if citation.quote != span.text:
                raise InvalidResponse("span text does not match source")
            found[span.start, span.end] = citation
        return [found[k] for k in sorted(found)]

    return _text_job(ai, "locate", model, description, source, validate)


def rerank(ai, inputs, query, k, details, model):
    if k is not None and (type(k) is not int or k < 1):
        raise ConfigurationError("k must be a positive integer")
    groups = [_items(ai, group) for group in inputs]
    ranks = iter(ai.runtime.run(_ranking(ai, items, query, k, model) for items in groups if items))
    # Two equivalent requests can share a ranking. Return each group's own objects.
    return [
        [
            Ranked(items[r.index], r.index, r.score) if details else items[r.index]
            for r in next(ranks)
        ]
        if items
        else []
        for items in groups
    ]


def _ranking(ai, items, query, k, model):
    passages = all(isinstance(x, Passage) for x in items)
    if not passages and not all(isinstance(x, str) for x in items):
        raise ConfigurationError("expected strings or passages")
    state = {
        "documents": [x.text if passages else x for x in items],
        "k": min(k or len(items), len(items)),
    }
    if passages:
        accounts = {x.account for x in items}
        if len(accounts) > 1 or (ai.account and accounts - {ai.account}):
            raise ConfigurationError("account mismatch")
    identity = (
        [[x.source_id, x.version, x.start, x.end, x.account] for x in items] if passages else []
    )

    def validate(value):
        ranks = _ranks.validate_python(value, strict=True)
        if (
            len(ranks) != state["k"]
            or len({r.index for r in ranks}) != len(ranks)
            or any(r.index >= len(items) for r in ranks)
        ):
            raise InvalidResponse("invalid ranking indices")
        return ranks

    return _job(ai, "rerank", model, query, state, identity, validate)


def estimate(ai, source, question, bounds, model):
    if (
        not isinstance(bounds, (list, tuple))
        or len(bounds) != 2
        or not all(type(n) in (float, int) and math.isfinite(n) for n in bounds)
        or bounds[0] >= bounds[1]
    ):
        raise ConfigurationError("estimate needs increasing finite bounds")

    def validate(value):
        prediction = Estimate.model_validate(value)
        if prediction.p10 < bounds[0] or prediction.p90 > bounds[1]:
            raise InvalidResponse("estimate outside bounds")
        return prediction

    return _text_job(ai, "estimate", model, question, source, validate, bounds=list(bounds))


def forecast(ai, history, horizon, model):
    values = _items(ai, history)
    if not values or not all(type(x) in (int, float) and math.isfinite(x) for x in values):
        raise ConfigurationError("expected a nonempty series of finite numbers")
    if type(horizon) is not int or horizon < 1:
        raise ConfigurationError("expected a positive horizon")
    if horizon > ai.max_rows:
        raise BudgetExceeded("forecast horizon exceeds max_rows")

    def validate(value):
        if (
            not isinstance(value, list)
            or len(value) != horizon
            or not all(type(x) in (float, int) and math.isfinite(x) for x in value)
        ):
            raise InvalidResponse("expected one finite value per forecast period")
        return [float(x) for x in value]

    state = {"history": values, "horizon": horizon}
    return _job(ai, "forecast", model, "Forecast the next periods", state, [], validate)


def parse(ai, pdf, model):
    state = {"pdf": _binary(ai, pdf)}
    if not pdf.startswith(b"%PDF-"):
        raise ConfigurationError("parse expects PDF bytes")

    def validate(value):
        pages = _pages.validate_python(value, strict=True)
        if not pages or any(p.index != i for i, p in enumerate(pages)):
            raise InvalidResponse("missing or unordered pages")
        if len(pages) > ai.max_rows:
            raise BudgetExceeded("page limit")
        text = "\n\n".join(p.markdown for p in pages)
        return Document(
            pages=pages,
            source=Source(id=digest(state), version=digest(text), text=text, account=ai.account),
        )

    return _job(ai, "parse", model, "Read PDF pages", state, [], validate)


def vision(ai, inputs, question, model, *, track):
    frames = _items(ai, inputs) if track else [inputs]
    if not frames or any(not isinstance(i, Image) for i in frames):
        raise ConfigurationError("expected Image inputs")
    if sum(len(i.data) for i in frames) > ai.max_bytes:
        raise BudgetExceeded("frame bytes exceed max_bytes")
    state = {"frames": [_binary(ai, i.data) for i in frames]}

    def validate(value):
        if track:
            tracks = _tracks.validate_python(value, strict=True)
            if len({t.id for t in tracks}) != len(tracks) or any(
                len(t.frames) != len(frames) or not any(t.frames) for t in tracks
            ):
                raise InvalidResponse("invalid track IDs or frame alignment")
            masks = [m for t in tracks for m in t.frames if m]
            result = tracks
        else:
            result = masks = _masks.validate_python(value, strict=True)
        if len(result) > ai.max_rows:
            raise BudgetExceeded("object limit")
        if len({(m.width, m.height) for m in masks}) > 1:
            raise InvalidResponse("inconsistent mask dimensions")
        return result

    return _job(ai, "track" if track else "segment", model, question, state, [], validate)
