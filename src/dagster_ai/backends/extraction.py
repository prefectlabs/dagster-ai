"""Local extraction adapters for typed records with source spans."""

from dataclasses import dataclass, field, replace
from threading import Lock
from typing import Any

from pydantic import BaseModel

from ..adapters import Adapter
from ..types import Citation, ConfigurationError, InvalidResponse, Reply, Unresolved, digest


def _span(text, item):
    start, end = item["start"], item["end"]
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(text)
        or text[start:end] != item["text"]
        or not item["text"].strip()
    ):
        raise InvalidResponse("invalid extraction span")
    return start, end


@dataclass(frozen=True, kw_only=True)
class Extractor(Adapter):
    """Bind a loaded local model to one flat record shape."""

    capabilities = frozenset({"extract"})
    engine: Any = field(repr=False, compare=False)
    output: type[BaseModel]
    _lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    def __post_init__(self):
        if not self.revision.strip():
            raise ConfigurationError("supply a revision for the loaded model")
        if not isinstance(self.output, type) or not issubclass(self.output, BaseModel):
            raise ConfigurationError("supply a Pydantic output type")
        types = [info.annotation for info in self.output.model_fields.values()]
        if (
            str not in types
            or types.count(Citation) > 1
            or any(t not in (str, Citation) for t in types)
        ):
            raise ConfigurationError("expected string fields and at most one Citation")

    @property
    def fields(self):
        return {
            k: f.description or k
            for k, f in self.output.model_fields.items()
            if f.annotation is str
        }

    def match(self, text, fields, trigger=None):
        spans = [_span(text, item) for item in fields.values()]
        if trigger is not None:
            spans.append(_span(text, trigger))
        start = min(a for a, _ in spans)
        end = max(b for _, b in spans)
        return {"start": start, "end": end, "fields": {k: v["text"] for k, v in fields.items()}}

    def invoke(self, request):
        # Loaded engines can carry mutable inference state.
        with self._lock:
            try:
                value = self.predict(request.state)
            except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
                raise InvalidResponse("malformed extraction result") from exc
        return Reply(key=request.key, value=value, tokens=0)

    def predict(self, state):
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class GLiNER2Relations(Extractor):
    """Decode directed relations with GLiNER2's native batch interface."""

    relation: str
    head: str
    tail: str
    batch_size: int = 8

    def __post_init__(self):
        super().__post_init__()
        if (
            not self.relation.strip()
            or self.head == self.tail
            or set(self.fields) != {self.head, self.tail}
        ):
            raise ConfigurationError("bind head and tail to the two string fields of the record")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ConfigurationError("batch_size must be a positive integer")
        object.__setattr__(
            self, "revision", self.revision + "-" + digest([self.relation, self.head, self.tail])
        )

    def check(self):
        if not callable(getattr(self.engine, "batch_extract_relations", None)):
            raise ConfigurationError(
                "GLiNER2Relations requires a loaded GLiNER2 engine with batch_extract_relations"
            )

    def batch_key(self, request, identity):
        return digest([identity[0], request.schema])

    def batch_limit(self, request):
        return self.batch_size

    def combine(self, requests):
        return replace(requests[0], state={"texts": [r.state["text"] for r in requests]})

    def predict(self, state):
        batch = "texts" in state
        texts = state["texts"] if batch else [state["text"]]
        results = self.engine.batch_extract_relations(
            texts, [self.relation], batch_size=self.batch_size, include_spans=True
        )
        groups = []
        for text, response in zip(texts, results, strict=True):
            pairs = response["relation_extraction"][self.relation]
            if not isinstance(pairs, list):
                raise InvalidResponse("expected a list of relation pairs")
            groups.append(
                [
                    self.match(text, {self.head: pair["head"], self.tail: pair["tail"]})
                    for pair in pairs
                ]
            )
        return groups if batch else groups[0]


@dataclass(frozen=True, kw_only=True)
class CalOnEvents(Extractor):
    """Use one CalOn event type with a role for every string field."""

    event: str
    description: str = ""

    def __post_init__(self):
        super().__post_init__()
        if not self.event.strip():
            raise ConfigurationError("supply an event type")
        object.__setattr__(
            self, "revision", self.revision + "-" + digest([self.event, self.description])
        )

    def check(self):
        if not callable(getattr(self.engine, "extract_events", None)):
            raise ConfigurationError(
                "CalOnEvents requires a loaded CalOn engine with extract_events"
            )

    def predict(self, state):
        text = state["text"]
        schema = {"description": self.description or self.event, "roles": self.fields}
        events = self.engine.extract_events(text=text, event_types={self.event: schema})
        if not isinstance(events, list):
            raise InvalidResponse("expected a list of events")
        rows = []
        for event in events:
            if event["type"] != self.event:
                raise InvalidResponse("unexpected event type")
            roles = {}
            for argument in event["arguments"]:
                role = argument["role"]
                if role not in self.fields:
                    raise InvalidResponse("unexpected event role")
                if role in roles:
                    raise Unresolved("multiple values for a single event role")
                roles[role] = argument
            if roles.keys() != self.fields.keys():
                raise Unresolved("missing event role")
            rows.append(self.match(text, roles, event["trigger"]))
        return rows
