"""Local extraction adapters for typed records with source spans."""

from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from pydantic import BaseModel

from ..adapters import Adapter
from ..types import Citation, ConfigurationError, InvalidResponse, Reply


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
    estimated_cost: float | None = 0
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
