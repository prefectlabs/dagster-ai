"""Local event extraction with an optional CalOn engine."""

from dataclasses import dataclass

from ..types import ConfigurationError, InvalidResponse, Unresolved, digest
from .extraction import Extractor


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
                "CalOnEvents requires a loaded CalOn engine with extract_events. "
                "See https://dagster-ai.mintlify.site/modeling/fields#events-with-calon "
                "to install CalOn, then pass the loaded model as engine=."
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
