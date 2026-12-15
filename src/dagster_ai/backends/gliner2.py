"""Local relation extraction with an optional GLiNER2 engine."""

from dataclasses import dataclass, replace

from ..types import ConfigurationError, InvalidResponse, digest
from .extraction import Extractor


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
                "GLiNER2Relations requires a loaded GLiNER2 engine with batch_extract_relations. "
                "Install dagster-ai[gliner2] and pass the loaded model as engine=."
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
