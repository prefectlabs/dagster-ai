"""Adapters are trusted application code. Remote bindings are opt-in."""

from dataclasses import dataclass, replace
from typing import ClassVar

from .types import Reply, Request, digest


@dataclass(frozen=True)
class Adapter:
    revision: str
    estimated_cost: float | None = None
    capabilities: ClassVar[frozenset[str]] = frozenset()
    external: ClassVar[bool] = False

    def batch_key(self, request: Request, identity: list) -> str | None:
        """Opt in to sharing a call among compatible cache misses."""
        return None

    def batch_limit(self, request: Request) -> int | None:
        """Maximum compatible inputs per dispatch. None keeps the full group."""
        return None

    def combine(self, requests: list[Request]) -> Request:
        """Build a request whose reply contains one value per member, in order."""
        raise NotImplementedError

    def schema_error(self, schema: dict) -> str | None:
        """Explain why a fields adapter cannot produce this schema, without loading a model."""
        return None

    def check(self) -> None:
        """Validate dependencies on a cache miss without making a request."""

    def reservation(self, request: Request, size: int) -> int:
        return size + request.max_tokens

    def invoke(self, request: Request) -> Reply:
        raise NotImplementedError


class DecisionAdapter(Adapter):
    capabilities = frozenset({"decide", "classify", "label"})


class Generator(Adapter):
    capabilities = frozenset({"generate"})


class Embedder(Adapter):
    capabilities = frozenset({"embed"})


class StructuredGenerator(Generator):
    """Optional named binding for a Pydantic AI model ID."""

    external = True

    def invoke(self, request):
        from .providers import invoke

        return invoke(self.revision, request)


class PydanticDecision(DecisionAdapter):
    capabilities = DecisionAdapter.capabilities | {"score"}
    external = True

    def batch_key(self, request: Request, identity: list) -> str | None:
        # Jev accepts several Noul questions about one state. Different
        # projections of the same row may have different field permissions.
        if (
            request.operation == "decide"
            and identity[:1] == ["decision"]
            and (
                self.revision.startswith("typesafe:")
                or (isinstance(self, Jev) and ":" not in self.revision)
            )
        ):
            return digest([identity, request.state])
        return None

    def combine(self, requests: list[Request]) -> Request:
        return replace(requests[0], question="", options=tuple(r.question for r in requests))

    def invoke(self, request):
        from .providers import invoke

        return invoke(self.revision, request)


class Jev(PydanticDecision):
    """Compatibility binding for an unprefixed Jev version."""

    def invoke(self, request):
        from .providers import invoke

        return invoke(
            self.revision if ":" in self.revision else f"typesafe:{self.revision}", request
        )


class PydanticEmbedder(Embedder):
    external = True

    def batch_key(self, request, identity):
        # Only opt in where a list is one provider request. Some providers
        # implement the same Python interface with one call per input.
        if self.revision.startswith("openai:"):
            return digest([identity[0], request.question])
        return None

    def batch_limit(self, request):
        return 32

    def combine(self, requests):
        return replace(requests[0], state={"texts": [r.state["text"] for r in requests]})

    def invoke(self, request):
        from .providers import invoke

        return invoke(self.revision, request)
