"""Adapters are trusted application code. Remote bindings are opt-in."""

from dataclasses import dataclass
from typing import ClassVar

from .types import Reply, Request


@dataclass(frozen=True)
class Adapter:
    revision: str
    estimated_cost: float | None = None
    capabilities: ClassVar[frozenset[str]] = frozenset()
    external: ClassVar[bool] = False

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

    def invoke(self, request):
        from .providers import invoke

        return invoke(self.revision, request)
