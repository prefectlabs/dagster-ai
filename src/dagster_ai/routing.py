"""Choose a model without trying requests or consulting installed SDKs."""

from typing import get_args

from .adapters import Adapter, DecisionAdapter, Embedder, Generator
from .backends import native
from .types import ConfigurationError

DECISIONS = {"decide", "classify", "label", "score"}
WRITING = {"cast", "extract", "enrich", "generate", "prompt", "summarize"}
SPECIALISTS = {
    "locate",
    "box",
    "rerank",
    "estimate",
    "forecast",
    "parse",
    "segment",
    "track",
    "fields",
}
OPERATIONS = DECISIONS | WRITING | (SPECIALISTS - {"box", "fields"}) | {"redact", "embed"}


def supports(adapter: Adapter, capability: str) -> bool:
    if capability not in adapter.capabilities:
        return False
    if capability == "generate":
        return isinstance(adapter, Generator)
    if capability == "embed":
        return isinstance(adapter, Embedder)
    if capability in DECISIONS or capability == "detect":
        return isinstance(adapter, DecisionAdapter) and not isinstance(
            adapter, (Generator, Embedder)
        )
    return capability in SPECIALISTS


def profile(name: str, adapters: dict[str, Adapter]) -> set[str]:
    """Positive evidence only for automatic selection. Unlisted IDs can still be pinned."""
    if name in adapters:
        adapter = adapters[name]
        return {op for op in adapter.capabilities if supports(adapter, op)}

    specialist = native(name)
    if specialist is not None:
        return set(specialist.capabilities)
    return pydantic_capabilities(name)


def pydantic_capabilities(name: str) -> set[str]:
    """Recognize provider model IDs independently of the SDKs installed on this worker."""
    from pydantic_ai.embeddings import KnownEmbeddingModelName
    from pydantic_ai.models import KnownModelName

    provider, _, identifier = name.partition(":")
    if not identifier:
        raise ConfigurationError(f"unknown model {name!r} in models")
    known = name in get_args(KnownModelName.__value__)
    if provider in {"typesafe", "system-one"} or (known and provider.endswith("-decisions")):
        if name == "typesafe:jev-1.14.0":
            return DECISIONS | {"box"}
        return DECISIONS
    if name in get_args(KnownEmbeddingModelName.__value__) or provider == "sentence-transformers":
        return {"embed"}
    # Pydantic AI's model catalogs rotate. Retain support for the documented example IDs.
    if known or name in {
        "openai:gpt-4o-mini",
        "openai-chat:gpt-4o-mini",
        "openai-responses:gpt-4o-mini",
        "anthropic:claude-sonnet-4-5",
        "google:gemini-2.5-flash",
    }:
        return {"generate"}
    return set()


def choose(ai, operation, model=None, *, capability=None, field=None, schema=None):
    """Return the model ID and work to dispatch. A binding is a commitment, not a hint."""
    capability = capability or ("generate" if operation in WRITING else operation)
    role = ""
    if capability == "generate":
        role = ai.llm or ai.generator
    elif capability in DECISIONS:
        role = ai.decision_model
    elif capability == "embed":
        role = ai.embedding_model
    override = ai.operation_models.get(operation)
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ConfigurationError(f"{operation}: expected a nonempty model ID")
    pinned = model or override or role
    label = field or operation
    candidates = [pinned] if pinned else ai.models
    bindings = ai._adapters()
    reason = ""
    for name in candidates:
        features = profile(name, bindings)
        work = capability
        if operation == "cast" and schema and "fields" in features:
            work = "fields"
        if not pinned and work not in features:
            continue
        if operation == "redact" and (name not in bindings or bindings[name].external):
            reason = "redaction requires a local decision adapter"
            if pinned:
                raise ConfigurationError(reason)
            continue
        if work == "fields":
            adapter = bindings.get(name) or native(name, work)
            if adapter and (error := adapter.schema_error(schema)):
                reason = f"{name} {error}"
                if pinned:
                    raise ConfigurationError(f"{label}: {reason}")
                continue
        ai.route(name, work, label)
        return name, work
    needed = {
        "locate": "exact text spans",
        "box": "an image bounding box",
        "estimate": "prediction quantiles",
    }.get(capability, capability)
    raise ConfigurationError(
        f"{label}: no compatible model for {needed}. "
        + (reason + ". " if reason else "")
        + f"Pass model=, set operation_models['{operation}'] or configure models in priority order."
    )
