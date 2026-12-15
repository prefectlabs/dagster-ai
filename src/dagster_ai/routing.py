"""Select compatible models from a client’s configuration without making requests."""

from .adapters import Adapter, DecisionAdapter, Embedder, Generator
from .backends import native
from .types import ConfigurationError

DECISIONS = {"decide", "classify", "label", "score"}
WRITING = {"cast", "extract", "generate", "prompt", "summarize"}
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


OPENAI = "openai:gpt-6.1-terra"
ANTHROPIC = "anthropic:claude-sonnet-5-5"
EMBEDDING = "openai:text-embedding-3-large"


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
    """Ask the registered adapter, specialist backend or Pydantic AI."""
    if name in adapters:
        adapter = adapters[name]
        return {op for op in adapter.capabilities if supports(adapter, op)}

    specialist = native(name)
    if specialist is not None:
        return set(specialist.capabilities)
    from .providers import pydantic_capabilities

    features = set(pydantic_capabilities(name))
    if native(name, "box") is not None:
        features.add("box")
    return features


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
    candidates = [pinned] if pinned else ai.models or ()
    defaults = ai._default_models() if not pinned and operation != "redact" else None
    if defaults is not None:
        candidates = defaults
        if capability == "embed" and EMBEDDING not in candidates:
            raise ConfigurationError("embed: set OPENAI_API_KEY or configure an embedding model.")
        if not candidates and capability in DECISIONS | {"generate"}:
            raise ConfigurationError(
                f"{label}: set OPENAI_API_KEY or ANTHROPIC_API_KEY on the worker "
                "or configure a model explicitly."
            )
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
