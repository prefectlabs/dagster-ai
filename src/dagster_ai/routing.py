"""Select compatible models from a client’s configuration without making requests."""

from .adapters import Adapter, DecisionAdapter, Embedder, Generator
from .models import NATIVE_CAPABILITIES, guidance, native
from .models.extraction import Extractor
from .types import ConfigurationError

DECISIONS = {"decide", "classify", "label", "score"}
WRITING = {"cast", "extract", "sample", "prompt", "summarize"}
SPECIALISTS = NATIVE_CAPABILITIES - {"box", "fields", "rank"}
OPERATIONS = DECISIONS | WRITING | SPECIALISTS | {"redact", "embed", "rank", "sentiment", "match"}


OPENAI = "openai:gpt-6.1-terra"
ANTHROPIC = "anthropic:claude-sonnet-5-5"
EMBEDDING = "openai:text-embedding-3-large"


def supports(adapter: Adapter, capability: str) -> bool:
    if capability not in adapter.capabilities:
        return False
    if capability == "generate":
        return isinstance(adapter, Generator)
    if capability == "extract":
        return isinstance(adapter, Extractor)
    if capability == "embed":
        return isinstance(adapter, Embedder)
    if capability in DECISIONS or capability == "detect":
        return isinstance(adapter, DecisionAdapter) and not isinstance(
            adapter, (Generator, Embedder)
        )
    return capability in NATIVE_CAPABILITIES


def profile(name: str, adapters: dict[str, Adapter]) -> set[str]:
    """Ask the registered adapter, specialized model, or Pydantic AI."""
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


def choose(
    ai,
    operation,
    model=None,
    *,
    capability=None,
    field=None,
    schema=None,
    output=None,
    instructions="",
):
    """Return the model ID and work to dispatch. A binding is a commitment, not a hint."""
    capability = capability or ("generate" if operation in WRITING else operation)
    role = ""
    if capability == "generate":
        role = ai.llm or ai.generator
    elif capability in DECISIONS:
        role = ai.decision_model
    elif capability == "embed":
        role = ai.embedding_model
    elif operation == "rank":
        role = ai.llm or ai.generator or ai.decision_model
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
        if not candidates and capability in DECISIONS | {"generate", "rank"}:
            raise ConfigurationError(
                f"{label}: set OPENAI_API_KEY or ANTHROPIC_API_KEY on the worker "
                "or configure a model explicitly."
            )
    bindings = ai._adapters()
    reason = ""
    for name in candidates:
        features = profile(name, bindings)
        work = capability
        if operation == "rank":
            # Respect model order. A general model that can also simulate
            # decisions should see the whole list in one structured request.
            work = next((op for op in ("rank", "generate", "score") if op in features), "rank")
            if not features and name == role:
                # An explicitly assigned role can name a Pydantic AI model
                # newer than its installed catalog. Verify it through that role.
                work = "generate" if ai.llm or ai.generator else "score"
        if operation == "extract" and "extract" in features:
            adapter = bindings[name]
            if not isinstance(adapter, Extractor):
                raise ConfigurationError("expected an extraction adapter")
            if adapter.output is not output or instructions.strip():
                reason = f"{name} requires {adapter.output.__name__} without free-form instructions"
                if pinned:
                    raise ConfigurationError(f"{label}: {reason}")
                continue
            work = "extract"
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
    hint = guidance(capability)
    setting = ""
    if capability in DECISIONS:
        setting = "decision_model or "
        if ai.llm or ai.generator:
            hint = "llm is not used for decisions."
    raise ConfigurationError(
        f"{label}: no compatible model. "
        + (hint + " " if hint else "")
        + (reason + ". " if reason else "")
        + f"Pass model=, set {setting}operation_models['{operation}'] "
        "or configure models in priority order."
    )
