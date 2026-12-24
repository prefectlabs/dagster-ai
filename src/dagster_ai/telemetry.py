"""Account for one public operation, even when it fans out over several model calls."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from threading import RLock
from time import perf_counter
from typing import Any, TypeVar, cast

import dagster as dg

from .types import ConfigurationError, digest


@dataclass
class Measurement:
    redactions: dict[str, int] = field(default_factory=dict)
    inputs: int = 0
    outputs: int = 0
    events: list[dict] = field(default_factory=list)


capture: ContextVar[Measurement | None] = ContextVar("context_measurement", default=None)
_target: ContextVar[dg.AssetKey | None] = ContextVar("context_asset", default=None)
_lock = RLock()


@contextmanager
def metadata_for(asset_key: str | dg.AssetKey):
    """Attribute operations inside a multi-asset to a specific output."""
    token = _target.set(dg.AssetKey.from_coercible(asset_key))
    try:
        yield
    finally:
        _target.reset(token)


def record_redactions(counts):
    measurement = capture.get()
    if measurement is not None:
        measurement.redactions.update(counts)


def count_rows(inputs, outputs):
    measurement = capture.get()
    if measurement is not None:
        measurement.inputs = inputs
        measurement.outputs = outputs


def _asset():
    try:
        ctx = dg.AssetExecutionContext.get()
    except dg.DagsterInvariantViolationError:
        return None
    if not ctx.has_assets_def:
        return None
    keys = ctx.selected_asset_keys
    key = _target.get()
    if key is None:
        if len(keys) != 1:
            return None
        key = next(iter(keys))
    if key not in keys:
        raise ConfigurationError("select a materializing asset for metadata")
    return ctx, ctx.output_for_asset_key(key)


def _usage(previous, events):
    """Account only for dispatched requests, including attempts made before a fallback."""
    attempts = [e for e in events if e.get("dispatched")]
    counts = {
        "model_calls": len(attempts),
        "cache_hits": sum(bool(e.get("hit")) for e in events),
        "generation_calls": sum(e["operation"] == "generate" for e in attempts),
        "embedding_calls": sum(e["operation"] == "embed" for e in attempts),
        "decisions": sum(e["decisions"] for e in attempts),
        "unresolved": sum("reason" in e or e.get("error") == "Unresolved" for e in events),
        "errors": sum("error" in e and e["error"] != "Unresolved" for e in events),
    }
    if any("tool_calls" in e for e in attempts) or "tool_calls" in previous:
        counts["tool_calls"] = sum(e.get("tool_calls", 0) for e in attempts)
    if any(e["operation"] == "detect" for e in events) or "detection_calls" in previous:
        counts["detection_calls"] = sum(e["operation"] == "detect" for e in attempts)
    totals = {k: previous.get(k, 0) + v for k, v in counts.items()}
    for metric in ("input_tokens", "output_tokens", "tokens", "estimated_cost"):
        values = [previous.get(metric, 0), *(e.get(metric) for e in attempts)]
        totals[metric] = "unknown" if None in values or "unknown" in values else sum(values)
    return totals


def _publish(ctx, output, ai, operation, measurement: Measurement, elapsed, failed) -> None:
    events = measurement.events
    previous = ctx.get_output_metadata(output) or {}
    totals = _usage({k.removeprefix("ai/"): v for k, v in previous.items()}, events)
    data: dict = {}

    def add(name, delta):
        key = "ai/" + name
        data[key] = previous.get(key, 0) + delta

    def include(name, values):
        key = "ai/" + name
        data[key] = sorted(set(previous.get(key, [])) | set(values))

    previous_verbs = previous.get("ai/operations", "")
    data["ai/operations"] = ", ".join(
        sorted(set(previous_verbs.split(", ") if previous_verbs else ()) | {operation})
    )
    if operation == "redact":
        add("redactions", sum(measurement.redactions.values()))
        counts = dict(previous.get("ai/redactions_by_type", {}))
        for kind, count in measurement.redactions.items():
            counts[kind] = counts.get(kind, 0) + count
        data["ai/redactions_by_type"] = counts
    confidence = [
        e["confidence"]
        for e in events
        if e.get("confidence") is not None and e["operation"] in ("classify", "score")
    ]
    if confidence:
        data["ai/min_confidence"] = min(previous.get("ai/min_confidence", 1.0), min(confidence))
    data["ai/model_calls"] = totals["model_calls"]
    data["ai/cache_hits"] = totals["cache_hits"]
    data["ai/elapsed_ms"] = round(previous.get("ai/elapsed_ms", 0) + elapsed * 1000, 3)
    for metric in ("input_tokens", "output_tokens", "tokens", "estimated_cost"):
        data["ai/" + metric] = totals[metric]
    add("inputs", measurement.inputs)
    add("outputs", measurement.outputs)
    data.update({"ai/" + k: v for k, v in totals.items()})
    add("failed_operations", int(failed))
    include("models", [e["model"] for e in events])
    include("model_versions", [e.get("reported_revision") or e["revision"] for e in events])
    include("prompt_versions", [ai.prompt_version])
    include("schema_versions", [e["schema"] for e in events if e.get("schema")])
    if events:
        by_model = dict(previous.get("ai/model_usage", {}))
        grouped: dict[str, list] = {}
        for event in events:
            grouped.setdefault(event["model"], []).append(event)
        for name, group in grouped.items():
            by_model[name] = _usage(by_model.get(name, {}), group)
        data["ai/model_usage"] = by_model
        ref = digest([ctx.run.run_id, output, operation, events])
        ai.runtime.store.put("runs", ref, events)
        include("provenance", [ref])
    ctx.add_output_metadata(data, output_name=output)
    if failed:
        ctx.log.warning(
            f"AI {operation} failed after {elapsed * 1000:.1f} ms. "
            f"Asset totals so far include {totals['model_calls']} calls and {totals['tokens']} tokens."
        )


F = TypeVar("F", bound=Callable[..., Any])


def observed(fn: F) -> F:
    """Aggregate into Dagster's own per-output accumulator. No process-global run state."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        target = None if capture.get() is not None else _asset()
        if target is None:
            return fn(self, *args, **kwargs)
        measurement = Measurement()
        token = capture.set(measurement)
        started = perf_counter()
        failed = True
        try:
            result = fn(self, *args, **kwargs)
            failed = False
            return result
        finally:
            capture.reset(token)
            elapsed = perf_counter() - started
            with _lock:
                _publish(*target, self, fn.__name__.lstrip("_"), measurement, elapsed, failed)

    return cast(F, wrapper)
