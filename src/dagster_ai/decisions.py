"""Normalize Boolean evidence before routing or reading the cache."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import Field, dataclass, fields, is_dataclass, replace
from typing import Any, ClassVar, Protocol

from pydantic import BaseModel
from pydantic_core import PydanticSerializationError

from .plan import Step
from .telemetry import count_rows, observed
from .types import BudgetExceeded, ConfigurationError, Source, digest


class _Dataclass(Protocol):
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]


Evidence = str | int | float | Mapping[str, object] | BaseModel | _Dataclass


@dataclass(frozen=True, kw_only=True)
class DecisionInput:
    """One question about an opaque row identity, with its projected evidence."""

    identity: str
    field: str
    revision: str
    question: str
    evidence: Mapping[str, object]


def _json(value, account):
    """Snapshot JSON values without coercing keys or invoking arbitrary __str__ methods."""
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ConfigurationError("decision evidence requires string keys")
        if account and value.get("account") and value["account"] != account:
            raise ConfigurationError("account mismatch")
        return {key: _json(child, account) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(child, account) for child in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ConfigurationError("expected JSON decision evidence")


def _record(value, account):
    try:
        if isinstance(value, DecisionInput):
            raise ConfigurationError("use decide_many for DecisionInput")
        if isinstance(value, BaseModel):
            value = value.model_dump(
                mode="json", by_alias=False, include=set(type(value).model_fields)
            )
        elif is_dataclass(value) and not isinstance(value, type):
            value = {
                f.name: getattr(value, f.name)
                for f in fields(value)
                if f.init and f.repr and not f.name.startswith("_")
            }
        elif type(value) in (int, float, bool):
            value = {"value": value}
        if not isinstance(value, Mapping):
            raise ConfigurationError("expected text, a source, a record or a scalar")
        state = _json(value, account)
        size = len(json.dumps(state, ensure_ascii=False, allow_nan=False).encode())
        return state, size
    except (PydanticSerializationError, TypeError, ValueError, RecursionError):
        raise ConfigurationError("expected JSON decision evidence") from None


def _authorize(ai, step, approved):
    for name in filter(None, (step.model, step.fallback)):
        adapter = ai.route(name, "decide", step.field)
        if (adapter.external and approved is None) or (
            approved is not None and not set(step.inputs).issubset(approved)
        ):
            raise ConfigurationError(f"{step.field}: approve decision evidence in field_inputs")


def direct_jobs(ai, inputs, step):
    one = isinstance(inputs, (str, BaseModel, Mapping, int, float)) or is_dataclass(inputs)
    if not one and (
        not isinstance(inputs, Iterable) or isinstance(inputs, (bytes, bytearray, memoryview))
    ):
        raise ConfigurationError("expected decision evidence or a batch")
    jobs = []
    size = 0
    for row in [inputs] if one else inputs:
        if len(jobs) >= ai.max_rows:
            raise BudgetExceeded("row limit")
        if isinstance(row, (str, Source)):
            source = ai._sources(row)[0][0]
            size += len(source.text.encode())
            jobs.append((step, {"text": source.text}, [source.account, source.id, source.version]))
        else:
            state, length = _record(row, ai.account)
            size += length
            record = replace(step, inputs=tuple(state))
            _authorize(ai, record, ai.field_inputs.get("decide"))
            jobs.append((record, state, ["record", digest(state)]))
        if size > ai.max_bytes:
            raise BudgetExceeded("input limit")
    return jobs, one


def _decision_step(ai, item, state):
    field = item.field
    if ai.require_redaction:
        ai.runtime.guard.check(field)
    short = ".".join(field.split(".")[-2:])

    def setting(mapping, default=None):
        return mapping.get(field, mapping.get(short, default))

    if setting(ai.questions, item.question) != item.question:
        raise ConfigurationError(f"{field}: conflicting decision question")
    model = setting(ai.field_models, ai.decision_model)
    fallback = setting(ai.fallbacks, "")
    if fallback and fallback == model:
        raise ConfigurationError(f"{field}: fallback must be another decision binding")
    step = Step(field, "decide", model, tuple(state), item.question, fallback=fallback)
    _authorize(ai, step, setting(ai.field_inputs))
    return step


@observed
def decide_many(ai, items, on_error):
    if on_error not in ("raise", "record"):
        raise ConfigurationError("expected on_error='raise' or 'record'")
    jobs = []
    identities = []
    rows = set()
    size = 0
    for item in items:
        if not isinstance(item, DecisionInput) or not isinstance(item.evidence, Mapping):
            raise ConfigurationError("expected DecisionInput with projected evidence")
        if any(
            not isinstance(s, str) or not s.strip()
            for s in (item.identity, item.revision, item.field, item.question)
        ):
            raise ConfigurationError("supply an identity, revision, field and question")
        identities.append(item.identity)
        rows.add(item.identity)
        if len(rows) > ai.max_rows:
            raise BudgetExceeded("row limit")
        state, length = _record(item.evidence, ai.account)
        size += length
        if size > ai.max_bytes:
            raise BudgetExceeded("input limit")
        step = _decision_step(ai, item, state)
        jobs.append((step, state, ["decision", item.identity, item.revision]))

    count_rows(len(rows), 0)
    results = ai.runtime.decisions(
        jobs, details=True, retry_uncertain=ai.retry_uncertain, record_errors=on_error == "record"
    )
    count_rows(len(rows), len(results))
    return [
        replace(result, identity=identity)
        for identity, result in zip(identities, results, strict=True)
    ]
