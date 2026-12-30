"""Normalize decision evidence before routing or reading the cache."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import Field, fields, is_dataclass, replace
from typing import Any, ClassVar, Protocol

from pydantic import BaseModel, RootModel
from pydantic_core import PydanticSerializationError

from .inputs import DecisionInput, input_account
from .plan import Job
from .routing import choose
from .types import BudgetExceeded, ConfigurationError, Source, exceeds


class _Dataclass(Protocol):
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]


_Item = str | int | float | Mapping[str, object] | BaseModel | _Dataclass
Evidence = _Item | Sequence[_Item]


def _json(value):
    """Snapshot JSON values without coercing keys or invoking arbitrary __str__ methods."""
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ConfigurationError("decision evidence requires string keys")
        return {key: _json(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(child) for child in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ConfigurationError("expected JSON decision evidence")


def _record(value):
    if isinstance(value, RootModel):
        if not isinstance(value.root, Mapping):
            raise ConfigurationError("expected a mapping root for decision evidence")
        value = value.root
    elif isinstance(value, BaseModel):
        value = value.model_dump(mode="json", by_alias=False, include=set(type(value).model_fields))
    elif is_dataclass(value) and not isinstance(value, type):
        value = {
            f.name: getattr(value, f.name)
            for f in fields(value)
            if f.init and f.repr and not f.name.startswith("_")
        }
    if not isinstance(value, Mapping):
        raise ConfigurationError("expected a record with JSON fields")
    return _json(value)


def _evidence(ai, value):
    """Keep list elements together, retaining source versions only in the cache key."""
    if isinstance(value, (str, Source)):
        source = ai._sources(value)[0]
        return (
            {"text": source.text},
            [source.account, source.id, source.version],
            len(source.text.encode()),
        )
    account = input_account(value, ai.account)
    versions = []
    try:
        if isinstance(value, (list, tuple)):
            items = []
            for i, item in enumerate(value):
                if isinstance(item, Source):
                    source = ai._sources(item)[0]
                    versions.append([i, source.account, source.id, source.version])
                    items.append(source.text)
                elif type(item) in (int, float, bool, str):
                    items.append(item)
                else:
                    items.append(_record(item))
            if len({v[1] for v in versions}) > 1:
                raise ConfigurationError("account mismatch")
            state = {"items": items}
        elif type(value) in (int, float, bool):
            state = {"value": value}
        else:
            state = _record(value)
        account = input_account(state, account)
        size = len(json.dumps(state, ensure_ascii=False, allow_nan=False).encode())
        return state, ["record", account, versions], size
    except (PydanticSerializationError, TypeError, ValueError, RecursionError):
        raise ConfigurationError("expected JSON decision evidence") from None


def _authorize(ai, step, approved):
    for name in filter(None, (step.model, step.fallback)):
        adapter = ai.route(name, step.operation, step.field)
        if (adapter.external and approved is None) or (
            approved is not None and not set(step.inputs).issubset(approved)
        ):
            raise ConfigurationError(f"{step.field}: approve decision evidence in field_inputs")


def _field_step(ai, base, item):
    field = item.field
    if not isinstance(item.evidence, Mapping) or any(
        not isinstance(s, str) or not s.strip()
        for s in (item.identity, item.revision, field, item.question)
    ):
        raise ConfigurationError("supply an identity, revision, field, question, and record")
    if ai.require_redaction:
        ai.runtime.guard.check(field)
    short = ".".join(field.split(".")[-2:])

    def setting(mapping, default=None):
        return mapping.get(field, mapping.get(short, default))

    if setting(ai.questions, item.question) != item.question:
        raise ConfigurationError(f"{field}: conflicting decision question")
    step = replace(
        base,
        field=field,
        question=item.question,
        model=setting(ai.field_models, base.model),
        fallback=setting(ai.fallbacks, base.fallback),
    )
    return step, setting(ai.field_inputs)


def decision_batch(values, ai):
    """Read bounded inputs once. Multiple questions can refer to the same row."""
    rows = []
    identities = set()
    count = 0
    questions = 0
    for value in values:
        if isinstance(value, DecisionInput):
            if not isinstance(value.identity, str):
                raise ConfigurationError("supply a string row identity")
            # Even an empty evidence record costs two bytes. Bound streams
            # that keep supplying questions for the same row.
            questions += 1
            if exceeds(2 * questions, ai.max_bytes):
                raise BudgetExceeded("input limit")
            if value.identity not in identities:
                identities.add(value.identity)
                count += 1
        else:
            count += 1
        if exceeds(count, ai.max_rows):
            raise BudgetExceeded("row limit")
        rows.append(value)
    return rows, count


def decision_jobs(ai, inputs, base, retry_uncertain, *, model=None):
    size = 0
    default_model = None
    for item in inputs:
        if isinstance(item, DecisionInput):
            if base.question:
                raise ConfigurationError(
                    "supply a shared question or individual DecisionInput questions"
                )
            step, approved = _field_step(ai, base, item)
            state, _, length = _evidence(ai, item.evidence)
            identity = ["decision", item.identity, item.revision]
        else:
            step = base
            approved = ai.field_inputs.get(base.field)
            state, identity, length = _evidence(ai, item)
        if not step.question.strip():
            raise ConfigurationError("question required")
        # An explicit field binding can supply the only model for a question.
        if not step.model:
            if default_model is None:
                # The public operation owns the binding. Its mode determines the
                # capability, e.g. sentiment needs either classification or scoring.
                default_model, _ = choose(ai, base.field, model, capability=step.operation)
            step = replace(step, model=default_model)
        if step.model == step.fallback and step.fallback:
            raise ConfigurationError("fallback must be another decision binding")
        if retry_uncertain and not step.fallback:
            raise ConfigurationError("retry_uncertain requires a fallback decision model")
        size += length
        if exceeds(size, ai.max_bytes):
            raise BudgetExceeded("input limit")
        step = replace(step, inputs=tuple(state))
        if not isinstance(item, (str, Source)):
            _authorize(ai, step, approved)
        yield Job(step, state, identity)
