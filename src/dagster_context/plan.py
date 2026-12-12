"""Compile a restricted generation schema and an ordered list of decisions."""

import types
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, create_model

from .types import Citation, ConfigurationError


def unwrap(annotation):
    if get_origin(annotation) in (Union, types.UnionType):
        args = get_args(annotation)
        if type(None) not in args or len(args) != 2:
            raise ConfigurationError(f"ambiguous union {annotation}")
        return next(a for a in args if a is not type(None)), True
    return annotation, False


def vocabulary(values):
    if isinstance(values, str):
        raise ConfigurationError("supply a vocabulary, not a string")
    values = tuple(v.value if isinstance(v, Enum) else v for v in values)
    if (
        not values
        or any(type(v) is not str or not v.strip() for v in values)
        or len(set(values)) != len(values)
    ):
        raise ConfigurationError("expected distinct nonempty string options")
    return values


def finite(t):
    if get_origin(t) is Literal:
        return vocabulary(get_args(t))
    if isinstance(t, type) and issubclass(t, Enum):
        return vocabulary(t)
    return ()


@dataclass
class Step:
    field: str
    operation: str
    model: str
    inputs: tuple[str, ...]
    question: str
    options: tuple[str, ...] = ()
    nullable: bool = False
    fallback: str = ""
    stage: int = 1


@dataclass
class Plan:
    output: type[BaseModel]
    generated: Any = None
    generator: str = ""
    steps: list[Step] = field(default_factory=list)
    containers: dict[str, tuple[bool, bool]] = field(default_factory=dict)
    citations: list[str] = field(default_factory=list)


def compile_plan(
    ai,
    output,
    base=None,
    *,
    field_models=None,
    field_inputs=None,
    questions=None,
    instructions="",
    generator=None,
    decision_model=None,
):
    extracting = base is None
    prefix = output.__name__ + "."
    qualified = output.__module__ + "." + output.__qualname__ + "."
    if not isinstance(output, type) or not issubclass(output, BaseModel):
        raise ConfigurationError("expected Pydantic output model")
    inherited = set() if extracting else set(base.model_fields)
    if "context" in output.model_fields:
        raise ConfigurationError("context is reserved for authorized sources")
    if not extracting and (
        not issubclass(output, base)
        or any(
            output.model_fields[k].annotation != v.annotation for k, v in base.model_fields.items()
        )
    ):
        raise ConfigurationError("enrichment must extend input without replacing fields")

    def scoped(mapping, strict=False):
        result = {}
        for key, val in (mapping or {}).items():
            if key.startswith(prefix):
                result[key[len(prefix) :]] = val
            elif strict and not key.startswith(qualified):
                raise ConfigurationError(f"unknown field {key}")
        result.update(
            {k[len(qualified) :]: v for k, v in (mapping or {}).items() if k.startswith(qualified)}
        )
        return result

    routes = {**scoped(ai.field_models), **scoped(field_models, True)}
    allowed = scoped(ai.field_inputs)
    projections = {**allowed, **scoped(field_inputs, True)}
    criteria = {**scoped(ai.questions), **scoped(questions, True)}
    fallbacks = scoped(ai.fallbacks)
    choices = scoped(ai.vocabularies)
    plan = Plan(output)
    decisions = {}
    facts = set(inherited)

    def walk(cls, path="", ancestors=()):
        if cls in ancestors:
            raise ConfigurationError("recursive schema")
        fields = {}
        for name, info in cls.model_fields.items():
            key = path + name
            if info.alias or info.validation_alias or info.serialization_alias:
                raise ConfigurationError(f"{key}: use unaliased field names")
            if key in inherited:
                continue
            t, nullable = unwrap(info.annotation)
            many = get_origin(t) is list
            inner = get_args(t)[0] if many else t
            opts = finite(inner)
            if key in choices:
                if inner is not str:
                    raise ConfigurationError(f"{key}: vocabulary requires str")
                opts = vocabulary(choices[key])
            if opts or t is bool:
                operation = ("label" if many else "classify") if opts else "decide"
                decisions[key] = (operation, opts, nullable, info.description)
                continue
            if inner is Citation:
                if many:
                    raise ConfigurationError("use a single citation per field")
                plan.citations.append(key)
                if not extracting:
                    continue
                prop = str
            elif isinstance(inner, type) and issubclass(inner, BaseModel):
                plan.containers[key] = (many, nullable)
                prop = walk(inner, key + ".", ancestors + (cls,))
                if prop is None:
                    if many or nullable:
                        raise ConfigurationError(
                            f"{key}: supply deterministic structure for optional or repeated decision-only groups"
                        )
                    continue
                if many:
                    prop = list[prop]
            elif inner in (str, int, float):
                prop = t
            else:
                raise ConfigurationError(f"{key}: unsupported field type {t}")
            if nullable:
                prop = prop | None
            if key not in plan.containers:
                facts.add(key)
            fields[name] = (
                prop,
                Field(
                    description="Exact unique source quote"
                    if inner is Citation
                    else info.description
                ),
            )
        if not fields:
            return None
        return create_model(
            cls.__name__ + "Facts",
            __config__=ConfigDict(extra="forbid", strict=True),
            __doc__=cls.__doc__,
            **fields,
        )

    facts_type = walk(output)
    for mapping in (routes, projections, criteria, fallbacks, choices):
        for key in mapping:
            if key not in decisions:
                raise ConfigurationError(f"unknown decision field {prefix + key}")
    if extracting and not plan.citations:
        raise ConfigurationError("extraction requires Citation evidence")
    if facts_type:
        plan.generator = generator or ai.generator
        plan.generated = create_model(
            "Batch",
            __config__=ConfigDict(extra="forbid", strict=True),
            records=(list[facts_type], ...),
        )
    pending = {}
    for key, (op, options, nullable, description) in decisions.items():
        model = routes.get(key, decision_model or ai.decision_model)
        ai.route(model, op, prefix + key)
        fallback = fallbacks.get(key, "")
        if fallback == model:
            raise ConfigurationError(f"{key}: fallback must be another decision binding")
        if fallback:
            ai.route(fallback, op, prefix + key)
        question = criteria.get(key, description or instructions)
        if not question or not question.strip():
            raise ConfigurationError(f"{prefix + key}: supply criteria")
        if instructions and question != instructions:
            question += "\n" + instructions
        implicit = sorted(
            f
            for f in facts
            if all(
                not many or not f.startswith(p + ".") or key.startswith(p + ".")
                for p, (many, _) in plan.containers.items()
            )
        )
        if not extracting:
            implicit.append("context")
        inputs = tuple(projections.get(key, implicit))
        if not inputs or any(
            i not in (facts | set(decisions) | ({"context"} if not extracting else set()))
            for i in inputs
        ):
            raise ConfigurationError(f"{key}: unknown or empty projection")
        if key in allowed and not set(inputs) <= set(allowed[key]):
            raise ConfigurationError(f"{key}: projection exceeds policy")
        for p, (many, _) in plan.containers.items():
            if many and not key.startswith(p + ".") and any(i.startswith(p + ".") for i in inputs):
                raise ConfigurationError("cross-list dependency")
        pending[key] = Step(key, op, model, inputs, question, options, nullable, fallback)
    stages = {}
    while pending:
        ready = [k for k, s in pending.items() if not set(s.inputs) & pending.keys()]
        if not ready:
            raise ConfigurationError("cyclic field inputs")
        for k in ready:
            step = pending.pop(k)
            step.stage = 1 + max((stages.get(i, 0) for i in step.inputs), default=0)
            stages[k] = step.stage
            plan.steps.append(step)
    if facts_type:
        ai.route(plan.generator, "generate", prefix + "facts")
    return plan
