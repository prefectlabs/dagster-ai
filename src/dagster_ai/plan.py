"""Compile a restricted generation schema and an ordered list of decisions."""

import types
from collections.abc import Callable
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from random import randint
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel, ConfigDict, Field, create_model

from .routing import choose
from .types import Citation, ConfigurationError, Rubric, vocabulary


def unwrap(annotation):
    if get_origin(annotation) in (Union, types.UnionType):
        args = get_args(annotation)
        if type(None) not in args or len(args) != 2:
            raise ConfigurationError(f"ambiguous union {annotation}")
        return next(a for a in args if a is not type(None)), True
    return annotation, False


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
class Job:
    """One model request in a stage. Only validated responses enter the cache."""

    step: Step
    state: dict
    identity: list
    schema: dict | None = None
    validate: Callable | None = None
    cache: bool = True


@dataclass
class Plan:
    output: type[BaseModel]
    generated: Any = None
    schema: dict = field(default_factory=dict)
    generator: str = ""
    work: str = "generate"
    steps: list[Step] = field(default_factory=list)
    containers: dict[str, tuple[bool, bool]] = field(default_factory=dict)
    citations: list[str] = field(default_factory=list)
    instruction: str = ""
    internal_quote: bool = False
    use_text: bool = False
    scalar: bool = False
    dataclass_type: Any = None

    sample_size: int | None = None
    additional: list["Plan"] = field(default_factory=list)

    def fact_plans(self):
        return [self, *self.additional] if self.generated else []

    def generation_step(self, state):
        instruction = self.instruction
        if self.sample_size == 1:
            # Draw independently per context, even when several workers see the same task.
            position = randint(1, 8)
            instruction += (
                "\nFor this single draw, consider a varied shortlist of eight valid examples."
                f" Return only item {position} from that shortlist. If fewer examples are possible,"
                " reuse valid candidates to fill the shortlist. Never return the shortlist itself."
            )
        return Step(self.work, self.work, self.generator, tuple(state), instruction)

    def convert(self, item):
        if self.scalar:
            return item.value
        if self.dataclass_type:
            return self.dataclass_type(**vars(item))
        return item


def target_model(target, instructions, *, casting=False):
    if target is str and not instructions.strip():
        raise ConfigurationError("supply instructions for a string target")
    if target in (str, float, int) or (
        casting and get_origin(target) is list and get_args(target) in ((str,), (float,), (int,))
    ):
        return create_model("Scalar", value=(target, ...)), True, None
    if is_dataclass(target) and isinstance(target, type):
        hints = get_type_hints(target, include_extras=True)
        attrs = {f.name: (hints[f.name], ...) for f in fields(target) if f.init}
        model = create_model(target.__name__, __module__=target.__module__, **attrs)
        model.__qualname__ = target.__qualname__
        return model, False, target
    if not isinstance(target, type) or not issubclass(target, BaseModel):
        raise ConfigurationError("expected a record or scalar target")
    return target, False, None


def sample_instructions(n: int, vary_by: str | None) -> str:
    """Describe the population separately from the differences within one batch."""
    variation = (
        f"Vary the examples by {vary_by.strip()}."
        if vary_by
        else "Choose two or three properties that meaningfully distinguish examples of this kind."
    )
    return (
        f"Generate exactly {n} examples. Treat the description and context as a brief for"
        " creating examples. Expand even a short brief into specific, complete items of the"
        " requested type. For hypothetical examples, invent plausible details that fit"
        " together within each record. For a real category, choose known members and use"
        " accurate attributes. Do not invent facts to make the set more varied.\n"
        f"{variation} Consider a range of values for each property, then cover different"
        " combinations before repeating one. Include less obvious examples instead of"
        " defaulting to the most famous answers. Vary the substance, not just the wording."
        " Keep the user's constraints and return only the requested fields."
    )


def compile_plan(
    ai,
    output,
    *,
    field_models=None,
    field_inputs=None,
    questions=None,
    instructions="",
    casting=False,
    prompting=False,
    sample_size=None,
    vary_by=None,
    generator=None,
    decision_model=None,
):
    extracting = not casting
    output, scalar, dataclass_type = target_model(output, instructions, casting=casting)
    prefix = output.__name__ + "."
    qualified = output.__module__ + "." + output.__qualname__ + "."
    if not isinstance(output, type) or not issubclass(output, BaseModel):
        raise ConfigurationError("expected Pydantic output model")
    if "context" in output.model_fields:
        raise ConfigurationError("context is reserved for authorized sources")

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
    plan = Plan(output, scalar=scalar, dataclass_type=dataclass_type)
    if sample_size is not None:
        plan.sample_size = sample_size
        action = sample_instructions(sample_size, vary_by)
    elif extracting:
        action = "Extract zero or more records."
    else:
        action = (
            "Transform the entire input into exactly one record. Preserve its meaning, "
            "structure and order. Interpret written numbers and units in context. "
            "Use whole numbers for integers. Return string values as plain text unless "
            "a different format is requested."
        )
    plan.instruction = (action + "\n" + instructions).strip()
    decisions = {}
    facts: set[str] = set()

    def walk(cls, path="", ancestors=()):
        if cls in ancestors:
            raise ConfigurationError("recursive schema")
        fields = {}
        for name, info in cls.model_fields.items():
            key = path + name
            if info.alias or info.validation_alias or info.serialization_alias:
                raise ConfigurationError(f"{key}: use unaliased field names")
            t, nullable = unwrap(info.annotation)
            many = get_origin(t) is list
            inner = get_args(t)[0] if many else t
            opts = finite(inner)
            if key in choices:
                if inner is not str:
                    raise ConfigurationError(f"{key}: vocabulary requires str")
                opts = vocabulary(choices[key])
            rubrics = [rule for rule in info.metadata if isinstance(rule, Rubric)]
            if rubrics:
                if len(rubrics) != 1 or t is not float:
                    raise ConfigurationError(f"{key}: use one rubric on a float")
                decisions[key] = ("score", rubrics[0].levels, nullable, info.description)
                continue
            if opts or t is bool:
                operation = ("label" if many else "classify") if opts else "decide"
                decisions[key] = (operation, opts, nullable, info.description)
                continue
            if inner is Citation:
                if many:
                    raise ConfigurationError("use a single citation per field")
                plan.citations.append(key)
                if casting:
                    raise ConfigurationError("use extract for records with citations")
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
    split = {}
    if casting and not prompting and sample_size is None and facts_type:
        for key in list(routes):
            if key in facts_type.model_fields and key not in plan.containers:
                split[key] = routes.pop(key)
    for mapping in (routes, projections, criteria, fallbacks, choices):
        for key in mapping:
            if key not in decisions:
                raise ConfigurationError(f"unknown decision field {prefix + key}")
    if extracting and not plan.citations:
        if not facts_type or "dc_evidence" in output.model_fields:
            raise ConfigurationError("extraction needs an open field and reserves dc_evidence")
        facts_type = create_model(
            facts_type.__name__ + "WithEvidence",
            __base__=facts_type,
            dc_evidence=(
                str,
                Field(description="Exact unique source quote supporting this record"),
            ),
        )
        plan.internal_quote = True
        plan.citations.append("dc_evidence")
    if casting and not facts_type:
        if sample_size is not None:
            raise ConfigurationError("each example needs at least one open field")
        if "text" in output.model_fields:
            raise ConfigurationError("text is reserved for the source in decision-only casts")
        plan.use_text = True
        facts.add("text")
    if facts_type:
        if sample_size is not None:
            verb = "sample"
        elif prompting:
            verb = "prompt"
        elif casting:
            verb = "cast"
        else:
            verb = "extract"
        groups: dict[str | None, dict[str, Any]] = {}
        for key, info in facts_type.model_fields.items():
            groups.setdefault(split.get(key, generator), {})[key] = (info.annotation, info)
        for index, (binding, group_fields) in enumerate(groups.items()):
            part = plan
            if index:
                part = Plan(output, instruction=plan.instruction)
                plan.additional.append(part)
            target = (
                facts_type
                if len(groups) == 1
                else create_model(
                    facts_type.__name__,
                    __config__=ConfigDict(extra="forbid", strict=True),
                    **group_fields,
                )
            )
            part.generated = create_model(
                "Batch",
                __config__=ConfigDict(extra="forbid", strict=True),
                records=(list[target], Field(min_length=sample_size, max_length=sample_size)),
            )
            part.schema = part.generated.model_json_schema()
            part.generator, part.work = choose(
                ai,
                verb,
                binding,
                field=prefix + (next(iter(group_fields)) if split else "facts"),
                schema=part.schema,
                output=output,
                instructions=instructions,
            )
    include_context = prompting and facts_type is not None
    pending = {}
    for key, (op, options, nullable, description) in decisions.items():
        model, _ = choose(ai, op, routes.get(key, decision_model), field=prefix + key)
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
        if include_context:
            implicit.append("context")
        inputs = tuple(projections.get(key, implicit))
        if not inputs or any(
            i not in (facts | set(decisions) | ({"context"} if include_context else set()))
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
    return plan
