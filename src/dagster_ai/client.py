import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, replace
from enum import Enum
from functools import wraps
from itertools import islice
from threading import RLock
from typing import TYPE_CHECKING, Literal, TypeVar, get_args, get_origin, overload

import dagster as dg
from pydantic import BaseModel, PrivateAttr, ValidationError
from typing_extensions import TypeForm

from .adapters import Adapter, DecisionAdapter, Embedder, Generator
from .decisions import DecisionInput, Evidence, decide_many, direct_jobs
from .fixtures import fixtures
from .plan import Step, compile_plan, finite, unwrap
from .prompting import prompt_source, text_result
from .redaction import Redactor, Text, derived, review
from .runtime import Runtime
from .telemetry import count_rows, observed, record_redactions
from .types import (
    BudgetExceeded,
    Chunk,
    Citation,
    ConfigurationError,
    Decision,
    InvalidResponse,
    Source,
    Unresolved,
    Vector,
    digest,
    vocabulary,
)

_runtime_lock = RLock()

T = TypeVar("T", bound=BaseModel)
Input = str | Source
V = TypeVar("V")


def generation_options(model, kwargs):
    if model:
        if "generator" in kwargs or "llm" in kwargs:
            raise ConfigurationError("specify a single language model")
        kwargs["generator"] = model
    if "llm" in kwargs:
        if "generator" in kwargs:
            raise ConfigurationError("specify a single language model")
        kwargs["generator"] = kwargs.pop("llm")
    return kwargs


def criteria(question, instructions):
    return "\n".join(x for x in (question, instructions) if x)


def bounded(items, limit):
    rows = list(islice(items, limit + 1))
    if len(rows) > limit:
        raise BudgetExceeded("row limit")
    return rows


def chunk(inputs: Input | Iterable[Source], *, size: int = 512) -> list[Chunk]:
    if size < 1:
        raise ConfigurationError("positive chunk size required")
    result = []
    for item in [inputs] if isinstance(inputs, (str, Source)) else inputs:
        source = Source.local(item) if isinstance(item, str) else item
        offset = 0
        for line in source.text.splitlines(keepends=True):
            length = len(line.rstrip("\r\n"))
            for i in range(0, length, size):
                result.append(
                    Chunk(source=source, start=offset + i, end=offset + min(i + size, length))
                )
            offset += len(line)
    return result


def positions(row, path):
    """Walk a dotted schema path with each repeated parent bound to one item."""
    parts = path.split(".")

    def walk(obj, n, env, indices):
        if obj is None:
            return
        if n == len(parts) - 1:
            yield obj, parts[n], env, indices
            return
        prefix = ".".join(parts[: n + 1])
        value = obj[parts[n]]
        if isinstance(value, list):
            for index, child in enumerate(value):
                yield from walk(child, n + 1, {**env, prefix: child}, indices + [index])
        else:
            yield from walk(value, n + 1, env, indices)

    yield from walk(row, 0, {}, [])


def project(row, path, env):
    obj = row
    for n, part in enumerate(path.split(".")):
        if obj is None:
            return None
        prefix = ".".join(path.split(".")[: n + 1])
        obj = env[prefix] if prefix in env else obj[part]
    return obj.model_dump(mode="json") if isinstance(obj, BaseModel) else obj


class AI(dg.ConfigurableResource):
    """A typed, scoped inference client. Subclass adapters() to install trusted bindings."""

    if TYPE_CHECKING:
        # Reuse both Dagster overloads, including completion for every asset option.
        asset = dg.asset
    else:

        @staticmethod
        @wraps(dg.asset, assigned=("__annotations__",), updated=())
        def asset(compute_fn=None, *, kinds=None, **kwargs):
            """Define a Dagster asset with the AI kind when a kind slot is available."""
            prefix = "dagster/kind/"
            tags = kwargs.get("tags") or {}
            existing = {key.removeprefix(prefix) for key in tags if key.startswith(prefix)}
            existing.update(kinds or ())
            if not kwargs.get("compute_kind") and "AI" not in existing and len(existing) < 3:
                kinds = {"AI", *(kinds or ())}
            return dg.asset(compute_fn, kinds=kinds, **kwargs)

    llm: str = ""
    generator: str = ""
    decision_model: str = ""
    embedding_model: str = ""
    field_models: dict[str, str] = {}
    questions: dict[str, str] = {}
    field_inputs: dict[str, list[str]] = {}
    vocabularies: dict[str, list[str]] = {}
    fallbacks: dict[str, str] = {}
    allowed_models: list[str] = []
    allow_external: bool = False
    require_redaction: bool = False
    tenant: str = "local"
    account: str = ""
    authority: str = "private"
    cache_path: str = ""
    cache_epoch: str = "1"
    prompt_version: str = "1"
    threshold: float = 0.90
    min_confidence: float | None = None
    retry_uncertain: bool = False
    concurrency: int = 4
    retries: int = 0
    timeout: float = 30.0
    max_rows: int = 1000
    max_requests: int = 1000
    max_bytes: int = 1000000
    max_tokens: int = 1000000
    output_tokens: int = 4096
    max_cost: float | None = None
    _runtime: Runtime | None = PrivateAttr(default=None)
    _bindings: dict[str, Adapter] = PrivateAttr(default_factory=dict)

    def for_partition(self, account: str):
        if self.account and self.account != account:
            raise ConfigurationError("account mismatch")
        return type(self)(**{**self.model_dump(), "account": account})

    def with_limits(self, **limits):
        """Create a scoped client with tighter limits and a fresh accounting window."""
        permitted = {
            "concurrency",
            "max_rows",
            "max_requests",
            "max_bytes",
            "max_tokens",
            "max_cost",
            "output_tokens",
            "retries",
            "timeout",
        }
        for name, value in limits.items():
            if (
                name not in permitted
                or value is None
                or (getattr(self, name) is not None and value > getattr(self, name))
            ):
                raise ConfigurationError(f"{name}: cannot raise or change deployment policy")
        return type(self)(**{**self.model_dump(), **limits})

    def adapters(self) -> dict[str, Adapter]:
        return {}

    def route(self, name, operation, field):
        if not self._bindings:
            custom = self.adapters()
            if any(k.startswith("fixture:") for k in custom):
                raise ConfigurationError("reserved fixture name")
            self._bindings = {**fixtures(), **custom}
        adapter = self._bindings.get(name)
        role = {"generate": Generator, "embed": Embedder}.get(operation, DecisionAdapter)
        if adapter is None and name and not name.startswith("fixture:"):
            if not self.allow_external or name not in self.allowed_models:
                raise ConfigurationError(f"{field}: provider denied or unregistered model {name}")
            from .providers import resolve

            adapter = resolve(name, role, field)
        if (
            not isinstance(adapter, role)
            or operation not in adapter.capabilities
            or (role is DecisionAdapter and isinstance(adapter, (Generator, Embedder)))
        ):
            raise ConfigurationError(
                f"{field}: missing {operation} capability on {name or 'unconfigured model'}"
            )
        if (self.allowed_models and name not in self.allowed_models) or (
            adapter.external and (not self.allow_external or name not in self.allowed_models)
        ):
            raise ConfigurationError(f"{field}: provider denied")
        if not adapter.revision or (
            adapter.estimated_cost is not None
            and (not math.isfinite(adapter.estimated_cost) or adapter.estimated_cost < 0)
        ):
            raise ConfigurationError("invalid adapter revision or cost")
        return adapter

    @property
    def runtime(self) -> Runtime:
        if self._runtime is None:
            if (
                not 0.5 < self.threshold <= 1
                or (self.min_confidence is not None and not 0 <= self.min_confidence <= 1)
                or (self.generator and self.llm and self.generator != self.llm)
                or min(self.concurrency, self.timeout, self.max_rows, self.output_tokens) < 1e-9
                or not math.isfinite(self.timeout)
                or (
                    self.max_cost is not None
                    and (not math.isfinite(self.max_cost) or self.max_cost < 0)
                )
                or min(self.retries, self.max_bytes, self.max_tokens, self.max_requests) < 0
                or not self.tenant
                or not self.authority
            ):
                raise ConfigurationError("invalid client limits or scope")
            # Concurrent first calls must share the same accounting window.
            with _runtime_lock:
                if self._runtime is None:
                    self._runtime = Runtime(self)
        return self._runtime

    @property
    def stats(self):
        return self.runtime.stats

    @property
    def trace(self):
        return list(self.runtime.trace)

    def purge(self, *, before: float | None = None):
        self.runtime.store.purge(before)

    def provenance(self, reference: str) -> list[dict] | None:
        """Look up a materialization reference in this client's private cache scope."""
        return self.runtime.store.get("runs", reference)

    def manifest(self, output):
        return self.runtime.store.get("current", output.__module__ + "." + output.__qualname__)

    def plan(self, output: type[V], base: type[BaseModel] | None = None, **kwargs):
        plan = compile_plan(self, output, base, **generation_options(None, kwargs))
        entries = []
        if plan.generated:
            entries.append(
                dict(
                    stage=0,
                    question=plan.instruction,
                    operation="generate",
                    model=plan.generator,
                    revision=self.route(plan.generator, "generate", "facts").revision,
                    inputs=["text"] if base is None else sorted(base.model_fields),
                    schema=plan.generated.model_json_schema(),
                )
            )
        for step in plan.steps:
            entries.append(
                {
                    **asdict(step),
                    "revision": self.route(step.model, step.operation, step.field).revision,
                }
            )
        return entries

    def _sources(self, inputs, *, strict=False):
        one = isinstance(inputs, (Source, str))
        rows = [inputs] if one else bounded(inputs, self.max_rows)
        if strict and not one and any(not isinstance(s, Source) for s in rows):
            raise ConfigurationError("collections require versioned sources")
        sources = [
            Source.local(s).model_copy(update={"account": self.account})
            if isinstance(s, str)
            else s
            for s in rows
        ]
        if any(
            not isinstance(s, Source) or (self.account and s.account != self.account)
            for s in sources
        ):
            raise ConfigurationError("invalid source or account")
        if strict and len({(s.account, s.id) for s in sources}) != len(sources):
            raise ConfigurationError("duplicate sources")
        if strict and len({s.account for s in sources}) > 1:
            raise ConfigurationError("use a separate batch for each account")
        if sum(len(s.text.encode()) for s in sources) > self.max_bytes:
            raise BudgetExceeded("input limit")
        if self.require_redaction:
            guard = self.runtime.guard
            for s in sources:
                guard.check((s.text, s.id, s.version, s.account))
        return sources, one

    def sensitive_terms(self) -> Iterable[str]:
        """Optionally load private literal terms locally, outside Dagster run config."""
        return ()

    def _redactor(self, terms: Iterable[str] = ()) -> Redactor:
        defaults = self.sensitive_terms()
        if isinstance(defaults, str) or isinstance(terms, str):
            raise ConfigurationError("supply a collection of sensitive terms")
        return Redactor((*defaults, *terms))

    @overload
    def redact(  # type: ignore[overload-overlap]
        self,
        inputs: Text,
        *,
        terms: Iterable[str] = ...,
        detector: str | None = ...,
        question: str | None = ...,
        model: str | None = ...,
        threshold: float | None = ...,
    ) -> Text: ...
    @overload
    def redact(
        self,
        inputs: Iterable[Text],
        *,
        terms: Iterable[str] = ...,
        detector: str | None = ...,
        question: str | None = ...,
        model: str | None = ...,
        threshold: float | None = ...,
    ) -> list[Text]: ...
    @observed
    def redact(
        self, inputs, *, terms=(), detector=None, question=None, model=None, threshold=None
    ) -> str | Source | list:
        """Mask recognized patterns locally before storing or modeling the result."""
        if isinstance(inputs, Mapping):
            raise ConfigurationError("redact individual text fields")
        one = isinstance(inputs, (str, Source))
        rows = [inputs] if one else bounded(inputs, self.max_rows)
        if any(
            not isinstance(x, (str, Source))
            or (isinstance(x, Source) and self.account and x.account != self.account)
            for x in rows
        ):
            raise ConfigurationError("expected text or a source in the current account")
        if (
            sum(len((x.text if isinstance(x, Source) else x).encode()) for x in rows)
            > self.max_bytes
        ):
            raise BudgetExceeded("input limit")
        count_rows(len(rows), 0)
        rules = self._redactor(terms)
        counts: Counter[str] = Counter()
        previews = [rules.preview(x, counts) for x in rows]
        cleaned = review(
            self,
            rows,
            previews,
            counts,
            detector=detector,
            question=question,
            model=model,
            threshold=threshold,
        )
        result = [derived(item, text) for item, text in zip(rows, cleaned, strict=True)]
        record_redactions(counts)
        count_rows(len(rows), len(result))
        return result[0] if one else result

    def _direct(
        self,
        inputs,
        op,
        question,
        options=(),
        *,
        model=None,
        fallback="",
        threshold=None,
        details=False,
        nullable=False,
        min_confidence=None,
        retry_uncertain=None,
    ):
        if type(nullable) is not bool or (nullable and op not in {"decide", "classify"}):
            raise ConfigurationError("nullable requires a Boolean flag on decide or classify")
        if not question.strip():
            raise ConfigurationError("question required")
        if threshold is not None and (
            op not in {"label", "decide"}
            or type(threshold) not in (int, float)
            or not self.threshold <= threshold <= 1
        ):
            raise ConfigurationError("threshold must tighten a Boolean cutoff")
        if min_confidence is not None and (
            op not in {"classify", "score"}
            or type(min_confidence) not in (int, float)
            or not (self.min_confidence or 0) <= min_confidence <= 1
        ):
            raise ConfigurationError("min_confidence must tighten a choice or score cutoff")
        name = model or self.decision_model
        self.route(name, op, op)
        if fallback == name:
            raise ConfigurationError("fallback must be another decision binding")
        if fallback:
            self.route(fallback, op, op)
        elif retry_uncertain:
            raise ConfigurationError("retry_uncertain requires a fallback decision model")
        step = Step(
            op, op, name, ("text",), question, options, nullable=nullable, fallback=fallback
        )
        if op == "decide":
            jobs, one = direct_jobs(self, inputs, step)
            count_rows(len(jobs), 0)
            out = self.runtime.decisions(
                jobs,
                details=details,
                threshold=threshold,
                retry_uncertain=self.retry_uncertain
                if retry_uncertain is None
                else retry_uncertain,
            )
            count_rows(len(jobs), len(out))
            return out[0] if one else out
        sources, one = self._sources(inputs)

        def run(s):
            return self.runtime.call(
                step,
                {"text": s.text},
                [s.account, s.id, s.version],
                threshold=threshold,
                min_confidence=min_confidence,
                details=details,
                retry_uncertain=self.retry_uncertain
                if retry_uncertain is None
                else retry_uncertain,
            )

        self.runtime.preflight(
            (step, {"text": s.text}, [s.account, s.id, s.version], None) for s in sources
        )
        count_rows(len(sources), 0)
        out = self.runtime.batch(sources, run)
        count_rows(len(sources), len(out))
        return out[0] if one else out

    def _choose(self, inputs, op, choices, key, question, **kw):
        if get_origin(choices) is Literal:
            choices = get_args(choices)
        if isinstance(choices, str) or (
            isinstance(choices, type) and not issubclass(choices, Enum)
        ):
            raise ConfigurationError("expected choices, a Literal or an enum")
        objects = list(choices)
        options = vocabulary(key(item) if key else item for item in objects)
        lookup = dict(zip(options, objects, strict=True))
        answers = self._direct(inputs, op, question, options, **kw)

        def restore(value):
            if isinstance(value, Decision):
                return replace(value, value=restore(value.value))
            if value is None:
                return None
            if op == "label":
                return [lookup[v] for v in value]
            return lookup[value]

        return (
            restore(answers) if isinstance(inputs, (str, Source)) else [restore(v) for v in answers]
        )

    @overload
    def decide(
        self,
        inputs: Evidence,
        question: str,
        *,
        details: Literal[False] = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> bool: ...
    @overload
    def decide(
        self,
        inputs: Iterable[Evidence],
        question: str,
        *,
        details: Literal[False] = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> list[bool]: ...
    @overload
    def decide(
        self,
        inputs: Evidence,
        question: str,
        *,
        details: Literal[False] = ...,
        nullable: Literal[True],
        **kw,
    ) -> bool | None: ...
    @overload
    def decide(
        self,
        inputs: Iterable[Evidence],
        question: str,
        *,
        details: Literal[False] = ...,
        nullable: Literal[True],
        **kw,
    ) -> list[bool | None]: ...
    @overload
    def decide(
        self, inputs: Evidence, question: str, *, details: Literal[True], **kw
    ) -> Decision[bool]: ...
    @overload
    def decide(
        self, inputs: Iterable[Evidence], question: str, *, details: Literal[True], **kw
    ) -> list[Decision[bool]]: ...
    @observed
    def decide(
        self,
        inputs,
        question,
        *,
        instructions="",
        details=False,
        nullable=False,
        model=None,
        fallback="",
        threshold=None,
        retry_uncertain=None,
        **kw,
    ):
        """Return a Boolean. With nullable=True, abstentions and uncertain answers return None."""
        return self._direct(
            inputs,
            "decide",
            criteria(question, instructions),
            model=model,
            details=details,
            nullable=nullable,
            fallback=fallback,
            threshold=threshold,
            retry_uncertain=retry_uncertain,
            **kw,
        )

    def decide_many(
        self, items: Sequence[DecisionInput], *, on_error: Literal["raise", "record"] = "raise"
    ) -> list[Decision[bool]]:
        """Preflight all questions together and return detailed decisions in input order."""
        return decide_many(self, items, on_error)

    @overload
    def classify(
        self,
        inputs: Input,
        choices: Sequence[V] | type[V],
        *,
        details: Literal[False] = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> V: ...
    @overload
    def classify(
        self,
        inputs: Iterable[Input],
        choices: Sequence[V] | type[V],
        *,
        details: Literal[False] = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> list[V]: ...
    @overload
    def classify(
        self,
        inputs: Input,
        choices: Sequence[V] | type[V],
        *,
        details: Literal[False] = ...,
        nullable: Literal[True],
        **kw,
    ) -> V | None: ...
    @overload
    def classify(
        self,
        inputs: Iterable[Input],
        choices: Sequence[V] | type[V],
        *,
        details: Literal[False] = ...,
        nullable: Literal[True],
        **kw,
    ) -> list[V | None]: ...
    @overload
    def classify(
        self, inputs: Input, choices: Sequence[V] | type[V], *, details: Literal[True], **kw
    ) -> Decision[V]: ...
    @overload
    def classify(
        self,
        inputs: Iterable[Input],
        choices: Sequence[V] | type[V],
        *,
        details: Literal[True],
        **kw,
    ) -> list[Decision[V]]: ...
    @observed
    def classify(
        self,
        inputs,
        choices,
        *,
        instructions="",
        key=None,
        question=None,
        threshold=None,
        details=False,
        nullable=False,
        model=None,
        fallback="",
        min_confidence=None,
        retry_uncertain=None,
        **kw,
    ):
        """Select one supplied choice, or use bool for a yes-or-no decision."""
        if choices is bool:
            if key is not None or min_confidence is not None:
                raise ConfigurationError("use threshold for a Boolean classification")
            return self.decide(
                inputs,
                criteria(question, instructions),
                model=model,
                fallback=fallback,
                threshold=threshold,
                nullable=nullable,
                details=details,
                retry_uncertain=retry_uncertain,
                **kw,
            )
        if threshold is not None:
            raise ConfigurationError("use min_confidence for a categorical classification")
        if question is None:
            question = "Select exactly one option"
        return self._choose(
            inputs,
            "classify",
            choices,
            key,
            criteria(question, instructions),
            model=model,
            details=details,
            nullable=nullable,
            fallback=fallback,
            min_confidence=min_confidence,
            retry_uncertain=retry_uncertain,
            **kw,
        )

    @overload
    def label(
        self, inputs: Input, labels: Sequence[V] | type[V], *, details: Literal[False] = ..., **kw
    ) -> list[V]: ...
    @overload
    def label(
        self,
        inputs: Iterable[Input],
        labels: Sequence[V] | type[V],
        *,
        details: Literal[False] = ...,
        **kw,
    ) -> list[list[V]]: ...
    @overload
    def label(
        self, inputs: Input, labels: Sequence[V] | type[V], *, details: Literal[True], **kw
    ) -> Decision[list[V]]: ...
    @overload
    def label(
        self,
        inputs: Iterable[Input],
        labels: Sequence[V] | type[V],
        *,
        details: Literal[True],
        **kw,
    ) -> list[Decision[list[V]]]: ...
    @observed
    def label(
        self,
        inputs,
        labels,
        *,
        instructions="",
        key=None,
        question="Which labels apply?",
        details=False,
        model=None,
        fallback="",
        threshold=None,
        retry_uncertain=None,
        **kw,
    ):
        """Return every applicable label in vocabulary order, including an empty list."""
        return self._choose(
            inputs,
            "label",
            labels,
            key,
            criteria(question, instructions),
            model=model,
            details=details,
            fallback=fallback,
            threshold=threshold,
            retry_uncertain=retry_uncertain,
            **kw,
        )

    @overload
    def score(
        self, inputs: Input, levels: Sequence[str], *, details: Literal[False] = ..., **kw
    ) -> float: ...
    @overload
    def score(
        self, inputs: Iterable[Input], levels: Sequence[str], *, details: Literal[False] = ..., **kw
    ) -> list[float]: ...
    @overload
    def score(
        self, inputs: Input, levels: Sequence[str], *, details: Literal[True], **kw
    ) -> Decision[float]: ...
    @overload
    def score(
        self, inputs: Iterable[Input], levels: Sequence[str], *, details: Literal[True], **kw
    ) -> list[Decision[float]]: ...
    @observed
    def score(
        self,
        inputs,
        levels,
        *,
        instructions="",
        question="Score against these ordered levels",
        details=False,
        model=None,
        fallback="",
        min_confidence=None,
        retry_uncertain=None,
        **kw,
    ):
        """Return the expected score over ordered levels starting at zero."""
        levels = vocabulary(levels)
        if len(levels) < 2:
            raise ConfigurationError("score requires at least two levels")
        return self._direct(
            inputs,
            "score",
            criteria(question, instructions),
            levels,
            model=model,
            details=details,
            fallback=fallback,
            min_confidence=min_confidence,
            retry_uncertain=retry_uncertain,
            **kw,
        )

    @overload
    def embed(  # type: ignore[overload-overlap]
        self,
        inputs: Input | Chunk,
        *,
        model: str | None = ...,
        input_type: Literal["document", "query"] = ...,
    ) -> Vector: ...
    @overload
    def embed(
        self,
        inputs: Iterable[Input | Chunk],
        *,
        model: str | None = ...,
        input_type: Literal["document", "query"] = ...,
    ) -> list[Vector]: ...
    @observed
    def embed(self, inputs, *, model=None, input_type="document"):
        if input_type not in ("document", "query"):
            raise ConfigurationError("input_type must be document or query")
        name = model or self.embedding_model
        adapter = self.route(name, "embed", "embed")
        one = isinstance(inputs, (Source, str, Chunk))
        items = [inputs] if one else bounded(inputs, self.max_rows)
        sources, _ = self._sources([x.source if isinstance(x, Chunk) else x for x in items])

        def run(pair):
            x, s = pair
            start, end = (x.start, x.end) if isinstance(x, Chunk) else (0, len(s.text))
            if not 0 <= start <= end <= len(s.text):
                raise ConfigurationError("invalid span")
            values, reported_revision = self.runtime.call(
                Step("embed", "embed", name, ("text",), input_type),
                {"text": s.text[start:end]},
                [s.id, s.version, start, end],
                with_revision=True,
            )
            return Vector(
                source_id=s.id,
                account=s.account,
                input_type=input_type,
                fingerprint=digest(s.text),
                version=s.version,
                model=name,
                dimensions=len(values),
                values=values,
                start=start,
                end=end,
                space=digest(
                    [self.runtime.store.scope, name, reported_revision or adapter.revision]
                ),
            )

        pairs = list(zip(items, sources, strict=True))
        count_rows(len(items), 0)
        self.runtime.preflight(
            (
                Step("embed", "embed", name, ("text",), input_type),
                {"text": x.text if isinstance(x, Chunk) else s.text},
                [
                    s.id,
                    s.version,
                    x.start if isinstance(x, Chunk) else 0,
                    x.end if isinstance(x, Chunk) else len(s.text),
                ],
                None,
            )
            for x, s in pairs
        )
        result = self.runtime.batch(pairs, run)
        if len({(v.space, v.dimensions) for v in result}) > 1:
            raise InvalidResponse("inconsistent embedding spaces or dimensions")
        count_rows(len(items), len(result))
        return result[0] if one else result

    def _facts(self, plan, state, identity, source=None, *, many=False):
        if not plan.generated:
            return [{}]
        schema = plan.generated.model_json_schema()

        def validate(rows):
            try:
                parsed = plan.generated.model_validate({"records": rows}).model_dump(mode="json")[
                    "records"
                ]
            except ValidationError:
                raise InvalidResponse("malformed generated facts") from None
            if source is None and not many and len(parsed) != 1:
                raise InvalidResponse("expected exactly one record")
            if len(parsed) > self.max_rows:
                raise BudgetExceeded("candidate limit")
            for row in parsed:
                for path in plan.citations:
                    if source is None:
                        continue
                    for obj, key, _, _ in positions(row, path):
                        obj[key] = (
                            source.cite(obj[key]).model_dump() if obj[key] is not None else None
                        )
                if source and not any(
                    obj[k] for path in plan.citations for obj, k, _, _ in positions(row, path)
                ):
                    raise Unresolved("missing source evidence")
            return parsed

        return self.runtime.call(
            plan.generation_step(state),
            state,
            identity,
            schema=schema,
            validate=validate,
        )

    def _generate(self, plan, inputs):
        if plan.generated:
            schema = plan.generated.model_json_schema()
            self.runtime.preflight(
                (
                    plan.generation_step(state),
                    state,
                    identity,
                    schema,
                )
                for state, identity, src in inputs
            )
        return self.runtime.batch(inputs, lambda args: self._facts(plan, *args))

    def _assemble(self, plan, entries, context=None, resolver=None, *, prompt_text=None):
        if len(entries) > self.max_rows:
            raise BudgetExceeded("result limit")
        decision_context = prompt_text
        if context is not None:
            decision_context = [s.model_dump() for s in context]
        for row, _, _ in entries:
            for path in sorted(plan.containers, key=lambda p: p.count(".")):
                for obj, key, _, _ in positions(row, path):
                    obj.setdefault(key, {})
        for stage in sorted({s.stage for s in plan.steps}):
            jobs = []
            for step in plan.steps:
                if step.stage != stage:
                    continue
                qualified = (
                    plan.output.__module__ + "." + plan.output.__qualname__ + "." + step.field
                )
                for row, identity, _ in entries:
                    for obj, key, env, indices in positions(row, step.field):
                        state = {
                            p: decision_context if p == "context" else project(row, p, env)
                            for p in step.inputs
                        }
                        jobs.append(
                            (replace(step, field=qualified), state, [identity, indices], obj, key)
                        )
            if len(jobs) > self.max_rows * len(plan.steps):
                raise BudgetExceeded("nested fan-out")
            self.runtime.preflight(
                (step, state, identity, None) for step, state, identity, _, _ in jobs
            )

            def evaluate(job):
                step, state, identity, _, _ = job
                return self.runtime.call(
                    step, state, identity, retry_uncertain=self.retry_uncertain
                )

            answers = []
            for start in range(0, len(jobs), self.max_rows):
                answers.extend(self.runtime.batch(jobs[start : start + self.max_rows], evaluate))
            for (*_, obj, key), value in zip(jobs, answers, strict=True):
                obj[key] = value
        items = []
        for row, identity, original in entries:
            if context is not None:
                for path in plan.citations:
                    for obj, key, _, _ in positions(row, path):
                        cite = resolver(path, row, context) if resolver else None
                        if cite is not None and (
                            not isinstance(cite, Citation)
                            or not any(cite.verify(s) for s in context)
                        ):
                            raise Unresolved("invalid supporting source")
                        obj[key] = cite
            try:
                if plan.use_text:
                    row.pop("text")
                item = plan.output.model_validate(row)
            except ValidationError:
                raise InvalidResponse(f"{digest(identity)[:12]}: invalid final record") from None
            values = item.model_dump(mode="json")
            if any(values[k] != v for k, v in original.items()):
                raise InvalidResponse("changed inherited values")
            items.append(plan.convert(item))
        return items

    @property
    def extract(self) -> "Extraction":
        """Find all matches. Use extract.map to keep the groups for each source."""
        return Extraction(self)

    @observed
    def _extract(self, inputs, output, *, instructions="", model=None, **kwargs) -> list[list]:
        plan = compile_plan(
            self,
            output,
            casting=False,
            instructions=instructions,
            **generation_options(model, kwargs),
        )
        sources, _ = self._sources(inputs, strict=True)
        count_rows(len(sources), 0)
        batches = [({"text": s.text}, [s.account, s.id, s.version], s) for s in sources]
        groups = self._generate(plan, batches)
        entries: list[tuple[dict, list, dict]] = []
        manifest = []
        for (_, identity, s), candidates in zip(batches, groups, strict=True):
            ids = []
            citations = []
            for row in candidates:
                rid = digest([identity, row])
                if rid in ids:
                    raise Unresolved("duplicate candidate")
                ids.append(rid)
                citations.append(
                    [
                        obj[k]
                        for path in plan.citations
                        for obj, k, _, _ in positions(row, path)
                        if obj[k]
                    ]
                )
                if plan.internal_quote:
                    row.pop("dc_evidence")
                entries.append((row, identity, {}))
            manifest.append(
                dict(
                    id=s.id,
                    version=s.version,
                    account=s.account,
                    records=ids,
                    citations=citations,
                    fingerprint=digest(s.text),
                )
            )
        flat = self._assemble(plan, entries)
        key = output.__module__ + "." + output.__qualname__
        self.runtime.store.put("history", digest([key, manifest]), manifest)
        self.runtime.store.put("current", key, manifest)
        count_rows(len(sources), len(flat))
        results = iter(flat)
        return [list(islice(results, len(group))) for group in groups]

    @overload
    def cast(self, inputs: Input, target: TypeForm[V], **kwargs) -> V: ...
    @overload
    def cast(self, inputs: Iterable[Input], target: TypeForm[V], **kwargs) -> list[V]: ...
    @overload
    def cast(self, inputs: Input, *, instructions: str, **kwargs) -> str: ...
    @overload
    def cast(self, inputs: Iterable[Input], *, instructions: str, **kwargs) -> list[str]: ...
    @observed
    def cast(self, inputs, target=str, *, instructions="", model=None, **kwargs):
        """Interpret each input as one value. Closed types always use a decision model."""
        target, nullable = unwrap(target)
        many = get_origin(target) is list
        if many and not get_args(target):
            raise ConfigurationError("specify the list item type")
        item = get_args(target)[0] if many else target
        if target is bool or finite(item):
            if nullable:
                if many:
                    raise ConfigurationError("use a required list of labels")
                kwargs["nullable"] = True
            decision_model = kwargs.pop("decision_model", None)
            if kwargs.pop("details", False):
                raise ConfigurationError("use the decision operation for answer details")
            if model and decision_model:
                raise ConfigurationError("specify a single decision model")
            kwargs["model"] = model or decision_model
            if target is bool:
                return self.decide(inputs, instructions or "Is the input affirmative?", **kwargs)
            if many:
                return self.label(inputs, item, instructions=instructions, **kwargs)
            return self.classify(inputs, target, instructions=instructions, **kwargs)
        if nullable:
            raise ConfigurationError("only Boolean and categorical answers can abstain")
        plan = compile_plan(
            self,
            target,
            casting=True,
            instructions=instructions,
            **generation_options(model, kwargs),
        )
        sources, one = self._sources(inputs)
        count_rows(len(sources), 0)
        batches = [({"text": s.text}, [s.account, s.id, s.version], None) for s in sources]
        groups = self._generate(plan, batches)
        entries = [
            ((state.copy() if plan.use_text else group[0]), identity, {})
            for (state, identity, _), group in zip(batches, groups, strict=True)
        ]
        items = self._assemble(plan, entries)
        count_rows(len(sources), len(items))
        return items[0] if one else items

    @overload
    def generate(
        self,
        target: type[V],
        n: int = 1,
        instructions: str = "",
        *,
        context: object = None,
        model: str | None = None,
        decision_model: str | None = None,
    ) -> list[V]: ...
    @overload
    def generate(
        self,
        *,
        n: int = 1,
        instructions: str,
        context: object = None,
        model: str | None = None,
        decision_model: str | None = None,
    ) -> list[str]: ...
    @observed
    def generate(
        self, target=str, n=1, instructions="", *, context=None, model=None, decision_model=None
    ):
        """Create exactly n synthetic examples, always returned as a list.

        An explicit language model creates open fields in one batch. Decision
        models evaluate closed fields against each example independently.
        """
        if type(n) is not int or n < 1:
            raise ConfigurationError("n must be a positive integer")
        if n > self.max_rows:
            raise BudgetExceeded("example count exceeds max_rows")
        if not isinstance(instructions, str):
            raise ConfigurationError("instructions must be a string")
        plan = compile_plan(
            self,
            target,
            casting=True,
            example_count=n,
            instructions=instructions,
            generator=model,
            decision_model=decision_model,
        )
        source = prompt_source(self, context)
        identity = [source.account, source.id, source.version]
        state = {"text": source.text} if context is not None else {}
        count_rows(1, 0)
        rows = self._facts(plan, state, identity, many=True)
        results = self._assemble(plan, [(row, identity, {}) for row in rows])
        count_rows(1, len(results))
        return results

    @overload
    def prompt(
        self,
        prompt: str,
        result_type: TypeForm[V],
        *,
        context: object = None,
        model: str | None = None,
        decision_model: str | None = None,
    ) -> V: ...
    @overload
    def prompt(
        self,
        prompt: str,
        *,
        context: object = None,
        model: str | None = None,
        decision_model: str | None = None,
    ) -> str: ...
    @observed
    def prompt(self, prompt, result_type=str, *, context=None, model=None, decision_model=None):
        """Run one instruction and return a string or the requested Python type.

        Pass data separately as context. A list of inputs belongs to one prompt.
        Booleans, categories and label sets always use a decision model, including
        fields nested in an otherwise generated result.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ConfigurationError("supply a nonempty prompt")
        source = prompt_source(self, context)
        identity = [source.account, source.id, source.version]
        count_rows(1, 0)
        if result_type is str:
            step = Step(
                "generate", "generate", model or self.llm or self.generator, ("text",), prompt
            )
            state = {"text": source.text} if context is not None else {}
            self.runtime.preflight([(step, state, identity, None)])
            answer = self.runtime.call(step, state, identity, validate=text_result)
            count_rows(1, 1)
            return answer

        target, nullable = unwrap(result_type)
        many = get_origin(target) is list
        if many and not get_args(target):
            raise ConfigurationError("specify the list item type")
        item = get_args(target)[0] if many else target
        if target is bool or finite(item):
            return self.cast(
                source,
                result_type,
                instructions=prompt,
                model=model,
                decision_model=decision_model,
            )
        if nullable:
            raise ConfigurationError("only Boolean and categorical answers can abstain")
        plan = compile_plan(
            self,
            item,
            casting=True,
            instructions=prompt,
            generator=model,
            decision_model=decision_model,
            prompting=True,
        )
        if many and not plan.generated:
            raise ConfigurationError("a list of records needs at least one open field per record")
        count = "zero or more records" if many else "exactly one record"
        plan.instruction = f"Return {count}.\n{prompt}"
        state = {"text": source.text} if context is not None or plan.use_text else {}
        rows = self._facts(plan, state, identity, many=many)
        entries = [(state if plan.use_text else row, identity, {}) for row in rows]
        results = self._assemble(plan, entries, prompt_text=source.text)
        count_rows(1, len(results))
        return results if many else results[0]

    @overload
    def summarize(self, inputs: Input, **kwargs) -> str: ...
    @overload
    def summarize(self, inputs: Iterable[Input], **kwargs) -> list[str]: ...
    @observed
    def summarize(self, inputs, *, instructions="", model=None):
        """Write one summary per input with an explicit language model."""
        return self.cast(
            inputs,
            str,
            model=model,
            instructions=(
                "Summarize the text concisely, preserving key facts. " + instructions
            ).strip(),
        )

    @overload
    def enrich(self, records: BaseModel, output: type[T], **kwargs) -> T: ...
    @overload
    def enrich(self, records: Iterable[BaseModel], output: type[T], **kwargs) -> list[T]: ...
    @observed
    def enrich(
        self,
        records,
        output,
        *,
        context=(),
        citation_resolver=None,
        model=None,
        instructions="",
        **kwargs,
    ):
        one = isinstance(records, BaseModel)
        items = [records] if one else bounded(records, self.max_rows)
        if not items:
            return []
        base = type(items[0])
        if not issubclass(base, BaseModel) or any(type(x) is not base for x in items):
            raise ConfigurationError("use homogeneous typed inputs")
        count_rows(len(items), 0)
        plan = compile_plan(
            self, output, base, instructions=instructions, **generation_options(model, kwargs)
        )
        sources, _ = self._sources(context, strict=True)
        rows = [item.model_dump(mode="json") for item in items]
        if any(set(row) != set(base.model_fields) for row in rows):
            raise ConfigurationError("input must contain only the declared fields")
        accounts = {s.account for s in sources if s.account}
        if self.account:
            accounts.add(self.account)
        for item in items:
            for name in base.model_fields:
                value = getattr(item, name)
                if isinstance(value, (Source, Citation)) and value.account:
                    accounts.add(value.account)
            if isinstance(getattr(item, "account", None), str) and item.account:
                accounts.add(item.account)
        if len(accounts) > 1:
            raise ConfigurationError("account mismatch")
        if sum(len(str(r).encode()) for r in rows) > self.max_bytes:
            raise BudgetExceeded("input limit")

        def identity(item, row):
            sources = [
                (v.source_id, v.version, v.start, v.end)
                for v in (getattr(item, k) for k in base.model_fields)
                if isinstance(v, Citation)
            ]
            return [row.get("id"), row.get("version"), sorted(accounts), sources]

        inputs = [(row, identity(item, row), None) for item, row in zip(items, rows, strict=True)]
        groups = self._generate(plan, inputs)
        entries = []
        for (row, identity, _), extensions in zip(inputs, groups, strict=True):
            extra = extensions[0]
            if row.keys() & extra.keys():
                raise InvalidResponse("conflicting replacements")
            entries.append(({**row, **extra}, identity, row))
        result = self._assemble(plan, entries, sources, citation_resolver)
        count_rows(len(items), len(result))
        return result[0] if one else result


def _client(kwargs):
    return AI(**{k: kwargs.pop(k) for k in list(kwargs) if k in AI.model_fields})


class Extraction:
    def __init__(self, client: AI | None = None):
        self.client = client

    @overload
    def __call__(self, inputs: Input | Iterable[Source], output: type[V], **kwargs) -> list[V]: ...
    @overload
    def __call__(
        self, inputs: Input | Iterable[Source], *, instructions: str, **kwargs
    ) -> list[str]: ...
    def __call__(self, inputs, output=str, *, instructions="", model=None, **kwargs):
        """Return one list of findings in source order."""
        ai = self.client or _client(kwargs)
        return [
            item
            for group in ai._extract(
                inputs, output, instructions=instructions, model=model, **kwargs
            )
            for item in group
        ]

    @overload
    def map(self, inputs: Iterable[Source], output: type[V], **kwargs) -> list[list[V]]: ...
    @overload
    def map(self, inputs: Iterable[Source], *, instructions: str, **kwargs) -> list[list[str]]: ...
    def map(self, inputs, output=str, *, instructions="", model=None, **kwargs):
        """Return one group per versioned source, including empty groups."""
        ai = self.client or _client(kwargs)
        return ai._extract(inputs, output, instructions=instructions, model=model, **kwargs)
