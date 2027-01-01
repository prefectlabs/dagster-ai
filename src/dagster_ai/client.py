import math
import os
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, replace
from enum import Enum
from itertools import islice
from threading import RLock
from typing import ClassVar, Literal, TypeVar, get_args, get_origin

import dagster as dg
from pydantic import BaseModel, ConfigDict, PrivateAttr, ValidationError, field_validator

from . import matching, ranking, signatures, specialists
from .adapters import Adapter, DecisionAdapter, Embedder, Generator
from .asset_factories import AssetFactories
from .cache import PredictionCache, check_cache
from .decisions import decision_batch, decision_jobs
from .inputs import DecisionInput
from .models import NATIVE_CAPABILITIES, guidance
from .operations import Operation, _input, bounded, collection, list_result, operation
from .plan import Job, Step, compile_plan, finite, unwrap
from .preflight import P, Preflight, plan_operation
from .prompting import prompt_source, text_result, with_context
from .redaction import Redactor, derived, review
from .routing import ANTHROPIC, EMBEDDING, OPENAI, OPERATIONS, choose, supports
from .runtime import Runtime
from .specialists import Document, Estimate, Image, Mask, Track
from .telemetry import record_redactions
from .tools import Tool
from .types import (
    BudgetExceeded,
    Chunk,
    ConfigurationError,
    Decision,
    InvalidResponse,
    Source,
    Unresolved,
    Vector,
    digest,
    exceeds,
    vocabulary,
)

_runtime_lock = RLock()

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


def criteria(question, instructions, inputs=(), default=""):
    if question is None and not any(isinstance(item, DecisionInput) for item in inputs):
        question = default
    return "\n".join(x for x in (question, instructions) if x)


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
    """A typed, scoped inference client.

    AI() defaults to GPT-6.1 Terra or Claude Sonnet 5.5 based on worker
    credentials, preferring OpenAI. Configuring models or access rules
    replaces these defaults for this client. Pass models=[] to disable them.
    Subclass adapters() to install trusted bindings.
    """

    model_config = ConfigDict(ignored_types=(Operation,), extra="forbid")

    asset: ClassVar[AssetFactories]

    models: list[str] | None = None
    operation_models: dict[str, str] = {}
    llm: str | None = None
    generator: str | None = None
    decision_model: str | None = None
    embedding_model: str | None = None
    field_models: dict[str, str] = {}
    questions: dict[str, str] = {}
    field_inputs: dict[str, list[str]] = {}
    vocabularies: dict[str, list[str]] = {}
    fallbacks: dict[str, str] = {}
    allowed_models: list[str] | None = None
    allow_external: bool | None = None
    require_redaction: bool = False
    tenant: str = "local"
    account: str = ""
    authority: str = "private"
    cache: dg.ResourceDependency[PredictionCache | None] = None  # type: ignore[assignment]
    cache_path: str = ""
    cache_epoch: str = "1"
    prompt_version: str = "1"
    threshold: float = 0.90
    min_confidence: float | None = None
    retry_uncertain: bool = False
    concurrency: int = 4
    retries: int = 0
    timeout: float = 30.0
    max_rows: int | None = None
    max_predictions: int | None = None
    max_requests: int | None = None
    max_bytes: int | None = None
    max_tokens: int | None = None
    output_tokens: int = 4096
    max_cost: float | None = None
    _runtime: Runtime | None = PrivateAttr(default=None)
    _defaults: tuple[str, ...] | None = PrivateAttr(default=None)
    _bindings: dict[str, Adapter] | None = PrivateAttr(default=None)
    _marvin_lines: list[str] = PrivateAttr(default_factory=list)

    @field_validator("models", mode="before")
    @classmethod
    def ordered_models(cls, value):
        if isinstance(value, (set, frozenset)):
            raise ValueError("supply models in priority order")
        return value

    @field_validator("llm", "generator", "decision_model", "embedding_model")
    @classmethod
    def nonempty_role(cls, value):
        if value is not None and not value.strip():
            raise ValueError("expected a nonempty model ID")
        return value

    def for_partition(self, account: str):
        if self.account and self.account != account:
            raise ConfigurationError("account mismatch")
        return self._copy(account=account)

    def with_limits(self, **limits):
        """Create a scoped client with tighter limits and a fresh accounting window."""
        permitted = {
            "concurrency",
            "max_rows",
            "max_predictions",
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
        return self._copy(**limits)

    def _copy(self, **changes):
        # Dumping a nested resource would turn the live cache into its configuration.
        settings = self.model_dump(exclude={"cache"})
        return type(self)(**{**settings, "cache": self.cache, **changes})

    def _configured_models(self) -> set[str]:
        roles = (self.llm, self.generator, self.decision_model, self.embedding_model)
        return {
            *(self.models or ()),
            *(name for name in roles if name),
            *self.operation_models.values(),
            *self.field_models.values(),
            *self.fallbacks.values(),
        }

    def _default_models(self) -> tuple[str, ...] | None:
        """Resolve once on the worker. None means this client opted out."""
        if (
            self.models is not None
            or self.allow_external is not None
            or self.allowed_models is not None
            or self._configured_models()
        ):
            return None
        with _runtime_lock:
            if self._defaults is None:
                if os.getenv("OPENAI_API_KEY", "").strip():
                    self._defaults = (OPENAI, EMBEDDING)
                elif os.getenv("ANTHROPIC_API_KEY", "").strip():
                    self._defaults = (ANTHROPIC,)
                else:
                    self._defaults = ()
            return self._defaults

    def _check_access(self, name: str, field: str, *, external: bool) -> None:
        if self.allowed_models is not None and name not in self.allowed_models:
            raise ConfigurationError(
                f"{field}: {name} is not in allowed_models. Add it there to permit it."
            )
        if not external:
            return
        if self.allow_external is False:
            raise ConfigurationError(f"{field}: external models disabled")
        if (
            self.allowed_models is None
            and name not in self._configured_models()
            and name not in (self._default_models() or ())
        ):
            hint = " allow_external=True alone does not permit it." if self.allow_external else ""
            raise ConfigurationError(
                f"{field}: {name} is not configured on this client.{hint} "
                "Add it to models, or set allowed_models to every model the client may use."
            )

    def adapters(self) -> dict[str, Adapter]:
        return {}

    def _adapters(self) -> dict[str, Adapter]:
        unknown = self.operation_models.keys() - OPERATIONS
        if unknown:
            raise ConfigurationError(f"unknown operation_models keys: {sorted(unknown)}")
        if any(not name.strip() for name in self._configured_models()):
            raise ConfigurationError("expected nonempty model IDs")
        if self._bindings is None:
            self._bindings = self.adapters()
        return self._bindings

    def route(self, name, operation, field):
        adapter = self._adapters().get(name)
        role = {"generate": Generator, "embed": Embedder}.get(operation, DecisionAdapter)
        self._check_access(name, field, external=adapter is None or adapter.external)
        if adapter is None and name:
            from .models import native

            adapter = native(name, operation)
            if adapter is None and operation not in NATIVE_CAPABILITIES:
                from .providers import resolve

                adapter = resolve(name, role, field)
        if adapter is None or not supports(adapter, operation):
            hint = guidance(operation) or "Choose a compatible model=."
            raise ConfigurationError(
                f"{field}: missing {operation} capability on {name or 'unconfigured model'}. {hint}"
            )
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
                or min(self.concurrency, self.timeout, self.output_tokens) < 1e-9
                or (self.max_rows is not None and self.max_rows < 1)
                or not math.isfinite(self.timeout)
                or (
                    self.max_cost is not None
                    and (not math.isfinite(self.max_cost) or self.max_cost < 0)
                )
                or self.retries < 0
                or any(
                    limit is not None and limit < 0
                    for limit in (
                        self.max_bytes,
                        self.max_tokens,
                        self.max_requests,
                        self.max_predictions,
                    )
                )
                or not self.tenant
                or not self.authority
            ):
                raise ConfigurationError("invalid client limits or scope")
            if self.cache is not None and not check_cache(self.cache):
                raise ConfigurationError("cache must be an object with get_many and set_many")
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

    def marvin(self) -> str:
        """Ask Marvin how he's doing. No inference required."""
        from .marvin import quip

        trace = self._runtime.trace if self._runtime else []
        return quip(self._marvin_lines, trace[-1] if trace else None)

    def preflight(
        self, operation: Callable[P, V], /, *args: P.args, **kwargs: P.kwargs
    ) -> Preflight[V]:
        """Measure the inference a call would need, without sending any requests.

        Pass an operation of this client followed by its arguments, as in
        ai.preflight(ai.classify.map, tickets, topics). Call run() on the result to
        execute it with the cached answers it found.
        """
        return plan_operation(self, operation, args, kwargs)

    @property
    def cache_scope(self) -> str:
        """Identify this client's tenant, account, and authority to a prediction cache."""
        return digest([self.tenant, self.account, self.authority])

    def purge(self, *, before: float | None = None):
        """Delete this scope's entries from cache_path. A custom cache deletes its own."""
        self.runtime.store.purge(before)

    def provenance(self, reference: str) -> list[dict] | None:
        """Look up a materialization reference in this client's private cache scope."""
        return self.runtime.store.get("runs", reference)

    def manifest(self, output):
        return self.runtime.store.get("current", output.__module__ + "." + output.__qualname__)

    def plan(self, output: type[V], **kwargs):
        plan = compile_plan(self, output, **generation_options(kwargs.pop("model", None), kwargs))
        entries = []
        for part in plan.fact_plans():
            entries.append(
                dict(
                    stage=0,
                    question=part.instruction,
                    operation=part.work,
                    model=part.generator,
                    revision=self.route(part.generator, part.work, "facts").revision,
                    inputs=["text"],
                    schema=part.schema,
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
        one = isinstance(inputs, (Source, str, Document))
        rows = [inputs] if one else bounded(collection(inputs), self.max_rows)
        rows = [s.source if isinstance(s, Document) else s for s in rows]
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
        if exceeds(sum(len(s.text.encode()) for s in sources), self.max_bytes):
            raise BudgetExceeded("input limit")
        if self.require_redaction:
            guard = self.runtime.guard
            for s in sources:
                guard.check((s.text, s.id, s.version, s.account))
        return sources

    def sensitive_terms(self) -> Iterable[str]:
        """Optionally load private literal terms locally, outside Dagster run config."""
        return ()

    def _redactor(self, terms: Iterable[str] = ()) -> Redactor:
        defaults = self.sensitive_terms()
        if isinstance(defaults, str) or isinstance(terms, str):
            raise ConfigurationError("supply a collection of sensitive terms")
        return Redactor((*defaults, *terms))

    @operation(signatures.Redact)
    def redact(
        self, data, *, terms=(), detector=None, question=None, model=None, threshold=None
    ) -> list:
        """Mask recognized patterns locally before storing or modeling the result."""
        if any(
            not isinstance(x, (str, Source))
            or (isinstance(x, Source) and self.account and x.account != self.account)
            for x in data
        ):
            raise ConfigurationError("expected text or a source in the current account")
        size = sum(len((x.text if isinstance(x, Source) else x).encode()) for x in data)
        if exceeds(size, self.max_bytes):
            raise BudgetExceeded("input limit")
        rules = self._redactor(terms)
        counts: Counter[str] = Counter()
        previews = [rules.preview(x, counts) for x in data]
        cleaned = review(
            self,
            data,
            previews,
            counts,
            detector=detector,
            question=question,
            model=model,
            threshold=threshold,
        )
        result = [derived(item, text) for item, text in zip(data, cleaned, strict=True)]
        record_redactions(counts)
        return result

    def _check_outcomes(self, details, on_error, min_confidence):
        if on_error not in ("raise", "record") or (on_error == "record" and not details):
            raise ConfigurationError("on_error='record' requires details=True")
        if min_confidence is not None and (
            type(min_confidence) not in (int, float)
            or not (self.min_confidence or 0) <= min_confidence <= 1
        ):
            raise ConfigurationError("min_confidence must tighten a choice or score cutoff")

    def _direct(
        self,
        inputs,
        op,
        question,
        options=(),
        *,
        field=None,
        model=None,
        fallback="",
        threshold=None,
        details=False,
        nullable=False,
        min_confidence=None,
        retry_uncertain=None,
        on_error="raise",
    ):
        if type(nullable) is not bool or (nullable and op not in {"decide", "classify"}):
            raise ConfigurationError("nullable requires a Boolean flag on decide or classify")
        if threshold is not None and (
            op not in {"label", "decide"}
            or type(threshold) not in (int, float)
            or not self.threshold <= threshold <= 1
        ):
            raise ConfigurationError("threshold must tighten a Boolean cutoff")
        if min_confidence is not None and op not in {"classify", "score"}:
            raise ConfigurationError("min_confidence requires a choice or score")
        self._check_outcomes(details, on_error, min_confidence)
        step = Step(
            field or op,
            op,
            "",
            (),
            question,
            options,
            nullable=nullable,
            fallback=fallback,
        )
        jobs = list(decision_jobs(self, inputs, step, retry_uncertain, model=model))
        results = self.runtime.run(
            jobs,
            details=details,
            threshold=threshold,
            min_confidence=min_confidence,
            retry_uncertain=self.retry_uncertain if retry_uncertain is None else retry_uncertain,
            record_errors=on_error == "record",
        )
        if details:
            return [
                replace(answer, identity=item.identity)
                if isinstance(item, DecisionInput)
                else answer
                for item, answer in zip(inputs, results, strict=True)
            ]
        return results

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

        return [restore(v) for v in answers]

    @operation(signatures.Decide, batch=decision_batch)
    def decide(
        self,
        data,
        question=None,
        *,
        instructions="",
        details=False,
        nullable=False,
        model=None,
        fallback="",
        threshold=None,
        retry_uncertain=None,
        on_error="raise",
    ):
        """Return a Boolean. With nullable=True, abstentions and uncertain answers return None."""
        return self._direct(
            data,
            "decide",
            criteria(question, instructions),
            model=model,
            details=details,
            nullable=nullable,
            fallback=fallback,
            threshold=threshold,
            retry_uncertain=retry_uncertain,
            on_error=on_error,
        )

    @operation(signatures.Classify, batch=decision_batch)
    def classify(
        self,
        data,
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
        on_error="raise",
    ):
        """Select one supplied choice, or use bool for a yes-or-no decision."""
        if choices is bool:
            if key is not None or min_confidence is not None:
                raise ConfigurationError("use threshold for a Boolean classification")
            return self._direct(
                data,
                "decide",
                criteria(question, instructions),
                model=model or self.operation_models.get("classify"),
                fallback=fallback,
                threshold=threshold,
                nullable=nullable,
                details=details,
                retry_uncertain=retry_uncertain,
                on_error=on_error,
            )
        if threshold is not None:
            raise ConfigurationError("use min_confidence for a categorical classification")
        return self._choose(
            data,
            "classify",
            choices,
            key,
            criteria(question, instructions, data, "Select exactly one option"),
            model=model,
            details=details,
            nullable=nullable,
            fallback=fallback,
            min_confidence=min_confidence,
            retry_uncertain=retry_uncertain,
            on_error=on_error,
        )

    @operation(signatures.Match, batch=decision_batch)
    def match(
        self,
        data,
        candidates,
        *,
        instructions="",
        key=None,
        group_size=100,
        details=False,
        model=None,
        fallback="",
        min_confidence=None,
        retry_uncertain=None,
        on_error="raise",
    ):
        """Find the candidate that refers to the same thing as the input, or None."""
        self._check_outcomes(details, on_error, min_confidence)
        return matching.match(
            self,
            data,
            _input(candidates),
            question=criteria(matching.QUESTION, instructions),
            key=key,
            group_size=group_size,
            model=model,
            fallback=fallback,
            details=details,
            min_confidence=min_confidence,
            retry_uncertain=retry_uncertain,
            on_error=on_error,
        )

    @operation(
        signatures.Label, batch=decision_batch, flatten_if=lambda args: not args.get("details")
    )
    def label(
        self,
        data,
        labels,
        *,
        instructions="",
        key=None,
        question=None,
        details=False,
        model=None,
        fallback="",
        threshold=None,
        retry_uncertain=None,
        on_error="raise",
    ):
        """Return every applicable label in vocabulary order, including an empty list."""
        return self._choose(
            data,
            "label",
            labels,
            key,
            criteria(question, instructions, data, "Which labels apply?"),
            model=model,
            details=details,
            fallback=fallback,
            threshold=threshold,
            retry_uncertain=retry_uncertain,
            on_error=on_error,
        )

    @operation(signatures.Score, batch=decision_batch)
    def score(
        self,
        data,
        levels,
        *,
        instructions="",
        question=None,
        details=False,
        model=None,
        fallback="",
        min_confidence=None,
        retry_uncertain=None,
        on_error="raise",
    ):
        """Return the expected score over ordered levels starting at zero."""
        levels = vocabulary(levels)
        if len(levels) < 2:
            raise ConfigurationError("score requires at least two levels")
        return self._direct(
            data,
            "score",
            criteria(question, instructions, data, "Score against these ordered levels"),
            levels,
            model=model,
            details=details,
            fallback=fallback,
            min_confidence=min_confidence,
            retry_uncertain=retry_uncertain,
            on_error=on_error,
        )

    @operation(signatures.Sentiment, batch=decision_batch)
    def sentiment(
        self,
        data,
        *,
        mode: signatures.SentimentMode = "label",
        instructions="",
        details=False,
        model=None,
        fallback="",
        min_confidence=None,
        retry_uncertain=None,
        on_error="raise",
    ):
        """Assess the attitude expressed in the input as a label or a score from −1 to 1."""
        task = (
            "Judge the attitude or feeling expressed in the input. "
            "A number's sign alone conveys no sentiment. Interpret ratings in context. "
        )
        neutral = "Treat factual statements with no opinion and evenly mixed views as neutral."
        options: tuple[str, ...]
        if mode == "label":
            options = ("negative", "neutral", "positive")
            question = f"What is the overall sentiment? {neutral}"
        elif mode == "binary":
            options = ("negative", "positive")
            question = "Which sentiment is closer to the overall tone, negative or positive?"
        elif mode == "score":
            options = ("very negative", "negative", "neutral", "positive", "very positive")
            question = f"Rate the overall sentiment from very negative to very positive. {neutral}"
        else:
            raise ConfigurationError("sentiment mode must be label, binary or score")
        answers = self._direct(
            data,
            "score" if mode == "score" else "classify",
            criteria(task + question, instructions),
            options,
            field="sentiment",
            model=model,
            details=details,
            fallback=fallback,
            min_confidence=min_confidence,
            retry_uncertain=retry_uncertain,
            on_error=on_error,
        )
        if mode != "score":
            return answers

        # Scoring adapters return positions from 0 to 4. Keep the cached
        # prediction intact and center only the public result on neutral.
        def centered(answer):
            if not isinstance(answer, Decision):
                return None if answer is None else answer / 2 - 1
            probabilities = answer.probabilities
            if probabilities is not None:
                probabilities = {label: probabilities[str(i)] for i, label in enumerate(options)}
            return replace(
                answer,
                value=centered(answer.value),
                probabilities=probabilities,
            )

        return [centered(answer) for answer in answers]

    @operation()
    def embed(
        self, data: list[Input | Chunk], *, model=None, input_type="document"
    ) -> list[Vector]:
        if input_type not in ("document", "query"):
            raise ConfigurationError("input_type must be document or query")
        name, _ = choose(self, "embed", model)
        sources = self._sources([x.source if isinstance(x, Chunk) else x for x in data])
        step = Step("embed", "embed", name, ("text",), input_type)
        jobs = []
        spans = []
        for x, source in zip(data, sources, strict=True):
            start, end = (x.start, x.end) if isinstance(x, Chunk) else (0, len(source.text))
            if not 0 <= start <= end <= len(source.text):
                raise ConfigurationError("invalid span")
            spans.append((start, end))
            jobs.append(
                Job(
                    step,
                    {"text": source.text[start:end]},
                    [source.account, source.id, source.version, start, end],
                )
            )
        result = []
        replies = self.runtime.run(jobs, with_revision=True)
        for source, (start, end), (values, revision) in zip(sources, spans, replies, strict=True):
            result.append(
                Vector(
                    source_id=source.id,
                    account=source.account,
                    input_type=input_type,
                    fingerprint=digest(source.text),
                    version=source.version,
                    model=name,
                    dimensions=len(values),
                    values=values,
                    start=start,
                    end=end,
                    space=digest([self.runtime.store.scope, name, revision]),
                )
            )
        if len({(v.space, v.dimensions) for v in result}) > 1:
            raise InvalidResponse("inconsistent embedding spaces or dimensions")
        return result

    def _generation_job(self, plan, state, identity, source, *, many):
        def validate(rows):
            evidence = []
            if plan.work == "extract":
                # Local extractors carry exact spans, even for repeated quotes.
                (citation,) = plan.citations
                evidence = [source.cite_at(row["start"], row["end"]) for row in rows]
                rows = [
                    {**row["fields"], citation: span.quote}
                    for row, span in zip(rows, evidence, strict=True)
                ]
            try:
                parsed = plan.generated.model_validate({"records": rows}).model_dump(mode="json")[
                    "records"
                ]
            except ValidationError:
                raise InvalidResponse("malformed generated facts") from None
            if source is None and not many and len(parsed) != 1:
                raise InvalidResponse("expected exactly one record")
            if exceeds(len(parsed), self.max_rows):
                raise BudgetExceeded("candidate limit")
            for index, row in enumerate(parsed):
                if evidence:
                    row[citation] = evidence[index].model_dump()
                    continue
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

        return Job(
            plan.generation_step(state),
            state,
            identity,
            plan.schema,
            validate,
            cache=plan.sample_size is None,
        )

    def _generate(self, plan, inputs, *, many=False):
        if not plan.generated:
            return [[{}] for _ in inputs]
        parts = plan.fact_plans()
        results = self.runtime.run(
            (self._generation_job(part, *args, many=many) for args in inputs for part in parts),
            more=bool(plan.steps),
        )
        if len(parts) == 1:
            return results
        # Only a one-to-one cast can split fields between independent producers.
        combined = []
        rows = iter(results)
        for _ in inputs:
            record = {}
            for _ in parts:
                (fields,) = next(rows)
                record.update(fields)
            combined.append([record])
        return combined

    def _assemble(self, plan, entries, *, prompt_texts=None):
        if exceeds(len(entries), self.max_rows):
            raise BudgetExceeded("result limit")
        for row, _ in entries:
            for path in sorted(plan.containers, key=lambda p: p.count(".")):
                for obj, key, _, _ in positions(row, path):
                    obj.setdefault(key, {})
        stages = sorted({s.stage for s in plan.steps})
        for stage in stages:
            jobs = []
            for step in plan.steps:
                if step.stage != stage:
                    continue
                qualified = (
                    plan.output.__module__ + "." + plan.output.__qualname__ + "." + step.field
                )
                for index, (row, identity) in enumerate(entries):
                    for obj, key, env, indices in positions(row, step.field):
                        state = {
                            p: prompt_texts[index] if p == "context" else project(row, p, env)
                            for p in step.inputs
                        }
                        jobs.append(
                            (replace(step, field=qualified), state, [identity, indices], obj, key)
                        )
            if self.max_rows is not None and len(jobs) > self.max_rows * len(plan.steps):
                raise BudgetExceeded("nested fan-out")
            answers = self.runtime.run(
                (Job(step, state, identity) for step, state, identity, _, _ in jobs),
                retry_uncertain=self.retry_uncertain,
                more=stage != stages[-1],
            )
            for (*_, obj, key), value in zip(jobs, answers, strict=True):
                obj[key] = value
        items = []
        for row, identity in entries:
            try:
                if plan.use_text:
                    row.pop("text")
                item = plan.output.model_validate(row)
            except ValidationError:
                raise InvalidResponse(f"{digest(identity)[:12]}: invalid final record") from None
            items.append(plan.convert(item))
        return items

    def _source_groups(self, inputs):
        # A versioned collection is one result, with separate citation coordinates per source.
        documents = []
        sizes = []
        explicit_ids = set()
        for item in inputs:
            if isinstance(item, str) or (
                isinstance(item, (list, tuple)) and item and all(isinstance(x, str) for x in item)
            ):
                group = [self._document(item)]
            else:
                group = self._sources(item, strict=True)
                for source in group:
                    if source.id in explicit_ids:
                        raise ConfigurationError("duplicate sources")
                    explicit_ids.add(source.id)
            documents.extend(group)
            sizes.append(len(group))
            if exceeds(len(documents), self.max_rows):
                raise BudgetExceeded("row limit")
        sources = self._sources(documents)
        if len({s.account for s in sources}) > 1:
            raise ConfigurationError("use a separate batch for each account")
        return sources, sizes

    @operation(
        signatures.Locate,
        flatten_if=lambda args: not any(isinstance(i, Image) for i in args["data"]),
    )
    def locate(self, data, description, *, model=None):
        """Locate text spans with Perplexity Decider 1.3 or an image box with TypeSafe Jev
        1.14.0. Configure a model for the input type.
        """
        if all(isinstance(item, Image) for item in data):
            return self.runtime.run(
                specialists.box(self, image, description, model) for image in data
            )
        sources, sizes = self._source_groups(data)
        results = self.runtime.run(
            specialists.spans(self, source, description, model) for source in sources
        )
        if exceeds(sum(map(len, results)), self.max_rows):
            raise BudgetExceeded("span limit")
        groups = iter(results)
        return [
            [citation for spans in islice(groups, size) for citation in spans] for size in sizes
        ]

    @operation(signatures.Rank, many=True)
    def rank(
        self, data, *, instructions=None, query=None, key=None, k=None, details=False, model=None
    ):
        """Order the original items by instructions or relevance to a query.

        A language model orders the list, a scoring model such as Jev rates
        each item, and Cohere Rerank compares documents to the query. Use key
        to select the text each model sees. details=True includes the original
        index and the score when the model supplies one.
        """
        return ranking.rank(self, data, instructions, query, key, k, details, model)

    @operation(signatures.EstimateQuantity)
    def estimate(
        self, data: list[signatures.Document], question: str, *, bounds, model=None
    ) -> list[Estimate]:
        """Predict p10, median and p90 within bounds. Requires Cloudflare Clairic
        (cloudflare:@cf/cloudflare/clairic) or a registered quantile adapter.
        """
        sources = self._sources([self._document(item) for item in data])
        return self.runtime.run(
            specialists.estimate(self, source, question, bounds, model) for source in sources
        )

    @operation()
    def forecast(
        self, history: list[Iterable[float]], *, horizon: int, model: str | None = None
    ) -> list[list[float]]:
        """Predict one value per period. Register SeasonalNaive or a loaded TimesFM engine in
        AI.adapters().
        """
        return self.runtime.run(
            specialists.forecast(self, series, horizon, model) for series in history
        )

    @operation()
    def parse(self, pdf: list[bytes], *, model: str | None = None) -> list[Document]:
        """Read PDF bytes into ordered pages and a versioned source. Requires Mistral OCR
        (mistral:mistral-ocr-4-1) or a PDF adapter.
        """
        return self.runtime.run(specialists.parse(self, data, model) for data in pdf)

    @operation(signatures.Segment, many=True)
    def segment(
        self, image: list[Image], description: str, *, model: str | None = None
    ) -> list[list[Mask]]:
        """Return pixel masks. Requires a registered Sam3 model and processor or a segmentation
        adapter.
        """
        return self.runtime.run(
            specialists.vision(self, item, description, model, track=False) for item in image
        )

    @operation(signatures.TrackObjects, many=True)
    def track(
        self, frames: list[Iterable[Image]], description: str, *, model: str | None = None
    ) -> list[list[Track]]:
        """Follow objects across frames. Requires a registered Sam3 model and processor or a
        tracking adapter.
        """
        return self.runtime.run(
            specialists.vision(self, video, description, model, track=True) for video in frames
        )

    @operation(signatures.Extract, many=True)
    def extract(self, data, output=str, *, instructions="", model=None, **kwargs) -> list:
        """Find all matches in a document or a collection of versioned sources."""
        plan = compile_plan(
            self,
            output,
            casting=False,
            instructions=instructions,
            **generation_options(model, kwargs),
        )
        sources, sizes = self._source_groups(data)
        batches = [({"text": s.text}, [s.account, s.id, s.version], s) for s in sources]
        groups = self._generate(plan, batches)
        entries: list[tuple[dict, list]] = []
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
                entries.append((row, identity))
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
        results = iter(flat)
        lengths = iter(map(len, groups))
        return [list(islice(results, sum(islice(lengths, size)))) for size in sizes]

    def _closed_value(self, inputs, item, *, many, nullable, instructions, verb, model, **kwargs):
        """Cast and prompt share decision semantics but have independent model defaults."""
        if nullable:
            if many:
                raise ConfigurationError("use a required list of labels")
            kwargs["nullable"] = True
        decision_model = kwargs.pop("decision_model", None)
        if kwargs.pop("details", False):
            raise ConfigurationError("use the decision operation for answer details")
        if model and decision_model:
            raise ConfigurationError("specify a single decision model")
        kwargs["model"] = model or decision_model or self.operation_models.get(verb)
        if item is bool:
            return self.decide.map(
                inputs, instructions or "Is the input affirmative?", **kwargs
            ).outputs()
        if many:
            return self.label.map(inputs, item, instructions=instructions, **kwargs).outputs()
        return self.classify.map(inputs, item, instructions=instructions, **kwargs).outputs()

    @operation(signatures.Cast, flatten_if=lambda args: list_result(args.get("target")))
    def cast(self, data, target=str, *, instructions="", model=None, **kwargs):
        """Interpret each input as one value. Closed types always use a decision model."""
        target, nullable = unwrap(target)
        many = get_origin(target) is list
        if many and not get_args(target):
            raise ConfigurationError("specify the list item type")
        item = get_args(target)[0] if many else target
        if target is bool or finite(item):
            return self._closed_value(
                data,
                item,
                many=many,
                nullable=nullable,
                instructions=instructions,
                verb="cast",
                model=model,
                **kwargs,
            )
        if nullable:
            raise ConfigurationError("only Boolean and categorical answers can abstain")
        plan = compile_plan(
            self,
            target,
            casting=True,
            instructions=instructions,
            **generation_options(model, kwargs),
        )
        sources = self._sources([self._document(value) for value in data])
        batches = [({"text": s.text}, [s.account, s.id, s.version], None) for s in sources]
        return self._structured(plan, batches, many=False)

    @operation(signatures.Sample, many=True, generates=True)
    def sample(
        self,
        data,
        target=str,
        n=1,
        instructions="",
        *,
        vary_by: str | None = None,
        context=None,
        model=None,
        decision_model=None,
    ):
        """Draw n examples. Use vary_by to describe how the examples should differ."""
        if vary_by is not None and (not isinstance(vary_by, str) or not vary_by.strip()):
            raise ConfigurationError("vary_by must describe how the examples should differ")
        if type(n) is not int or n < 1:
            raise ConfigurationError("n must be a positive integer")
        if exceeds(n, self.max_rows) or exceeds(n * len(data), self.max_rows):
            raise BudgetExceeded("example count exceeds max_rows")
        if not isinstance(instructions, str):
            raise ConfigurationError("instructions must be a string")
        plan = compile_plan(
            self,
            target,
            casting=True,
            sample_size=n,
            vary_by=vary_by,
            instructions=instructions,
            generator=model,
            decision_model=decision_model,
        )
        _, inputs = self._contexts(data, context)
        return self._structured(plan, inputs, many=True)

    def _document(self, value):
        if isinstance(value, Document):
            return value.source
        if isinstance(value, (str, Source)):
            return value
        if not isinstance(value, (list, tuple)):
            raise ConfigurationError("expected text or a collection of documents")
        sources = self._sources(value)
        if len({s.account for s in sources}) > 1:
            raise ConfigurationError("account mismatch")
        return Source(
            id=digest([(s.account, s.id, s.version) for s in sources]),
            version="collection",
            text="\n".join(s.text for s in sources),
            account=sources[0].account if sources else self.account,
        )

    def _contexts(self, items, context=None):
        """Prepare each mapped item, along with the context they all share."""
        shared = None if context is None else prompt_source(self, context)
        sources = []
        for item in items:
            if shared is None:
                sources.append(prompt_source(self, item))
            elif item is None:
                sources.append(shared)
            else:
                sources.append(with_context(prompt_source(self, item), shared))
        sources = self._sources(sources)
        return sources, [
            (
                {"text": s.text} if item is not None or shared is not None else {},
                [s.account, s.id, s.version],
                None,
            )
            for s, item in zip(sources, items, strict=True)
        ]

    def _structured(self, plan, inputs, *, many, prompting=False):
        groups = self._generate(plan, inputs, many=many)
        entries, texts = [], []
        for (state, identity, _), group in zip(inputs, groups, strict=True):
            text = state.get("text", "")
            for row in group:
                entries.append(({"text": text} if plan.use_text else row, identity))
                texts.append(text)
        results = self._assemble(plan, entries, prompt_texts=texts if prompting else None)
        if not many:
            return results
        flat = iter(results)
        return [list(islice(flat, len(group))) for group in groups]

    @operation(
        signatures.Prompt,
        generates=True,
        flatten_if=lambda args: list_result(args.get("result_type")),
    )
    def prompt(
        self,
        data,
        instructions,
        result_type=str,
        *,
        context=None,
        model=None,
        decision_model=None,
        tools: list[Tool] | None = None,
        max_turns=8,
        agent_retries=1,
    ):
        """Run a small, open-ended task and return a typed result.

        Say what to do in instructions and pass any background as context.
        Import WEB from dagster_ai.tools for web access, or pass a list of
        functions so an agent can look up data. Omit tools for ordinary field
        routing. prompt.map runs the same instructions once for each item.
        """
        if not isinstance(instructions, str) or not instructions.strip():
            raise ConfigurationError("supply nonempty instructions")
        sources, inputs = self._contexts(data, context)
        if tools is not None:
            from .agents import run_prompts

            if decision_model is not None:
                raise ConfigurationError(
                    "omit decision_model because an agent produces the entire result"
                )
            return run_prompts(
                self, inputs, instructions, result_type, model, tools, max_turns, agent_retries
            )
        if max_turns != 8 or agent_retries != 1:
            raise ConfigurationError(
                "agent settings require tools (use [] for an agent without tools)"
            )
        if result_type is str:
            step = Step(
                "generate", "generate", choose(self, "prompt", model)[0], ("text",), instructions
            )
            return self.runtime.run(
                Job(step, state, identity, validate=text_result) for state, identity, _ in inputs
            )

        target, nullable = unwrap(result_type)
        many = get_origin(target) is list
        if many and not get_args(target):
            raise ConfigurationError("specify the list item type")
        item = get_args(target)[0] if many else target
        if target is bool or finite(item):
            return self._closed_value(
                sources,
                item,
                many=many,
                nullable=nullable,
                instructions=instructions,
                verb="prompt",
                model=model,
                decision_model=decision_model,
            )
        if nullable:
            raise ConfigurationError("only Boolean and categorical answers can abstain")
        plan = compile_plan(
            self,
            item,
            casting=True,
            instructions=instructions,
            generator=model,
            decision_model=decision_model,
            prompting=True,
        )
        if many and not plan.generated:
            raise ConfigurationError("a list of records needs at least one open field per record")
        count = "zero or more records" if many else "exactly one record"
        plan.instruction = f"Return {count}.\n{instructions}"
        return self._structured(plan, inputs, many=many, prompting=True)

    @operation()
    def summarize(
        self, data: list[signatures.Document], *, instructions="", model=None
    ) -> list[str]:
        """Write one summary per input with an explicit language model."""
        return self.cast.map(
            data,
            str,
            model=choose(self, "summarize", model)[0],
            instructions=(
                "Summarize the text concisely, preserving key facts. " + instructions
            ).strip(),
        ).outputs()


AI.asset = AssetFactories(AI)
