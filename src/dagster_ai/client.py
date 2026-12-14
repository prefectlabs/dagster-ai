import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, replace
from enum import Enum
from functools import wraps
from itertools import islice
from threading import RLock
from typing import TYPE_CHECKING, Literal, TypeVar, get_args, get_origin

import dagster as dg
from pydantic import BaseModel, ConfigDict, PrivateAttr, ValidationError

from . import signatures
from .adapters import Adapter, DecisionAdapter, Embedder, Generator
from .decisions import DecisionInput, decision_jobs
from .fixtures import fixtures
from .operations import Operation, is_collection, operation
from .plan import Job, Step, compile_plan, finite, unwrap
from .prompting import prompt_source, text_result
from .redaction import Redactor, derived, review
from .runtime import Runtime
from .telemetry import record_redactions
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


def bounded(items, limit):
    if not is_collection(items):
        raise ConfigurationError("expected a collection of sources")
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

    model_config = ConfigDict(ignored_types=(Operation,))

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
        self, inputs, *, terms=(), detector=None, question=None, model=None, threshold=None
    ) -> list:
        """Mask recognized patterns locally before storing or modeling the result."""
        if any(
            not isinstance(x, (str, Source))
            or (isinstance(x, Source) and self.account and x.account != self.account)
            for x in inputs
        ):
            raise ConfigurationError("expected text or a source in the current account")
        if (
            sum(len((x.text if isinstance(x, Source) else x).encode()) for x in inputs)
            > self.max_bytes
        ):
            raise BudgetExceeded("input limit")
        rules = self._redactor(terms)
        counts: Counter[str] = Counter()
        previews = [rules.preview(x, counts) for x in inputs]
        cleaned = review(
            self,
            inputs,
            previews,
            counts,
            detector=detector,
            question=question,
            model=model,
            threshold=threshold,
        )
        result = [derived(item, text) for item, text in zip(inputs, cleaned, strict=True)]
        record_redactions(counts)
        return result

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
        on_error="raise",
    ):
        if type(nullable) is not bool or (nullable and op not in {"decide", "classify"}):
            raise ConfigurationError("nullable requires a Boolean flag on decide or classify")
        if on_error not in ("raise", "record") or (on_error == "record" and not details):
            raise ConfigurationError("on_error='record' requires details=True")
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
        step = Step(
            op,
            op,
            model or self.decision_model,
            (),
            question,
            options,
            nullable=nullable,
            fallback=fallback,
        )
        jobs = list(decision_jobs(self, inputs, step, retry_uncertain))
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

    @operation(signatures.Decide)
    def decide(
        self,
        inputs,
        question=None,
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

    @operation(signatures.Classify)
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
            return self._direct(
                inputs,
                "decide",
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
        return self._choose(
            inputs,
            "classify",
            choices,
            key,
            criteria(question, instructions, inputs, "Select exactly one option"),
            model=model,
            details=details,
            nullable=nullable,
            fallback=fallback,
            min_confidence=min_confidence,
            retry_uncertain=retry_uncertain,
            **kw,
        )

    @operation(signatures.Label)
    def label(
        self,
        inputs,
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
        **kw,
    ):
        """Return every applicable label in vocabulary order, including an empty list."""
        return self._choose(
            inputs,
            "label",
            labels,
            key,
            criteria(question, instructions, inputs, "Which labels apply?"),
            model=model,
            details=details,
            fallback=fallback,
            threshold=threshold,
            retry_uncertain=retry_uncertain,
            **kw,
        )

    @operation(signatures.Score)
    def score(
        self,
        inputs,
        levels,
        *,
        instructions="",
        question=None,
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
            criteria(question, instructions, inputs, "Score against these ordered levels"),
            levels,
            model=model,
            details=details,
            fallback=fallback,
            min_confidence=min_confidence,
            retry_uncertain=retry_uncertain,
            **kw,
        )

    @operation(signatures.Embed)
    def embed(self, inputs, *, model=None, input_type="document"):
        if input_type not in ("document", "query"):
            raise ConfigurationError("input_type must be document or query")
        name = model or self.embedding_model
        sources = self._sources([x.source if isinstance(x, Chunk) else x for x in inputs])
        step = Step("embed", "embed", name, ("text",), input_type)
        jobs = []
        spans = []
        for x, source in zip(inputs, sources, strict=True):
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

    def _generation_job(self, plan, state, identity, source, *, schema, many):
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

        return Job(plan.generation_step(state), state, identity, schema, validate)

    def _generate(self, plan, inputs, *, many=False):
        if not plan.generated:
            return [[{}] for _ in inputs]
        schema = plan.generated.model_json_schema()
        jobs = (self._generation_job(plan, *args, schema=schema, many=many) for args in inputs)
        return self.runtime.run(jobs)

    def _assemble(self, plan, entries, context=None, resolver=None, *, prompt_texts=None):
        if len(entries) > self.max_rows:
            raise BudgetExceeded("result limit")
        decision_context = None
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
                for index, (row, identity, _) in enumerate(entries):
                    if prompt_texts is not None:
                        decision_context = prompt_texts[index]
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
            answers = self.runtime.run(
                (Job(step, state, identity) for step, state, identity, _, _ in jobs),
                retry_uncertain=self.retry_uncertain,
            )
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

    @operation(signatures.Extract, many=True)
    def extract(self, inputs, output=str, *, instructions="", model=None, **kwargs) -> list:
        """Find all matches in a document or a collection of versioned sources."""
        plan = compile_plan(
            self,
            output,
            casting=False,
            instructions=instructions,
            **generation_options(model, kwargs),
        )
        # A versioned collection is one result, with separate citation coordinates per source.
        documents = []
        sizes = []
        for item in inputs:
            if isinstance(item, (str, Source)):
                group = [item]
            elif isinstance(item, (list, tuple)) and item and all(isinstance(x, str) for x in item):
                group = [self._document(item)]
            else:
                group = self._sources(item, strict=True)
            documents.extend(group)
            sizes.append(len(group))
            if len(documents) > self.max_rows:
                raise BudgetExceeded("row limit")
        sources = self._sources(documents)
        versioned = [s for s in documents if isinstance(s, Source)]
        if len({s.id for s in versioned}) != len(versioned):
            raise ConfigurationError("duplicate sources")
        if len({s.account for s in sources}) > 1:
            raise ConfigurationError("use a separate batch for each account")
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
        results = iter(flat)
        lengths = iter(map(len, groups))
        return [list(islice(results, sum(islice(lengths, size)))) for size in sizes]

    @operation(signatures.Cast)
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
                return self.decide.map(
                    inputs, instructions or "Is the input affirmative?", **kwargs
                )
            if many:
                return self.label.map(inputs, item, instructions=instructions, **kwargs)
            return self.classify.map(inputs, target, instructions=instructions, **kwargs)
        if nullable:
            raise ConfigurationError("only Boolean and categorical answers can abstain")
        plan = compile_plan(
            self,
            target,
            casting=True,
            instructions=instructions,
            **generation_options(model, kwargs),
        )
        sources = self._sources([self._document(value) for value in inputs])
        batches = [({"text": s.text}, [s.account, s.id, s.version], None) for s in sources]
        return self._structured(plan, batches, many=False)

    @operation(signatures.Generate, over="context", many=True)
    def generate(
        self, target=str, n=1, instructions="", *, context=None, model=None, decision_model=None
    ):
        """Create exactly n synthetic examples, always returned as a list.

        An explicit language model creates open fields in one batch. Decision
        models evaluate closed fields against each example independently.
        """
        if type(n) is not int or n < 1:
            raise ConfigurationError("n must be a positive integer")
        if n > self.max_rows or n * len(context) > self.max_rows:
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
        _, inputs = self._contexts(context)
        return self._structured(plan, inputs, many=True)

    def _document(self, value):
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

    def _contexts(self, contexts):
        sources = self._sources([prompt_source(self, value) for value in contexts])
        return sources, [
            ({"text": s.text} if value is not None else {}, [s.account, s.id, s.version], None)
            for s, value in zip(sources, contexts, strict=True)
        ]

    def _structured(self, plan, inputs, *, many, prompting=False):
        groups = self._generate(plan, inputs, many=many)
        entries, texts = [], []
        for (state, identity, _), group in zip(inputs, groups, strict=True):
            text = state.get("text", "")
            for row in group:
                entries.append(({"text": text} if plan.use_text else row, identity, {}))
                texts.append(text)
        results = self._assemble(plan, entries, prompt_texts=texts if prompting else None)
        if not many:
            return results
        flat = iter(results)
        return [list(islice(flat, len(group))) for group in groups]

    @operation(signatures.Prompt, over="context")
    def prompt(self, prompt, result_type=str, *, context=None, model=None, decision_model=None):
        """Run one instruction and return a string or the requested Python type.

        Pass data separately as context. A list of inputs belongs to one prompt.
        Booleans, categories and label sets always use a decision model, including
        fields nested in an otherwise generated result.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ConfigurationError("supply a nonempty prompt")
        sources, inputs = self._contexts(context)
        if result_type is str:
            step = Step(
                "generate", "generate", model or self.llm or self.generator, ("text",), prompt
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
            return self.cast.map(
                sources,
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
        return self._structured(plan, inputs, many=many, prompting=True)

    @operation(signatures.Summarize)
    def summarize(self, inputs, *, instructions="", model=None):
        """Write one summary per input with an explicit language model."""
        return self.cast.map(
            inputs,
            str,
            model=model,
            instructions=(
                "Summarize the text concisely, preserving key facts. " + instructions
            ).strip(),
        )

    @operation(signatures.Enrich)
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
        if not records:
            return []
        base = type(records[0])
        if not issubclass(base, BaseModel) or any(type(x) is not base for x in records):
            raise ConfigurationError("use homogeneous typed inputs")
        plan = compile_plan(
            self, output, base, instructions=instructions, **generation_options(model, kwargs)
        )
        sources = self._sources(context, strict=True)
        rows = [item.model_dump(mode="json") for item in records]
        if any(set(row) != set(base.model_fields) for row in rows):
            raise ConfigurationError("input must contain only the declared fields")
        accounts = {s.account for s in sources if s.account}
        if self.account:
            accounts.add(self.account)
        for item in records:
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

        inputs = [(row, identity(item, row), None) for item, row in zip(records, rows, strict=True)]
        groups = self._generate(plan, inputs)
        entries = []
        for (row, identity, _), extensions in zip(inputs, groups, strict=True):
            extra = extensions[0]
            if row.keys() & extra.keys():
                raise InvalidResponse("conflicting replacements")
            entries.append(({**row, **extra}, identity, row))
        return self._assemble(plan, entries, sources, citation_resolver)
