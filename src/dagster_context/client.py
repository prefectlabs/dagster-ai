import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, replace
from itertools import islice
from typing import Literal, TypeVar, overload

import dagster as dg
from pydantic import BaseModel, PrivateAttr, ValidationError

from .adapters import Adapter, DecisionAdapter, Embedder, Generator
from .fixtures import fixtures
from .plan import Step, compile_plan, vocabulary
from .runtime import Runtime
from .types import (
    BudgetExceeded,
    Chunk,
    Citation,
    ConfigurationError,
    InvalidResponse,
    Source,
    Unresolved,
    Vector,
    digest,
)

T = TypeVar("T", bound=BaseModel)
Input = str | Source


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
    tenant: str = "local"
    account: str = ""
    authority: str = "private"
    cache_path: str = ""
    cache_epoch: str = "1"
    prompt_version: str = "1"
    threshold: float = 0.90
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

    def manifest(self, output):
        return self.runtime.store.get("current", output.__module__ + "." + output.__qualname__)

    def plan(self, output: type[T], base: type[BaseModel] | None = None, **kwargs):
        plan = compile_plan(self, output, base, **kwargs)
        entries = []
        if plan.generated:
            entries.append(
                dict(
                    stage=0,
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
        return sources, one

    def _direct(self, inputs, op, question, options=(), *, model=None, fallback="", threshold=None):
        if not question.strip():
            raise ConfigurationError("question required")
        if threshold is not None and not self.threshold <= threshold <= 1:
            raise ConfigurationError("cannot relax threshold")
        name = model or self.decision_model
        self.route(name, op, op)
        if fallback == name:
            raise ConfigurationError("fallback must be another decision binding")
        if fallback:
            self.route(fallback, op, op)
        step = Step(op, op, name, ("text",), question, options, fallback=fallback)
        sources, one = self._sources(inputs)

        def run(s):
            return self.runtime.call(
                step, {"text": s.text}, [s.account, s.id, s.version], threshold=threshold
            )

        self.runtime.preflight(
            (step, {"text": s.text}, [s.account, s.id, s.version], None) for s in sources
        )
        out = self.runtime.batch(sources, run)
        return out[0] if one else out

    @overload
    def decide(self, inputs: Input, *, question: str, **kw) -> bool: ...
    @overload
    def decide(self, inputs: Iterable[Input], *, question: str, **kw) -> list[bool]: ...
    def decide(self, inputs, *, question, **kw):
        return self._direct(inputs, "decide", question, **kw)

    @overload
    def classify(
        self, inputs: Input, *, choices: Sequence[str], question: str = ..., **kw
    ) -> str: ...
    @overload
    def classify(
        self, inputs: Iterable[Input], *, choices: Sequence[str], question: str = ..., **kw
    ) -> list[str]: ...
    def classify(self, inputs, *, choices, question="Select exactly one option", **kw):
        return self._direct(inputs, "classify", question, vocabulary(choices), **kw)

    @overload
    def label(
        self, inputs: Input, *, labels: Sequence[str], question: str = ..., **kw
    ) -> list[str]: ...
    @overload
    def label(
        self, inputs: Iterable[Input], *, labels: Sequence[str], question: str = ..., **kw
    ) -> list[list[str]]: ...
    def label(self, inputs, *, labels, question="Which labels apply?", **kw):
        return self._direct(inputs, "label", question, vocabulary(labels), **kw)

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
        return result[0] if one else result

    def _facts(self, plan, state, identity, source=None):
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
            if source is None and len(parsed) != 1:
                raise InvalidResponse("expected exactly one extension")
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

        instruction = (
            "Extract zero or more records." if source else "Produce exactly one extension record."
        )
        return self.runtime.call(
            Step("generate", "generate", plan.generator, tuple(state), instruction),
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
                    Step(
                        "generate",
                        "generate",
                        plan.generator,
                        tuple(state),
                        "Extract zero or more records."
                        if src
                        else "Produce exactly one extension record.",
                    ),
                    state,
                    identity,
                    schema,
                )
                for state, identity, src in inputs
            )
        return self.runtime.batch(inputs, lambda args: self._facts(plan, *args))

    def _assemble(self, plan, entries, context=None, resolver=None):
        if len(entries) > self.max_rows:
            raise BudgetExceeded("result limit")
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
                            p: (
                                [s.model_dump() for s in context]
                                if p == "context"
                                else project(row, p, env)
                            )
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
                return self.runtime.call(step, state, identity)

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
                item = plan.output.model_validate(row)
            except ValidationError:
                raise InvalidResponse(f"{digest(identity)[:12]}: invalid final record") from None
            values = item.model_dump(mode="json")
            if any(values[k] != v for k, v in original.items()):
                raise InvalidResponse("changed inherited values")
            items.append(item)
        return items

    def extract(self, inputs: Input | Iterable[Source], output: type[T], **kwargs) -> list[T]:
        plan = compile_plan(self, output, **kwargs)
        sources, _ = self._sources(inputs, strict=True)
        batches = [({"text": s.text}, [s.account, s.id, s.version], s) for s in sources]
        groups = self._generate(plan, batches)
        entries: list[tuple[dict, list, dict]] = []
        manifest = []
        for (_, identity, s), candidates in zip(batches, groups, strict=True):
            ids = []
            for row in candidates:
                rid = digest([identity, row])
                if rid in ids:
                    raise Unresolved("duplicate candidate")
                ids.append(rid)
                entries.append((row, identity, {}))
            manifest.append(
                dict(
                    id=s.id,
                    version=s.version,
                    account=s.account,
                    records=ids,
                    fingerprint=digest(s.text),
                )
            )
        flat = self._assemble(plan, entries)
        key = output.__module__ + "." + output.__qualname__
        self.runtime.store.put("history", digest([key, manifest]), manifest)
        self.runtime.store.put("current", key, manifest)
        return flat

    @overload
    def enrich(self, records: BaseModel, output: type[T], **kwargs) -> T: ...
    @overload
    def enrich(self, records: Iterable[BaseModel], output: type[T], **kwargs) -> list[T]: ...
    def enrich(self, records, output, *, context=(), citation_resolver=None, **kwargs):
        one = isinstance(records, BaseModel)
        items = [records] if one else bounded(records, self.max_rows)
        if not items:
            return []
        base = type(items[0])
        if not issubclass(base, BaseModel) or any(type(x) is not base for x in items):
            raise ConfigurationError("use homogeneous typed inputs")
        plan = compile_plan(self, output, base, **kwargs)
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
        return result[0] if one else result
