import json
import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from uuid import uuid4

from .adapters import Adapter
from .cache import CacheWriter, PredictionCache, read
from .plan import Job
from .redaction import RedactionStep
from .store import Store
from .telemetry import capture
from .types import (
    BudgetExceeded,
    CacheError,
    ConfigurationError,
    ContextError,
    Decision,
    ExecutionError,
    InvalidResponse,
    Reply,
    Request,
    Stats,
    TransientError,
    Unresolved,
    digest,
    exceeds,
)

# Seconds between bulk writes to a custom cache while a stage is running.
WRITE_INTERVAL = 5.0


def probability(value):
    if type(value) not in (int, float, bool) or not 0 <= value <= 1:
        raise InvalidResponse("invalid probability")
    return float(value)


def interpret(reply, step, threshold):
    value = reply.value
    if reply.finish != "complete":
        raise InvalidResponse("incomplete reply")

    def decide(p):
        if p is None:
            return None
        p = probability(p)
        if p >= threshold:
            return True
        # Keep inclusive decimal cutoffs symmetric, e.g. 0.90 and 0.10.
        lower = float(1 - Decimal(str(threshold)))
        return False if p <= lower else None

    if step.operation == "decide":
        return decide(value)
    if step.operation == "label":
        if not isinstance(value, dict) or set(value) != set(step.options):
            raise InvalidResponse("invalid label keys")
        outcomes = {k: decide(value[k]) for k in step.options}
        if None in outcomes.values():
            return None
        return [k for k, v in outcomes.items() if v]
    if step.operation == "classify":
        if value is not None and (type(value) is not str or value not in step.options):
            raise InvalidResponse("expected one declared choice")
    if (
        step.operation == "score"
        and value is not None
        and (type(value) not in (int, float) or not 0 <= value <= len(step.options) - 1)
    ):
        raise InvalidResponse("score outside rubric")
    if step.operation == "score" and value is not None:
        value = float(value)
    if step.operation in ("classify", "score"):
        options = (
            step.options
            if step.operation == "classify"
            else tuple(str(i) for i in range(len(step.options)))
        )
        if reply.probabilities is not None:
            if set(reply.probabilities) != set(options) or not math.isclose(
                sum(probability(p) for p in reply.probabilities.values()), 1, abs_tol=0.01
            ):
                raise InvalidResponse("invalid choice distribution")
    if step.operation == "embed":
        if (
            not isinstance(value, list)
            or not value
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in value)
        ):
            raise InvalidResponse("invalid vector")
    return value


def _low_confidence(reply, step, cutoff):
    return (
        step.operation in ("classify", "score")
        and cutoff is not None
        and (reply.confidence is None or reply.confidence < cutoff)
    )


def _resolved(reply, step, threshold, cutoff):
    return interpret(reply, step, threshold) is not None and not _low_confidence(
        reply, step, cutoff
    )


@dataclass
class _Route:
    name: str
    adapter: Adapter
    request: Request
    cached: Reply | None = None
    batch: "_Batch | None" = None
    fields: tuple[str, ...] = ()

    @property
    def batched(self) -> bool:
        """Whether this request carries the questions of several members."""
        return bool(self.fields)


@dataclass
class _Stage:
    """Requests that can be sent together, pinned to their routes and cached answers."""

    keys: list[str]
    unique: dict[str, tuple[Job, list[_Route]]]
    dispatches: list[_Route]

    def unanswered(self) -> list[_Route]:
        """The first request each question still needs. Later routes depend on its answer."""
        missing = ([r for r in routes if r.cached is None] for _, routes in self.unique.values())
        return [routes[0] for routes in missing if routes]


@dataclass
class Approval:
    """Answers pinned by a plan, and how many new predictions its run may make."""

    answers: dict[str, Reply]
    limit: int
    used: int = 0


approval: ContextVar[Approval | None] = ContextVar("prediction_approval", default=None)


@dataclass
class _Batch:
    """Share one provider attempt per retry. Each member keeps its own cache key."""

    route: _Route
    keys: list[str]
    attempts: dict[int, Future] = field(default_factory=dict)

    def answer(self, runtime, step, key, retry, trace):
        # Whichever worker reaches this attempt first owns it. The others
        # never wait for a queued job on their own worker pool.
        with runtime.lock:
            first = retry not in self.attempts
            future = self.attempts.setdefault(retry, Future())
        if first:
            try:
                response = runtime._attempt(self.route, step, trace)
                if not isinstance(response.value, list) or len(response.value) != len(self.keys):
                    raise InvalidResponse("expected one result per batch member")
                answers = {
                    k: Reply(
                        key=k,
                        value=value,
                        revision=response.revision,
                        finish=response.finish,
                        cost=None if response.cost is None else response.cost / len(self.keys),
                    )
                    for k, value in zip(self.keys, response.value, strict=True)
                }
            except BaseException as exc:
                future.set_exception(exc)
                raise
            future.set_result(answers)
        return future.result()[key]


def _payload_size(request):
    return len(json.dumps(asdict(request), ensure_ascii=False).encode())


class Runtime:
    def __init__(self, client):
        self.client = client
        self.stats = Stats()
        self.guard = client._redactor() if client.require_redaction else None
        # Traces and manifests always stay in the store. Predictions can live elsewhere.
        self.store = Store(client.cache_path, client.cache_scope)
        custom = client.cache is not None
        self.cache: PredictionCache = client.cache if custom else self.store
        self.write_interval = WRITE_INTERVAL if custom else 0
        self.lock = threading.RLock()
        self.trace = []
        self.pool = ThreadPoolExecutor(max_workers=client.concurrency)
        # Totals that the client's optional limits are checked against.
        self.sent = 0
        self.predicted = 0
        self.used_tokens = 0
        self.spent = Decimal(0)
        self.unpriced = False

    def reserve(self, count: int):
        """Accept every new prediction a stage needs, or none of them."""
        approved = approval.get()
        with self.lock:
            limits = [(self.client.max_predictions, self.predicted)]
            if approved:
                limits.append((approved.limit, approved.used))
            for limit, used in limits:
                if exceeds(used + count, limit):
                    raise BudgetExceeded(
                        f"prediction limit: {count} new predictions needed, {limit - used} left"
                    )
            self.predicted += count
            if approved:
                approved.used += count

    def reserve_agents(self, count: int):
        """Each agent run counts as one new prediction, however many turns it takes."""
        self.reserve(count)

    def admit(self, name: str, adapter: Adapter):
        """Stop the next request once a configured limit is reached.

        Only counts what has happened: requests sent, usage the provider reported and
        prices the adapter declares. A finished response is never rejected.
        """
        cost = adapter.estimated_cost
        ai = self.client
        with self.lock:
            if ai.max_requests is not None and self.sent >= ai.max_requests:
                raise BudgetExceeded("request limit")
            if ai.max_tokens is not None and self.used_tokens >= ai.max_tokens:
                raise BudgetExceeded("token limit")
            if ai.max_cost is not None:
                if not adapter.priced():
                    raise BudgetExceeded(
                        f"max_cost is set and there is an unknown price for {name}"
                    )
                if self.unpriced:
                    raise BudgetExceeded("max_cost is set and a response omitted its usage")
                limit = Decimal(str(ai.max_cost))
                # Listed prices are only known afterward, so the last request can pass the limit.
                if self.spent >= limit if cost is None else self.spent + Decimal(str(cost)) > limit:
                    raise BudgetExceeded("cost limit")
            self.sent += 1
            self.spent += Decimal(str(cost or 0))

    def _attempt(self, route: _Route, step, trace):
        adapter, name, req = route.adapter, route.name, route.request
        estimate = adapter.estimated_cost
        with self.lock:
            self.admit(name, adapter)
            fields = route.fields or (step.field,) * (
                len(step.options) if step.operation == "label" else 1
            )
            self._dispatch(trace, name, fields, step.operation, estimate)
        try:
            future = self.pool.submit(adapter.invoke, req)
            try:
                reply = future.result(timeout=req.timeout)
            except TimeoutError:
                future.cancel()
                raise TransientError("timeout") from None
            if not isinstance(reply, Reply) or reply.key != req.key:
                raise InvalidResponse("response key mismatch")
            used = reply.tokens
            if reply.input_tokens is not None and reply.output_tokens is not None:
                used = reply.input_tokens + reply.output_tokens
                if reply.tokens is not None and reply.tokens != used:
                    raise InvalidResponse("inconsistent token counts")
            self.record_usage(
                trace,
                cost=reply.cost,
                tokens=used,
                input_tokens=0 if used == 0 else reply.input_tokens,
                output_tokens=0 if used == 0 else reply.output_tokens,
            )
            return reply
        except ContextError as error:
            if self.guard or isinstance(step, RedactionStep):
                raise type(error)("protected adapter request failed") from None
            raise
        except Exception:
            raise ExecutionError("provider or response failure") from None
        finally:
            self._total(trace)

    def _dispatch(self, trace, name, fields, operation, estimate):
        trace.update(
            dispatched=True,
            estimated_cost=estimate,
            decisions=len(fields) if operation in {"label", "decide", "classify", "score"} else 0,
        )
        stats = self.stats
        stats.requests[name] = stats.requests.get(name, 0) + 1
        for field_name in fields:
            stats.judgments[field_name] = stats.judgments.get(field_name, 0) + 1

    def record_usage(self, trace, *, cost=None, **tokens):
        """Add what a response reported. A price declared by the adapter takes precedence."""
        trace.update(tokens)
        if trace["estimated_cost"] is not None:
            return
        trace["estimated_cost"] = cost
        with self.lock:
            if cost is None:
                self.unpriced = True
            else:
                self.spent += Decimal(str(cost))

    def _total(self, trace):
        stats = self.stats
        with self.lock:
            self.used_tokens += trace.get("tokens") or 0
            for metric in ("input_tokens", "output_tokens", "tokens", "estimated_cost"):
                prior, delta = getattr(stats, metric), trace.get(metric)
                setattr(stats, metric, None if prior is None or delta is None else prior + delta)

    def _prepare(self, job: Job, name):
        step, state, identity, schema = job.step, job.state, job.identity, job.schema
        ai = self.client
        if self.guard:
            self.guard.check((state, step.question, step.options, schema))
        adapter = ai.route(name, step.operation, step.field)
        if isinstance(step, RedactionStep) and adapter.external:
            raise ConfigurationError("redaction requires a local decision adapter")
        key = digest(
            [
                self.store.scope,
                identity,
                step.field,
                step.operation,
                state,
                step.question,
                step.options,
                schema,
                name,
                adapter.revision,
                ai.prompt_version,
                ai.cache_epoch,
                ai.output_tokens,
            ]
        )
        if not job.cache:
            # Independent draws, even for equal contexts in the same mapped batch.
            key = uuid4().hex
        req = Request(
            key,
            step.operation,
            state,
            step.question,
            step.options,
            schema or {},
            ai.timeout,
            ai.output_tokens,
        )
        return _Route(name, adapter, req)

    def _preflight(self, jobs, retry_uncertain, threshold, cutoff):
        """Pin the authorized routes and cache snapshots used by the stage."""
        prepared = {}
        keys = []
        for job in jobs:
            primary = self._prepare(job, job.step.model)
            key = primary.request.key
            keys.append(key)
            if key not in prepared:
                fallback = self._prepare(job, job.step.fallback) if job.step.fallback else None
                prepared[key] = job, primary, fallback

        def needs_fallback(reply, step):
            return reply is None or (
                retry_uncertain and not _resolved(reply, step, threshold, cutoff)
            )

        approved = approval.get()
        pinned = approved.answers if approved else {}
        lookups = []
        for job, primary, fallback in prepared.values():
            if job.cache:
                lookups.append(primary)
                # A plan already knows when the first answer is enough.
                if fallback and needs_fallback(pinned.get(primary.request.key), job.step):
                    lookups.append(fallback)
        needed = list(dict.fromkeys(route.request.key for route in lookups))
        cached = read(self.cache, self.store.scope, [key for key in needed if key not in pinned])
        # A plan can run more than once, and results can share lists with their reply.
        cached |= {key: pinned[key].model_copy(deep=True) for key in needed if key in pinned}
        for route in lookups:
            route.cached = cached.get(route.request.key)

        unique = {}
        groups: dict[tuple[str, str, str, int | None], list[_Route]] = {}
        dispatches = []
        for key, (job, primary, fallback) in prepared.items():
            routes = [primary]
            if fallback and needs_fallback(primary.cached, job.step):
                routes.append(fallback)
            unique[key] = job, routes
            batch_key = None
            if primary.cached is None and not job.step.fallback:
                batch_key = primary.adapter.batch_key(primary.request, job.identity)
            if batch_key is not None:
                limit = primary.adapter.batch_limit(primary.request)
                if limit is not None and (type(limit) is not int or limit < 1):
                    raise ConfigurationError("batch_limit must be a positive integer or None")
                group = (primary.name, job.step.operation, batch_key, limit)
                groups.setdefault(group, []).append(primary)
            else:
                dispatches.extend(route for route in routes if route.cached is None)

        def combine(members):
            first = members[0]
            if len(members) == 1:
                dispatches.append(first)
                return
            member_keys = [m.request.key for m in members]
            request = first.adapter.combine([m.request for m in members])
            shared = replace(
                first,
                request=replace(request, key=digest(member_keys)),
                fields=tuple(unique[k][0].step.field for k in member_keys),
            )
            if exceeds(_payload_size(shared.request), self.client.max_bytes):
                middle = len(members) // 2
                combine(members[:middle])
                combine(members[middle:])
                return
            batch = _Batch(shared, member_keys)
            for member in members:
                member.batch = batch
            dispatches.append(shared)

        for (*_, limit), members in groups.items():
            size = limit or len(members)
            for start in range(0, len(members), size):
                combine(members[start : start + size])

        # Check every request before sending any of them.
        for route in dispatches:
            route.adapter.check()
            if exceeds(_payload_size(route.request), self.client.max_bytes):
                raise BudgetExceeded("payload limit")
        return _Stage(keys, unique, dispatches)

    def run(
        self,
        jobs,
        *,
        details=False,
        retry_uncertain=False,
        threshold=None,
        min_confidence=None,
        record_errors=False,
        with_revision=False,
        use_cutoff=True,
        more=False,
    ):
        """Preflight and execute one stage, then restore input order and multiplicity.

        Set more when the answers can lead to another stage of the same operation.
        """
        ai = self.client
        threshold = ai.threshold if threshold is None else threshold
        cutoff = ai.min_confidence if min_confidence is None else min_confidence
        if not use_cutoff:
            cutoff = None
        stage = self._preflight(jobs, retry_uncertain, threshold, cutoff)
        keys, unique = stage.keys, stage.unique
        if not keys:
            return []
        self._begin(stage, more)
        writer = CacheWriter(self.cache, self.store.scope, self.write_interval)

        def execute(entry):
            job, routes = entry
            return self._call(
                job,
                routes,
                writer,
                details=details,
                threshold=threshold,
                cutoff=cutoff,
                retry_uncertain=retry_uncertain,
                record_errors=record_errors,
                with_revision=with_revision,
            )

        try:
            if len(unique) == 1 or ai.concurrency == 1:
                results = {k: execute(entry) for k, entry in unique.items()}
            else:
                with ThreadPoolExecutor(
                    max_workers=ai.concurrency, initializer=capture.set, initargs=(capture.get(),)
                ) as workers:
                    results = dict(zip(unique, workers.map(execute, unique.values()), strict=True))
        except BaseException as error:
            # Keep the answers that finished, and raise the failure that stopped the stage.
            try:
                writer.flush()
            except CacheError as failure:
                if not isinstance(error, CacheError):
                    error.add_note(f"Some finished answers were not stored: {failure}")
            raise
        writer.flush()
        # Later stages can mutate generated records. Repeated rows need independent copies.
        if len(unique) != len(keys):
            return [deepcopy(results[key]) for key in keys]
        return list(results.values())

    def _begin(self, stage: _Stage, more: bool):
        """Decide whether a prepared stage may run."""
        self.reserve(len(stage.unanswered()))

    def _call(
        self,
        job: Job,
        routes,
        writer: CacheWriter,
        *,
        threshold,
        cutoff,
        with_revision,
        details,
        retry_uncertain,
        record_errors,
    ):
        ai = self.client
        step = job.step
        for route in routes:
            name, adapter, cached = route.name, route.adapter, route.cached
            key = route.request.key
            for retry in range(ai.retries + 1):
                started = time.monotonic()
                trace = dict(
                    key=key,
                    field=step.field,
                    model=name,
                    revision=adapter.revision,
                    source=digest(job.identity),
                    operation=step.operation,
                    schema=digest(job.schema)[:16] if job.schema else None,
                )
                try:
                    trace["hit"] = cached is not None
                    if cached is not None:
                        reply = cached
                        with self.lock:
                            self.stats.hits += 1
                    else:
                        writer.check()
                        if route.batch is not None:
                            reply = route.batch.answer(self, step, key, retry, trace)
                        else:
                            reply = self._attempt(route, step, trace)
                    if isinstance(step, RedactionStep):
                        step.check_reply(reply, job.state["text"])
                    if self.guard:
                        self.guard.check((reply.value, reply.probabilities, reply.revision))
                    result = interpret(reply, step, threshold)
                    if job.validate:
                        result = job.validate(result)
                    if job.cache and cached is None:
                        writer.add(key, reply)
                    trace.update(
                        confidence=reply.confidence,
                        probabilities=reply.probabilities,
                        reported_revision=reply.revision,
                    )
                    if step.operation in ("decide", "label"):
                        trace["p_yes"] = reply.value
                    if _low_confidence(reply, step, cutoff):
                        result = None
                        trace["reason"] = (
                            "missing confidence" if reply.confidence is None else "low confidence"
                        )
                    if result is None:
                        if step.operation == "decide":
                            trace["reason"] = (
                                "abstention" if reply.value is None else "below threshold"
                            )
                        else:
                            trace.setdefault("reason", "abstention or threshold")
                        with self.lock:
                            self.stats.unresolved += 1
                        if retry_uncertain and step.fallback and name != step.fallback:
                            break
                        if not step.nullable and not details:
                            raise Unresolved("required answer unresolved")
                    if details:
                        return Decision(
                            value=result,
                            model=name,
                            cached=cached is not None,
                            confidence=reply.confidence,
                            probabilities=reply.probabilities,
                            p_yes=trace.get("p_yes"),
                            reason=trace.get("reason"),
                            configured_revision=adapter.revision,
                            reported_revision=reply.revision,
                        )
                    return (result, reply.revision or adapter.revision) if with_revision else result
                except ContextError as error:
                    trace["error"] = type(error).__name__
                    if isinstance(error, Unresolved) and "reason" not in trace:
                        with self.lock:
                            self.stats.unresolved += 1
                    if not isinstance(error, Unresolved):
                        with self.lock:
                            self.stats.errors += 1
                    if isinstance(error, CacheError):
                        raise
                    if isinstance(error, TransientError):
                        if retry < ai.retries:
                            continue
                        if name != step.fallback and step.fallback:
                            break
                    if (
                        record_errors
                        and isinstance(error, ExecutionError)
                        and not isinstance(error, BudgetExceeded)
                    ):
                        return Decision(
                            value=None,
                            model=name,
                            cached=cached is not None,
                            configured_revision=adapter.revision,
                            error=next(
                                code.__name__
                                for code in (TransientError, InvalidResponse, ExecutionError)
                                if isinstance(error, code)
                            ),
                        )
                    raise type(error)(
                        f"{digest(job.identity)[:12]} {step.field}: {error}"
                    ) from None
                finally:
                    self._record_trace(trace, started)
        raise ExecutionError("no successful attempt")

    def _record_trace(self, trace, started):
        trace["elapsed_ms"] = round((time.monotonic() - started) * 1000, 3)
        with self.lock:
            self.stats.elapsed_ms += trace["elapsed_ms"]
            self.trace.append(trace)
            sink = capture.get()
            if sink is not None:
                sink.events.append(trace)
            self.store.put("trace", uuid4().hex, trace)

    @contextmanager
    def agent_turn(self, name, adapter, source, schema, size):
        """Record one model request made by an agent."""
        if exceeds(size, self.client.max_bytes):
            raise BudgetExceeded("prompt payload limit")
        started = time.monotonic()
        trace = dict(
            key=uuid4().hex,
            field="prompt",
            operation="generate",
            model=name,
            revision=adapter.revision,
            source=source,
            schema=schema,
            hit=False,
        )
        with self.lock:
            self.admit(name, adapter)
            self._dispatch(trace, name, ("generate",), "generate", adapter.estimated_cost)
        try:
            yield trace
        except BaseException as error:
            trace["error"] = type(error).__name__
            with self.lock:
                self.stats.errors += 1
            raise
        finally:
            self._total(trace)
            self._record_trace(trace, started)
