import json
import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from uuid import uuid4

from .adapters import Adapter
from .plan import Job
from .redaction import RedactionStep
from .store import Store
from .telemetry import capture
from .types import (
    BudgetExceeded,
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
)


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
class _Budget:
    requests: int = 0
    tokens: int = 0
    cost: Decimal = Decimal(0)

    def add(self, other: "_Budget", times: int = 1) -> None:
        self.requests += other.requests * times
        self.tokens += other.tokens * times
        self.cost += other.cost * times


@dataclass
class _Route:
    name: str
    adapter: Adapter
    request: Request
    cached: dict | None
    budget: _Budget | None = None
    batch: "_Batch | None" = None
    fields: tuple[str, ...] = ()


@dataclass
class _Batch:
    """Share one provider attempt per retry. Each member keeps its own cache key."""

    route: _Route
    keys: list[str]
    attempts: dict[int, Future] = field(default_factory=dict)

    def answer(self, runtime, step, key, retry, trace, reservation):
        # Whichever worker reaches this attempt first owns it. The others
        # never wait for a queued job on their own worker pool.
        with runtime.lock:
            first = retry not in self.attempts
            future = self.attempts.setdefault(retry, Future())
        if first:
            try:
                response = runtime._attempt(self.route, step, trace, reservation)
                if not isinstance(response.value, list) or len(response.value) != len(self.keys):
                    raise InvalidResponse("expected one result per batch member")
                answers = {
                    k: Reply(
                        key=k,
                        value=value,
                        revision=response.revision,
                        finish=response.finish,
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
        self.store = Store(
            client.cache_path, digest([client.tenant, client.account, client.authority])
        )
        self.lock = threading.RLock()
        self.trace = []
        self.pool = ThreadPoolExecutor(max_workers=client.concurrency)
        # Dispatched attempts plus capacity held by in-flight stages.
        self.allocated = _Budget()

    def capacity(self, budget):
        ai = self.client
        if self.allocated.requests + budget.requests > ai.max_requests:
            raise BudgetExceeded("request limit")
        if self.allocated.tokens + budget.tokens > ai.max_tokens:
            raise BudgetExceeded("token allowance")
        if ai.max_cost is not None and self.allocated.cost + budget.cost > Decimal(
            str(ai.max_cost)
        ):
            raise BudgetExceeded("unknown price or cost limit")

    def estimate(self, adapter, req):
        adapter.check()
        size = _payload_size(req)
        if size > self.client.max_bytes:
            raise BudgetExceeded("payload limit")
        if self.client.max_cost is not None and adapter.estimated_cost is None:
            raise BudgetExceeded("unknown price or cost limit")
        tokens = adapter.reservation(req, size)
        return _Budget(1, tokens, Decimal(str(adapter.estimated_cost or 0)))

    def _attempt(self, route: _Route, step, trace, reservation):
        adapter, name, req = route.adapter, route.name, route.request
        estimate = adapter.estimated_cost
        if route.budget is None:
            raise BudgetExceeded("unreserved request")
        with self.lock:
            # Only capacity left over after dispatch is refundable.
            reservation.add(route.budget, -1)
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
            trace.update(
                tokens=used,
                input_tokens=0 if used == 0 else reply.input_tokens,
                output_tokens=0 if used == 0 else reply.output_tokens,
            )
            if used is not None and used > route.budget.tokens:
                raise BudgetExceeded("usage exceeded reservation")
            return reply
        except ContextError as error:
            if self.guard or isinstance(step, RedactionStep):
                raise type(error)("protected adapter request failed") from None
            raise
        except Exception:
            raise ExecutionError("provider or response failure") from None
        finally:
            self._record_tokens(trace)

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
        stats.estimated_cost = (
            None
            if estimate is None or stats.estimated_cost is None
            else stats.estimated_cost + estimate
        )

    def _record_tokens(self, trace):
        stats = self.stats
        with self.lock:
            for metric in ("input_tokens", "output_tokens", "tokens"):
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
        return _Route(name, adapter, req, self.store.get("cache", req.key) if job.cache else None)

    def _preflight(self, jobs, retry_uncertain, threshold, cutoff):
        """Pin the authorized routes and cache snapshots used to price the stage."""
        unique = {}
        keys = []
        groups: dict[tuple[str, str, str, int | None], list[_Route]] = {}
        dispatches = []
        for job in jobs:
            primary = self._prepare(job, job.step.model)
            key = primary.request.key
            keys.append(key)
            if key in unique:
                continue
            routes = [primary]
            if job.step.fallback:
                fallback = self._prepare(job, job.step.fallback)
                if primary.cached is None or (
                    retry_uncertain
                    and not _resolved(
                        Reply.model_validate(primary.cached), job.step, threshold, cutoff
                    )
                ):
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
            if _payload_size(shared.request) > self.client.max_bytes:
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

        budget = _Budget()
        for route in dispatches:
            route.budget = self.estimate(route.adapter, route.request)
            budget.add(route.budget, self.client.retries + 1)
        return keys, unique, budget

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
    ):
        """Preflight and execute one stage, then restore input order and multiplicity."""
        ai = self.client
        threshold = ai.threshold if threshold is None else threshold
        cutoff = ai.min_confidence if min_confidence is None else min_confidence
        keys, unique, remaining = self._preflight(jobs, retry_uncertain, threshold, cutoff)
        if not keys:
            return []

        def execute(entry):
            job, routes = entry
            return self._call(
                job,
                routes,
                remaining,
                details=details,
                threshold=threshold,
                cutoff=cutoff,
                retry_uncertain=retry_uncertain,
                record_errors=record_errors,
                with_revision=with_revision,
            )

        with self.lock:
            self.capacity(remaining)
            self.allocated.add(remaining)
        try:
            if len(unique) == 1 or ai.concurrency == 1:
                results = {k: execute(entry) for k, entry in unique.items()}
            else:
                with ThreadPoolExecutor(
                    max_workers=ai.concurrency, initializer=capture.set, initargs=(capture.get(),)
                ) as workers:
                    results = dict(zip(unique, workers.map(execute, unique.values()), strict=True))
            # Later stages can mutate generated records. Repeated rows need independent copies.
            if len(unique) != len(keys):
                return [deepcopy(results[key]) for key in keys]
            return list(results.values())
        finally:
            with self.lock:
                self.allocated.add(remaining, -1)

    def _call(
        self,
        job: Job,
        routes,
        reservation,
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
                        reply = Reply.model_validate(cached)
                        with self.lock:
                            self.stats.hits += 1
                    elif route.batch is not None:
                        reply = route.batch.answer(self, step, key, retry, trace, reservation)
                    else:
                        reply = self._attempt(route, step, trace, reservation)
                    if isinstance(step, RedactionStep):
                        step.check_reply(reply, job.state["text"])
                    if self.guard:
                        self.guard.check((reply.value, reply.probabilities, reply.revision))
                    result = interpret(reply, step, threshold)
                    if job.validate:
                        result = job.validate(result)
                    if job.cache and cached is None:
                        self.store.put("cache", key, reply.model_dump(mode="json"))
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

    def check_agent_batch(self, count):
        # Each run will need at least one turn, even with repeated inputs.
        with self.lock:
            self.capacity(_Budget(count, count * self.client.output_tokens))
        if count and self.client.max_cost is not None:
            raise BudgetExceeded("unknown agent price")

    @contextmanager
    def agent_turn(self, name, revision, source, schema, size, *, provider_tools=False):
        """Reserve a turn once its inputs (including any tool results) are known."""
        if size > self.client.max_bytes:
            raise BudgetExceeded("prompt payload limit")
        budget = _Budget(1, size + self.client.output_tokens)
        started = time.monotonic()
        trace = dict(
            key=uuid4().hex,
            field="prompt",
            operation="generate",
            model=name,
            revision=revision,
            source=source,
            schema=schema,
            hit=False,
        )
        with self.lock:
            self.capacity(budget)
            self.allocated.add(budget)
            self._dispatch(trace, name, ("generate",), "generate", None)
        try:
            yield trace
            excess = (trace.get("tokens") or 0) - budget.tokens
            if excess > 0:
                if not provider_tools:
                    raise BudgetExceeded("usage exceeded reservation")
                # Search results and fetched pages are added by the provider, so they can't
                # be reserved in advance. Charge what the turn actually used.
                with self.lock:
                    extra = _Budget(tokens=excess)
                    self.capacity(extra)
                    self.allocated.add(extra)
        except BaseException as error:
            trace["error"] = type(error).__name__
            with self.lock:
                self.stats.errors += 1
            raise
        finally:
            self._record_tokens(trace)
            self._record_trace(trace, started)
