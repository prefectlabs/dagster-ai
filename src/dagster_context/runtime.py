import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from decimal import Decimal
from uuid import uuid4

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
        self.reserved = 0
        self.spend = 0.0

    def capacity(self, requests, tokens=0, cost=0):
        ai = self.client
        if self.stats.calls + requests > ai.max_requests:
            raise BudgetExceeded("request limit")
        if self.reserved + tokens > ai.max_tokens:
            raise BudgetExceeded("token allowance")
        if ai.max_cost is not None and (cost is None or self.spend + cost > ai.max_cost):
            raise BudgetExceeded("unknown price or cost limit")

    def attempt(self, adapter, name, step, req, trace):
        estimate = adapter.estimated_cost
        with self.lock:
            size = len(json.dumps(asdict(req), ensure_ascii=False).encode())
            if size > self.client.max_bytes:
                raise BudgetExceeded("payload limit")
            reserve = 0 if name.startswith("fixture:") else size + req.max_tokens
            self.capacity(1, reserve, estimate)
            self.reserved += reserve
            self.spend += estimate or 0
            trace.update(
                dispatched=True,
                estimated_cost=estimate,
                decisions=(
                    len(step.options)
                    if step.operation == "label"
                    else int(step.operation in {"decide", "classify", "score"})
                ),
            )
            stats = self.stats
            stats.requests[name] = stats.requests.get(name, 0) + 1
            stats.judgments[step.field] = stats.judgments.get(step.field, 0) + (
                len(step.options) if step.operation == "label" else 1
            )
            stats.estimated_cost = (
                None
                if estimate is None or stats.estimated_cost is None
                else stats.estimated_cost + estimate
            )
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
            if used is not None and used > reserve:
                raise BudgetExceeded("usage exceeded reservation")
            return reply
        except ContextError as error:
            if self.guard or isinstance(step, RedactionStep):
                raise type(error)("protected adapter request failed") from None
            raise
        except Exception:
            raise ExecutionError("provider or response failure") from None
        finally:
            with self.lock:
                for metric in ("input_tokens", "output_tokens", "tokens"):
                    prior, delta = getattr(stats, metric), trace.get(metric)
                    setattr(
                        stats, metric, None if prior is None or delta is None else prior + delta
                    )

    def prepare(self, step, state, identity, name, schema=None):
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
        return adapter, req

    def preflight(self, jobs) -> None:
        """Check every known miss at this stage before dispatching its first request."""
        tokens = 0
        price: float | None = 0.0
        requests = 0
        for step, state, identity, schema in jobs:
            adapter, req = self.prepare(step, state, identity, step.model, schema)
            if self.store.get("cache", req.key) is not None:
                continue
            size = len(json.dumps(asdict(req), ensure_ascii=False).encode())
            if size > self.client.max_bytes:
                raise BudgetExceeded(f"{digest(identity)[:12]} payload limit")
            requests += 1
            if not step.model.startswith("fixture:"):
                tokens += size + req.max_tokens
            price = (
                None
                if price is None or adapter.estimated_cost is None
                else price + adapter.estimated_cost
            )
            try:
                self.capacity(requests, tokens, price)
            except BudgetExceeded as exc:
                raise BudgetExceeded(f"{digest(identity)[:12]} {step.field}: {exc}") from None

    def call(
        self,
        step,
        state,
        identity,
        *,
        schema=None,
        validate=None,
        threshold=None,
        with_revision=False,
        details=False,
        min_confidence=None,
        retry_uncertain=False,
    ):
        ai = self.client
        for name in filter(None, [step.model, step.fallback]):
            adapter, req = self.prepare(step, state, identity, name, schema)
            key = req.key
            for retry in range(ai.retries + 1):
                started = time.monotonic()
                trace = dict(
                    key=key,
                    field=step.field,
                    model=name,
                    revision=adapter.revision,
                    source=digest(identity),
                    operation=step.operation,
                    schema=digest(schema)[:16] if schema else None,
                )
                try:
                    cached = self.store.get("cache", key)
                    trace["hit"] = cached is not None
                    if cached is not None:
                        reply = Reply.model_validate(cached)
                        with self.lock:
                            self.stats.hits += 1
                    else:
                        reply = self.attempt(adapter, name, step, req, trace)
                    if isinstance(step, RedactionStep):
                        step.check_reply(reply, state["text"])
                    if self.guard:
                        self.guard.check((reply.value, reply.probabilities, reply.revision))
                    result = interpret(
                        reply, step, threshold if threshold is not None else ai.threshold
                    )
                    if validate:
                        result = validate(result)
                    if cached is None:
                        self.store.put("cache", key, reply.model_dump(mode="json"))
                    trace.update(
                        confidence=reply.confidence,
                        probabilities=reply.probabilities,
                        reported_revision=reply.revision,
                    )
                    if step.operation in ("decide", "label"):
                        trace["p_yes"] = reply.value
                    cutoff = ai.min_confidence if min_confidence is None else min_confidence
                    if (
                        step.operation in ("classify", "score")
                        and cutoff is not None
                        and (reply.confidence is None or reply.confidence < cutoff)
                    ):
                        result = None
                        trace["reason"] = (
                            "missing confidence" if reply.confidence is None else "low confidence"
                        )
                    if result is None:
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
                        )
                    return (result, reply.revision) if with_revision else result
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
                    raise type(error)(f"{digest(identity)[:12]} {step.field}: {error}") from None
                finally:
                    trace["elapsed_ms"] = round((time.monotonic() - started) * 1000, 3)
                    with self.lock:
                        self.stats.elapsed_ms += trace["elapsed_ms"]
                        self.trace.append(trace)
                        sink = capture.get()
                        if sink is not None:
                            sink.events.append(trace)
                        self.store.put("trace", uuid4().hex, trace)
        raise ExecutionError("no successful attempt")

    def batch(self, rows, fn):
        if len(rows) > self.client.max_rows:
            raise BudgetExceeded("row limit")
        if not rows:
            return []
        with ThreadPoolExecutor(
            max_workers=self.client.concurrency, initializer=capture.set, initargs=(capture.get(),)
        ) as workers:
            return list(workers.map(fn, rows))
