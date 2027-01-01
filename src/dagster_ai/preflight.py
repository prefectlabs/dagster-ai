"""Plan an operation with the code that runs it, up to the first unanswered question."""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Generic, ParamSpec, TypeVar

from .operations import BoundOperation, bounded
from .runtime import Approval, Runtime, approval
from .telemetry import Measurement, capture
from .types import ConfigurationError, Reply

P = ParamSpec("P")
T = TypeVar("T")


@dataclass(frozen=True)
class PreflightStage:
    """One round of questions that can be asked together."""

    requested: int
    """Questions before removing duplicates."""
    distinct: int
    cached: int
    requests: int
    """Model requests, if none of them needs a retry or a fallback."""
    estimated_cost: float | None
    """US dollars for those requests, or None without a declared or recorded price."""

    @property
    def outstanding(self) -> int:
        return self.distinct - self.cached


@dataclass(frozen=True)
class Preflight(Generic[T]):
    """The inference one call would need. The totals cover the stages that could be planned."""

    inputs: int
    stages: tuple[PreflightStage, ...]
    complete: bool
    """False when later stages depend on answers that are still missing."""
    _execute: Callable[[], T] = field(repr=False, compare=False)
    _answers: dict[str, Reply] = field(repr=False, compare=False)

    @property
    def distinct(self) -> int:
        return sum(stage.distinct for stage in self.stages)

    @property
    def cached(self) -> int:
        return sum(stage.cached for stage in self.stages)

    @property
    def outstanding(self) -> int:
        """Predictions that need inference."""
        return sum(stage.outstanding for stage in self.stages)

    @property
    def requests(self) -> int:
        return sum(stage.requests for stage in self.stages)

    @property
    def estimated_cost(self) -> float | None:
        costs = [stage.estimated_cost for stage in self.stages]
        return None if None in costs else sum(cost for cost in costs if cost is not None)

    def run(self, *, max_predictions: int | None = None) -> T:
        """Run the call with the cached answers found during planning.

        By default, the run can make only the outstanding predictions. An incomplete plan
        needs an explicit limit. A stage that would exceed it raises BudgetExceeded before
        sending any requests.
        """
        if max_predictions is None:
            if not self.complete:
                raise ConfigurationError(
                    "later stages are unknown, so pass max_predictions to run this plan"
                )
            max_predictions = self.outstanding
        elif type(max_predictions) is not int or max_predictions < 0:
            raise ConfigurationError("max_predictions must be a nonnegative integer")
        token = approval.set(Approval(self._answers, max_predictions))
        try:
            return self._execute()
        finally:
            approval.reset(token)


class _Planned(Exception):
    """Unwind the operation once nothing else can be planned."""


class _Planner(Runtime):
    """Record each stage. Continue only when cached answers can supply the next one."""

    def __init__(self, client, cache):
        super().__init__(client)
        self.cache = cache
        self.stages = []
        self.answers = {}
        self.complete = True

    def _begin(self, stage, more):
        known = [r for _, routes in stage.unique.values() for r in routes if r.cached is not None]
        self.answers.update((route.request.key, route.cached) for route in known)
        unanswered = stage.unanswered()
        # Fallbacks are dispatched only if the first model can't answer.
        first = {id(route) for route in unanswered}
        requests = [r for r in stage.dispatches if r.batched or id(r) in first]
        self.stages.append(
            PreflightStage(
                requested=len(stage.keys),
                distinct=len(stage.unique),
                cached=len(stage.unique) - len(unanswered),
                requests=len(requests),
                estimated_cost=_cost(requests, known),
            )
        )
        if unanswered or not more:
            self.complete = not more
            raise _Planned

    def reserve_agents(self, count):
        raise ConfigurationError("a prompt with tools chooses its own steps and can't be planned")


def _cost(requests, known) -> float | None:
    """Use declared prices, or the average price recorded with the same model's answers."""
    recorded: dict[str, list[float]] = {}
    for route in known:
        if route.cached.cost is not None:
            recorded.setdefault(route.name, []).append(route.cached.cost)
    total = 0.0
    for route in requests:
        if route.adapter.estimated_cost is not None:
            total += route.adapter.estimated_cost
        elif prices := recorded.get(route.name):
            total += sum(prices) / len(prices) * (len(route.fields) or 1)
        else:
            return None
    return total


class _Replay:
    """Let a one-shot stream be read by the plan and again by its run."""

    def __init__(self, stream: Iterator, limit: int | None):
        self.stream = stream
        self.limit = limit
        self.seen: list = []

    def __iter__(self):
        yield from self.seen
        for item in self.stream:
            self.seen.append(bounded(item, self.limit) if isinstance(item, Iterator) else item)
            yield self.seen[-1]


def _replayable(value, limit):
    if isinstance(value, Iterator):
        return _Replay(value, limit)
    if type(value) in (list, tuple) and any(isinstance(item, Iterator) for item in value):
        return [bounded(x, limit) if isinstance(x, Iterator) else x for x in value]
    if isinstance(value, Mapping) and any(isinstance(x, Iterator) for x in value.values()):
        return {
            key: bounded(x, limit) if isinstance(x, Iterator) else x for key, x in value.items()
        }
    return value


def plan_operation(ai, operation, args, kwargs) -> Preflight:
    bound = getattr(operation, "bound", operation)
    if not isinstance(bound, BoundOperation) or bound.client is not ai:
        raise ConfigurationError(
            "pass an operation from this client, such as ai.classify or ai.classify.map"
        )
    mapped = bound is not operation
    args = tuple(_replayable(value, ai.max_rows) for value in args)
    kwargs = {name: _replayable(value, ai.max_rows) for name, value in kwargs.items()}

    # Resolve shared settings once, then plan on a scratch client. It reads the same cache
    # and keeps its own counters, traces, and manifests.
    cache = ai.runtime.cache
    ai._adapters()
    ai._default_models()
    scratch = ai.model_copy(update={"cache_path": ""})
    planner = scratch._runtime = _Planner(scratch, cache)
    measurement = Measurement()
    token = capture.set(measurement)
    try:
        bound.operation.execute(scratch, mapped, args, kwargs)
    except _Planned:
        pass
    finally:
        capture.reset(token)
    return Preflight(
        inputs=measurement.inputs,
        stages=tuple(planner.stages),
        complete=planner.complete,
        _execute=lambda: bound.operation.execute(ai, mapped, args, kwargs),
        _answers=planner.answers,
    )
