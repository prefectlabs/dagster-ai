"""Bind the same batch implementation to client and module-level operations."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import is_dataclass
from functools import update_wrapper, wraps
from inspect import signature
from typing import TypeVar, cast

from pydantic import BaseModel

from .decisions import DecisionInput
from .telemetry import count_rows, observed
from .types import BudgetExceeded, ConfigurationError, InvalidResponse

T = TypeVar("T")


def is_collection(values):
    """Exclude scalar inputs that Python would silently iterate as fields or characters."""
    return (
        isinstance(values, Iterable)
        and not isinstance(values, (str, bytes, bytearray, memoryview, Mapping, BaseModel))
        and not is_dataclass(values)
    )


def _batch(values, ai):
    """Read bounded inputs once. Multiple questions can refer to the same row."""
    if not is_collection(values):
        raise ConfigurationError("map expects an iterable of inputs")
    rows = []
    identities = set()
    count = 0
    questions = 0
    for value in values:
        if isinstance(value, DecisionInput):
            if not isinstance(value.identity, str):
                raise ConfigurationError("supply a string row identity")
            # Even an empty evidence record costs two bytes. Bound streams
            # that keep supplying questions for the same row.
            questions += 1
            if 2 * questions > ai.max_bytes:
                raise BudgetExceeded("input limit")
            if value.identity not in identities:
                identities.add(value.identity)
                count += 1
        else:
            count += 1
        if count > ai.max_rows:
            raise BudgetExceeded("row limit")
        rows.append(value)
    return rows, count


class Operation:
    """Descriptor for a function that takes a batch and returns one result per input."""

    def __init__(self, fn, over, many):
        self.signature = signature(fn)
        self.over = over or list(self.signature.parameters)[1]

        @observed
        @wraps(fn)
        def execute(ai, mapped, args, kwargs):
            bound = self.signature.bind(ai, *args, **kwargs)
            value = bound.arguments.get(self.over)
            rows, count = _batch(value, ai) if mapped else ([value], 1)
            bound.arguments[self.over] = rows
            count_rows(count, 0)
            results = fn(*bound.args, **bound.kwargs)
            if len(results) != len(rows):
                raise InvalidResponse("expected one result per input")
            count_rows(count, sum(map(len, results)) if many else len(results))
            return results if mapped else results[0]

        self.execute = execute

    def __get__(self, client, owner):
        return _BoundOperation(self, client, owner)


class _BoundOperation:
    def __init__(self, operation, client, owner):
        self.operation = operation
        self.client = client
        self.owner = owner
        update_wrapper(self, operation.execute)
        sig = operation.signature
        self.__signature__ = sig.replace(parameters=list(sig.parameters.values())[1:])

    def _run(self, mapped, args, kwargs):
        ai = self.client
        if ai is None:
            # Standalone calls share one client across the whole map. Explicit
            # operation options (such as threshold) still belong to the operation.
            settings = self.owner.model_fields.keys() - self.__signature__.parameters.keys()
            ai = self.owner(**{k: kwargs.pop(k) for k in list(kwargs) if k in settings})
        return self.operation.execute(ai, mapped, args, kwargs)

    def __call__(self, *args, **kwargs):
        return self._run(False, args, kwargs)

    def map(self, *args, **kwargs):
        """Run independently on each input, preserving order and nested results."""
        return self._run(True, args, kwargs)


def operation(
    contract: Callable[..., T], *, over: str | None = None, many: bool = False
) -> Callable[[Callable], T]:
    """Expose one typed operation. By default the first argument is the data."""

    def decorate(fn):
        return cast(T, Operation(fn, over, many))

    return decorate
