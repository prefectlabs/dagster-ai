"""Bind a batch implementation to both single and mapped calls."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import is_dataclass
from functools import partial, update_wrapper, wraps
from inspect import Parameter, Signature, signature
from itertools import islice
from typing import Any, Concatenate, Protocol, TypeVar, get_args, get_origin, overload

from pydantic import BaseModel

from .telemetry import count_rows, observed
from .types import BudgetExceeded, ConfigurationError, InvalidResponse

K = TypeVar("K")
T = TypeVar("T")
Item = TypeVar("Item", contravariant=True)
Result = TypeVar("Result")


class Mapped(Protocol[Item, Result]):
    """Default public types for an operation whose result has one fixed type."""

    def __call__(self, inputs: Item, **kwargs) -> Result: ...
    @overload
    def map(self, inputs: Mapping[K, Item], **kwargs) -> dict[K, Result]: ...
    @overload
    def map(self, inputs: Iterable[Item], **kwargs) -> list[Result]: ...


def bounded(values, limit):
    """Read at most one item beyond the row limit, even for streaming inputs."""
    rows = list(islice(values, limit + 1))
    if len(rows) > limit:
        raise BudgetExceeded("row limit")
    return rows


def collection(values):
    """Exclude scalars that Python would silently iterate as fields or characters."""
    if (
        not isinstance(values, Iterable)
        or isinstance(values, (str, bytes, bytearray, memoryview, Mapping, BaseModel))
        or is_dataclass(values)
    ):
        raise ConfigurationError("expected an iterable collection of inputs")
    return values


def _values(mapping, keys):
    """Capture keys alongside values only as far as the batch reader allows."""
    for key, value in mapping.items():
        keys.append(key)
        yield value


def _batch(values, ai):
    rows = bounded(values, ai.max_rows)
    return rows, len(rows)


def _signature(implementation, over, *, mapped):
    """Show the public data shape to inspect.signature and notebook help."""
    params = list(implementation.parameters.values())[1:]
    data = implementation.parameters[over]
    result = implementation.return_annotation
    if get_origin(data.annotation) is list:
        (item,) = get_args(data.annotation)
        data = data.replace(annotation=Mapping[K, item] | Iterable[item] if mapped else item)
    if mapped:
        data = data.replace(default=Parameter.empty)
        if get_origin(result) is list:
            (output,) = get_args(result)
            result = dict[K, output] | result
    elif get_origin(result) is list:
        (result,) = get_args(result)
    else:
        result = Signature.empty
    return Signature([data if p.name == over else p for p in params], return_annotation=result)


class Operation:
    """Descriptor for a function that takes a batch and returns one result per input."""

    def __init__(self, fn, over, many, batch):
        implementation = signature(fn)
        over = over or list(implementation.parameters)[1]
        self.over = over
        self.single = _signature(implementation, over, mapped=False)
        self.mapped = _signature(implementation, over, mapped=True)

        @observed
        @wraps(fn)
        def execute(ai, mapped, args, kwargs):
            public = self.mapped if mapped else self.single
            bound = public.bind(*args, **kwargs)
            value = bound.arguments.get(over)
            keys = None
            if mapped and isinstance(value, Mapping):
                keys = []
                rows, count = batch(_values(value, keys), ai)
            elif mapped:
                rows, count = batch(collection(value), ai)
            else:
                rows, count = [value], 1
            bound.arguments[over] = rows
            count_rows(count, 0)
            results = fn(ai, *bound.args, **bound.kwargs)
            if len(results) != len(rows):
                raise InvalidResponse("expected one result per input")
            count_rows(count, sum(map(len, results)) if many else len(results))
            if keys is not None:
                return dict(zip(keys, results, strict=True))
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
        self.__signature__ = operation.single

    def _run(self, mapped, /, *args, **kwargs):
        ai = self.client
        if ai is None:
            # Standalone calls use one client for the entire operation.
            settings = self.owner.model_fields.keys() - self.__signature__.parameters.keys()
            ai = self.owner(**{k: kwargs.pop(k) for k in list(kwargs) if k in settings})
        return self.operation.execute(ai, mapped, args, kwargs)

    def __call__(self, *args, **kwargs):
        return self._run(False, *args, **kwargs)

    @property
    def map(self):
        """Run independently on each input, preserving order and nested results."""
        mapped = partial(self._run, True)
        mapped.__name__ = self.__name__ + ".map"
        mapped.__doc__ = self.__doc__
        mapped.__signature__ = self.operation.mapped
        return mapped


@overload
def operation() -> Callable[
    [Callable[Concatenate[Any, list[Item], ...], list[Result]]], Mapped[Item, Result]
]: ...
@overload
def operation(
    contract: Callable[..., T],
    *,
    over: str | None = None,
    many: bool = False,
    batch: Callable = ...,
) -> Callable[[Callable], T]: ...
def operation(contract=None, *, over=None, many=False, batch=_batch):
    """Infer simple input/result pairs or supply a contract for richer overloads."""

    def decorate(fn):
        return Operation(fn, over, many, batch)

    return decorate
