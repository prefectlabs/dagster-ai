"""Bind a batch implementation to both single and mapped calls."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import is_dataclass
from functools import partial, update_wrapper, wraps
from inspect import Parameter, Signature, signature
from itertools import islice
from typing import (
    Annotated,
    Any,
    Concatenate,
    Literal,
    Protocol,
    TypeVar,
    get_args,
    get_origin,
    overload,
)

from pydantic import BaseModel

from .results import MappedResult, MapResults, Rows, Value
from .telemetry import count_rows, observed
from .types import BudgetExceeded, ConfigurationError, InvalidResponse, exceeds

K = TypeVar("K")
T = TypeVar("T")
Item = TypeVar("Item")
Result = TypeVar("Result")
Batch = Mapping[Any, Value[T]] | Rows[T]


class Mapped(Protocol[Item, Result]):
    """Default public types for an operation whose result has one fixed type."""

    def __call__(self, data: Value[Item], **kwargs) -> Result: ...
    @overload
    def map(
        self: "Mapped[Item, list[T]]", data: Batch[Item], *, flatten: Literal[True], **kwargs
    ) -> MapResults[Item, T]: ...
    @overload
    def map(
        self, data: Mapping[K, Value[Item]], *, flatten: Literal[False] = ..., **kwargs
    ) -> dict[K, Result]: ...
    @overload
    def map(
        self, data: Rows[Item], *, flatten: Literal[False] = ..., **kwargs
    ) -> MapResults[Item, Result]: ...
    @overload
    def map(
        self: "Mapped[Item, list[T]]", data: Mapping[K, Value[Item]], *, flatten: bool, **kwargs
    ) -> dict[K, list[T]] | MapResults[Item, T]: ...
    @overload
    def map(
        self: "Mapped[Item, list[T]]", data: Rows[Item], *, flatten: bool, **kwargs
    ) -> MapResults[Item, list[T]] | MapResults[Item, T]: ...


def bounded(values, limit):
    """Read at most one item beyond the row limit, even for streaming inputs."""
    rows = list(values if limit is None else islice(values, limit + 1))
    if exceeds(len(rows), limit):
        raise BudgetExceeded("row limit")
    return rows


def collection(values):
    """Exclude scalars that Python would silently iterate as fields or characters."""
    if (
        not isinstance(values, Iterable)
        or isinstance(values, (str, bytes, bytearray, memoryview, Mapping, BaseModel))
        or is_dataclass(values)
    ):
        raise ConfigurationError("expected an iterable collection to map over")
    return values


def _output(value):
    """Unwrap a row or an entire result set before building requests."""
    if isinstance(value, MappedResult):
        return value.output
    if isinstance(value, MapResults):
        return value.outputs()
    return value


def _input(value):
    # A filtered list, slice, or projected record may also contain pairs.
    # Leave ordinary inputs intact and avoid walking arbitrary object graphs.
    if isinstance(value, MapResults):
        return value.outputs()
    if isinstance(value, (list, tuple)) and any(
        isinstance(row, (MappedResult, MapResults)) for row in value
    ):
        return [_output(row) for row in value]
    if isinstance(value, dict) and any(
        isinstance(row, (MappedResult, MapResults)) for row in value.values()
    ):
        return {key: _output(row) for key, row in value.items()}
    return _output(value)


def _values(mapping, keys):
    """Capture keys alongside values only as far as the batch reader allows."""
    for key, value in mapping.items():
        keys.append(key)
        yield value


def _batch(values, ai):
    rows = bounded(values, ai.max_rows)
    return rows, len(rows)


def list_result(annotation):
    """Recognize list outputs without inspecting or consuming input values."""
    if get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    origin = get_origin(annotation) or annotation
    return isinstance(origin, type) and issubclass(origin, list)


def _signature(implementation, over, *, mapped, can_flatten=False, generates=False):
    """Show the public data shape to inspect.signature and notebook help."""
    params = list(implementation.parameters.values())[1:]
    data = implementation.parameters[over]
    if generates:
        params = [p for p in params if mapped or p.name != over]
        if mapped:
            params = _keyword_only(params, "instructions")
    result = implementation.return_annotation
    item = Any
    if get_origin(data.annotation) is list:
        (item,) = get_args(data.annotation)
        data = data.replace(annotation=Mapping[K, item] | Iterable[item] if mapped else item)
    if mapped:
        data = data.replace(default=Parameter.empty)
        if can_flatten:
            option = Parameter("flatten", Parameter.KEYWORD_ONLY, default=False, annotation=bool)
            # Keep **kwargs last for operations such as extract.
            index = -1 if params[-1].kind == Parameter.VAR_KEYWORD else len(params)
            params.insert(index, option)
        if get_origin(result) is list:
            (output,) = get_args(result)
            result = dict[K, output] | MapResults[item, output]
            if list_result(output):
                if get_origin(output) is Annotated:
                    output = get_args(output)[0]
                result |= MapResults[item, next(iter(get_args(output)), Any)]
    elif get_origin(result) is list:
        (result,) = get_args(result)
    else:
        result = Signature.empty
    return Signature([data if p.name == over else p for p in params], return_annotation=result)


def _keyword_only(params, name):
    """Move one parameter to the front of the keyword-only group."""
    moved = next(p for p in params if p.name == name).replace(kind=Parameter.KEYWORD_ONLY)
    rest = [p for p in params if p.name != name]
    index = next(i for i, p in enumerate(rest) if p.kind == Parameter.KEYWORD_ONLY)
    return [*rest[:index], moved, *rest[index:]]


class Operation:
    """Descriptor for a function that takes a batch and returns one result per input."""

    def __init__(self, fn, over, many, batch, flatten_if, generates):
        implementation = signature(fn)
        over = over or list(implementation.parameters)[1]
        self.over = over
        self.single = _signature(implementation, over, mapped=False, generates=generates)
        can_flatten = many or flatten_if is not None or list_result(self.single.return_annotation)
        self.mapped = _signature(
            implementation,
            over,
            mapped=True,
            can_flatten=can_flatten,
            generates=generates,
        )

        @observed
        @wraps(fn)
        def execute(ai, mapped, args, kwargs):
            public = self.mapped if mapped else self.single
            if "flatten" in kwargs and "flatten" not in public.parameters:
                raise TypeError("flatten is only available on .map() for list results")
            bound = public.bind(*args, **kwargs)
            flatten = bound.arguments.pop("flatten", False)
            if not isinstance(flatten, bool):
                raise ConfigurationError("flatten must be a boolean")
            value = bound.arguments.get(over)
            keys = None
            if mapped:
                if isinstance(value, Mapping):
                    keys = None if flatten else []
                    values = value.values() if flatten else _values(value, keys)
                else:
                    values = collection(value)
                rows, count = batch(map(_input, values), ai)
                # Keep one-shot histories and candidate groups usable after the call.
                rows = [
                    bounded(row, ai.max_rows) if isinstance(row, Iterator) else row for row in rows
                ]
            else:
                rows, count = [_input(value)], 1
            bound.arguments[over] = rows
            if "context" in bound.arguments:
                bound.arguments["context"] = _input(bound.arguments["context"])
            count_rows(count, 0)
            if flatten and flatten_if is not None and not flatten_if(bound.arguments):
                raise ConfigurationError("flatten=True requires a list result per input")
            # A generative call has no data of its own, so its public parameter
            # order differs from the batch implementation.
            results = (
                fn(ai, **bound.arguments) if generates else fn(ai, *bound.args, **bound.kwargs)
            )
            if len(results) != len(rows):
                raise InvalidResponse("expected one result per input")
            count_rows(count, sum(map(len, results)) if many else len(results))
            if not mapped:
                return results[0]
            if keys is not None:
                return dict(zip(keys, results, strict=True))
            pairs = MapResults(
                MappedResult(row, result) for row, result in zip(rows, results, strict=True)
            )
            if flatten:
                pairs = pairs.flatten()
                count_rows(count, len(pairs))
            return pairs

        self.execute = execute

    def __get__(self, client, owner):
        return BoundOperation(self, client, owner)


class BoundOperation:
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
        """Preserve groups by default. For list results, flatten=True joins one level."""
        mapped = partial(self._run, True)
        mapped.bound = self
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
    flatten_if: Callable[[dict], bool] | None = None,
    batch: Callable = ...,
    generates: bool = ...,
) -> Callable[[Callable], T]: ...
def operation(
    contract=None, *, over=None, many=False, flatten_if=None, batch=_batch, generates=False
):
    """Infer fixed result types or supply a contract for richer overloads.

    Use many for operations producing multiple rows. When the return type varies
    by call, flatten_if checks the bound arguments before any model requests.
    generates marks an operation that works from instructions. Only its .map() takes data.
    """

    def decorate(fn):
        return Operation(fn, over, many, batch, flatten_if, generates)

    return decorate
