"""Keep the input for each mapped output outside model requests."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeAlias, TypeVar

from .types import ConfigurationError

InputT = TypeVar("InputT", covariant=True)
OutputT = TypeVar("OutputT", covariant=True)
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class MappedResult(Generic[InputT, OutputT]):
    """One step of a map. The input is retained even when omitted from repr."""

    input: InputT = field(repr=False)
    output: OutputT


class MapResults(tuple[MappedResult[InputT, OutputT], ...]):
    """Ordered input/output pairs. Subsequent AI operations read just the outputs."""

    def inputs(self) -> list[InputT]:
        """Return the input for each result, including repeats after flattening."""
        return [row.input for row in self]

    def outputs(self) -> list[OutputT]:
        """Return plain values for Python, DataFrames, or storage."""
        return [row.output for row in self]

    def flatten(self: "MapResults[InputT, list[T]]") -> "MapResults[InputT, T]":
        """Pair each member of a list output with its input, preserving order."""
        if not all(isinstance(row.output, list) for row in self):
            raise ConfigurationError("flatten requires a list result per input")
        return MapResults(MappedResult(row.input, item) for row in self for item in row.output)


Value: TypeAlias = MappedResult[Any, T] | T
Rows = Iterable[MappedResult[Any, T]] | Iterable[T]
