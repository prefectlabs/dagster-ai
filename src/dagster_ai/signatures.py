"""Public overloads for operations whose result depends on arguments or flags.

Fixed input and result types are inferred by @operation(). Both entry points
share these types and the same runtime descriptor.

Keep iterable overloads for MappedResult before plain iterables. A row can
itself satisfy the evidence protocol, and the next input type is its output.
Combining both cases in a union prevents mypy from inferring that type.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal, Protocol, TypeVar, overload

from typing_extensions import TypeForm

from .decisions import Evidence
from .inputs import DecisionInput
from .operations import Batch
from .ranking import Ranked
from .redaction import Text
from .results import MappedResult, MapResults, Value
from .retrieval import Passage
from .specialists import Box, Estimate, Image, Mask, Track
from .specialists import Document as ParsedDocument
from .tools import Tool
from .types import Citation, Decision, Source
from .types import Match as Matched

K = TypeVar("K")
V = TypeVar("V")
Input = str | Source
Document = Input | ParsedDocument | Sequence[Input | ParsedDocument]
InputT = TypeVar("InputT")
Doc = TypeVar("Doc", bound=Document)
E = TypeVar("E", bound=Evidence)
ErrorMode = Literal["raise", "record"]
Choices = Sequence[V] | type[V]
RaiseOnly = Literal["raise"]
SentimentLabelMode = Literal["label", "binary"]
SentimentMode = Literal[SentimentLabelMode, "score"]


class Redact(Protocol):
    def __call__(self, data: Value[Text], **kw) -> Text: ...
    @overload
    def map(self, data: Mapping[K, Value[Text]], **kw) -> dict[K, Text]: ...
    @overload
    def map(self, data: Iterable[MappedResult[Any, Text]], **kw) -> MapResults[Text, Text]: ...
    @overload
    def map(self, data: Iterable[Text], **kw) -> MapResults[Text, Text]: ...


class Cast(Protocol):
    @overload
    def __call__(self, data: Value[Document], target: TypeForm[V], **kw) -> V: ...
    @overload
    def __call__(self, data: Value[Document], *, instructions: str, **kw) -> str: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[Doc]],
        target: TypeForm[list[V]],
        *,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[Doc, V]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Doc]],
        target: TypeForm[list[V]],
        *,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[Doc, V]: ...
    @overload
    def map(
        self, data: Iterable[Doc], target: TypeForm[list[V]], *, flatten: Literal[True], **kw
    ) -> MapResults[Doc, V]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[Doc]],
        target: TypeForm[V],
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, V]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[Doc]],
        *,
        instructions: str,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, str]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Doc]],
        target: TypeForm[V],
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[Doc, V]: ...
    @overload
    def map(
        self,
        data: Iterable[Doc],
        target: TypeForm[V],
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[Doc, V]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Doc]],
        *,
        instructions: str,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[Doc, str]: ...
    @overload
    def map(
        self, data: Iterable[Doc], *, instructions: str, flatten: Literal[False] = ..., **kw
    ) -> MapResults[Doc, str]: ...
    @overload
    def map(
        self, data: Mapping[K, Value[Doc]], target: TypeForm[list[V]], *, flatten: bool, **kw
    ) -> dict[K, list[V]] | MapResults[Doc, V]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Doc]],
        target: TypeForm[list[V]],
        *,
        flatten: bool,
        **kw,
    ) -> MapResults[Doc, list[V]] | MapResults[Doc, V]: ...
    @overload
    def map(
        self, data: Iterable[Doc], target: TypeForm[list[V]], *, flatten: bool, **kw
    ) -> MapResults[Doc, list[V]] | MapResults[Doc, V]: ...


class Extract(Protocol):
    @overload
    def __call__(
        self, data: Value[Document | Iterable[Source]], output: type[V], **kw
    ) -> list[V]: ...
    @overload
    def __call__(
        self, data: Value[Document | Iterable[Source]], *, instructions: str, **kw
    ) -> list[str]: ...
    @overload
    def map(
        self, data: Mapping[K, Value[Doc]], output: type[V], *, flatten: Literal[True], **kw
    ) -> MapResults[Doc, V]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Doc]],
        output: type[V],
        *,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[Doc, V]: ...
    @overload
    def map(
        self, data: Iterable[Doc], output: type[V], *, flatten: Literal[True], **kw
    ) -> MapResults[Doc, V]: ...
    @overload
    def map(
        self, data: Mapping[K, Value[Doc]], *, instructions: str, flatten: Literal[True], **kw
    ) -> MapResults[Doc, str]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Doc]],
        *,
        instructions: str,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[Doc, str]: ...
    @overload
    def map(
        self, data: Iterable[Doc], *, instructions: str, flatten: Literal[True], **kw
    ) -> MapResults[Doc, str]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[Doc]],
        output: type[V],
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[V]]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[Doc]],
        *,
        instructions: str,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[str]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Doc]],
        output: type[V],
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[Doc, list[V]]: ...
    @overload
    def map(
        self, data: Iterable[Doc], output: type[V], *, flatten: Literal[False] = ..., **kw
    ) -> MapResults[Doc, list[V]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Doc]],
        *,
        instructions: str,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[Doc, list[str]]: ...
    @overload
    def map(
        self, data: Iterable[Doc], *, instructions: str, flatten: Literal[False] = ..., **kw
    ) -> MapResults[Doc, list[str]]: ...
    @overload
    def map(
        self, data: Mapping[K, Value[Doc]], output: type[V], *, flatten: bool, **kw
    ) -> dict[K, list[V]] | MapResults[Doc, V]: ...
    @overload
    def map(
        self, data: Mapping[K, Value[Doc]], *, instructions: str, flatten: bool, **kw
    ) -> dict[K, list[str]] | MapResults[Doc, str]: ...
    @overload
    def map(
        self, data: Iterable[MappedResult[Any, Doc]], output: type[V], *, flatten: bool, **kw
    ) -> MapResults[Doc, list[V]] | MapResults[Doc, V]: ...
    @overload
    def map(
        self, data: Iterable[Doc], output: type[V], *, flatten: bool, **kw
    ) -> MapResults[Doc, list[V]] | MapResults[Doc, V]: ...
    @overload
    def map(
        self, data: Iterable[MappedResult[Any, Doc]], *, instructions: str, flatten: bool, **kw
    ) -> MapResults[Doc, list[str]] | MapResults[Doc, str]: ...
    @overload
    def map(
        self, data: Iterable[Doc], *, instructions: str, flatten: bool, **kw
    ) -> MapResults[Doc, list[str]] | MapResults[Doc, str]: ...


class Prompt(Protocol):
    @overload
    def __call__(
        self,
        instructions: str,
        result_type: TypeForm[V],
        *,
        context: object = ...,
        tools: list[Tool] | None = ...,
        **kw,
    ) -> V: ...
    @overload
    def __call__(
        self,
        instructions: str,
        result_type: type[str] = ...,
        *,
        context: object = ...,
        tools: list[Tool] | None = ...,
        **kw,
    ) -> str: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[InputT]],
        result_type: TypeForm[list[V]],
        *,
        instructions: str,
        context: object = ...,
        tools: list[Tool] | None = ...,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[InputT, V]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, InputT]],
        result_type: TypeForm[list[V]],
        *,
        instructions: str,
        context: object = ...,
        tools: list[Tool] | None = ...,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[InputT, V]: ...
    @overload
    def map(
        self,
        data: Iterable[InputT],
        result_type: TypeForm[list[V]],
        *,
        instructions: str,
        context: object = ...,
        tools: list[Tool] | None = ...,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[InputT, V]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[InputT]],
        result_type: TypeForm[V],
        *,
        instructions: str,
        context: object = ...,
        tools: list[Tool] | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, V]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[InputT]],
        result_type: type[str] = ...,
        *,
        instructions: str,
        context: object = ...,
        tools: list[Tool] | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, str]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, InputT]],
        result_type: TypeForm[V],
        *,
        instructions: str,
        context: object = ...,
        tools: list[Tool] | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[InputT, V]: ...
    @overload
    def map(
        self,
        data: Iterable[InputT],
        result_type: TypeForm[V],
        *,
        instructions: str,
        context: object = ...,
        tools: list[Tool] | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[InputT, V]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, InputT]],
        result_type: type[str] = ...,
        *,
        instructions: str,
        context: object = ...,
        tools: list[Tool] | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[InputT, str]: ...
    @overload
    def map(
        self,
        data: Iterable[InputT],
        result_type: type[str] = ...,
        *,
        instructions: str,
        context: object = ...,
        tools: list[Tool] | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[InputT, str]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[InputT]],
        result_type: TypeForm[list[V]],
        *,
        instructions: str,
        context: object = ...,
        tools: list[Tool] | None = ...,
        flatten: bool,
        **kw,
    ) -> dict[K, list[V]] | MapResults[InputT, V]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, InputT]],
        result_type: TypeForm[list[V]],
        *,
        instructions: str,
        context: object = ...,
        tools: list[Tool] | None = ...,
        flatten: bool,
        **kw,
    ) -> MapResults[InputT, list[V]] | MapResults[InputT, V]: ...
    @overload
    def map(
        self,
        data: Iterable[InputT],
        result_type: TypeForm[list[V]],
        *,
        instructions: str,
        context: object = ...,
        tools: list[Tool] | None = ...,
        flatten: bool,
        **kw,
    ) -> MapResults[InputT, list[V]] | MapResults[InputT, V]: ...


class Sample(Protocol):
    @overload
    def __call__(
        self,
        target: type[V],
        n: int = ...,
        instructions: str = ...,
        *,
        vary_by: str | None = ...,
        **kw,
    ) -> list[V]: ...
    @overload
    def __call__(
        self, *, n: int = ..., instructions: str, vary_by: str | None = ..., **kw
    ) -> list[str]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[InputT]],
        target: type[V],
        n: int = ...,
        *,
        instructions: str = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[InputT, V]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, InputT]],
        target: type[V],
        n: int = ...,
        *,
        instructions: str = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[InputT, V]: ...
    @overload
    def map(
        self,
        data: Iterable[InputT],
        target: type[V],
        n: int = ...,
        *,
        instructions: str = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[InputT, V]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[InputT]],
        *,
        instructions: str,
        n: int = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[InputT, str]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, InputT]],
        *,
        instructions: str,
        n: int = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[InputT, str]: ...
    @overload
    def map(
        self,
        data: Iterable[InputT],
        *,
        instructions: str,
        n: int = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[InputT, str]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[InputT]],
        target: type[V],
        n: int = ...,
        *,
        instructions: str = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[V]]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[InputT]],
        *,
        instructions: str,
        n: int = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[str]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, InputT]],
        target: type[V],
        n: int = ...,
        *,
        instructions: str = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[InputT, list[V]]: ...
    @overload
    def map(
        self,
        data: Iterable[InputT],
        target: type[V],
        n: int = ...,
        *,
        instructions: str = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[InputT, list[V]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, InputT]],
        *,
        instructions: str,
        n: int = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[InputT, list[str]]: ...
    @overload
    def map(
        self,
        data: Iterable[InputT],
        *,
        instructions: str,
        n: int = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[InputT, list[str]]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[InputT]],
        target: type[V],
        n: int = ...,
        *,
        instructions: str = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: bool,
        **kw,
    ) -> dict[K, list[V]] | MapResults[InputT, V]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[InputT]],
        *,
        instructions: str,
        n: int = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: bool,
        **kw,
    ) -> dict[K, list[str]] | MapResults[InputT, str]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, InputT]],
        target: type[V],
        n: int = ...,
        *,
        instructions: str = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: bool,
        **kw,
    ) -> MapResults[InputT, list[V]] | MapResults[InputT, V]: ...
    @overload
    def map(
        self,
        data: Iterable[InputT],
        target: type[V],
        n: int = ...,
        *,
        instructions: str = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: bool,
        **kw,
    ) -> MapResults[InputT, list[V]] | MapResults[InputT, V]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, InputT]],
        *,
        instructions: str,
        n: int = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: bool,
        **kw,
    ) -> MapResults[InputT, list[str]] | MapResults[InputT, str]: ...
    @overload
    def map(
        self,
        data: Iterable[InputT],
        *,
        instructions: str,
        n: int = ...,
        context: object = ...,
        vary_by: str | None = ...,
        flatten: bool,
        **kw,
    ) -> MapResults[InputT, list[str]] | MapResults[InputT, str]: ...


class Decide(Protocol):
    @overload
    def __call__(
        self,
        data: Value[DecisionInput],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> bool: ...
    @overload
    def __call__(
        self,
        data: Value[DecisionInput],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> bool | None: ...
    @overload
    def __call__(
        self,
        data: Value[DecisionInput],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[bool]: ...
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> bool: ...
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> bool | None: ...
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        question: str,
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[bool]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[DecisionInput]],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> dict[K, bool]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[DecisionInput]],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> dict[K, bool | None]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[DecisionInput]],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> dict[K, Decision[bool]]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> dict[K, bool]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> dict[K, bool | None]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        question: str,
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> dict[K, Decision[bool]]: ...
    @overload
    def map(
        self,
        data: Iterable[Value[DecisionInput]],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> MapResults[DecisionInput, bool]: ...
    @overload
    def map(
        self,
        data: Iterable[Value[DecisionInput]],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> MapResults[DecisionInput, bool | None]: ...
    @overload
    def map(
        self,
        data: Iterable[Value[DecisionInput]],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> MapResults[DecisionInput, Decision[bool]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> MapResults[E, bool]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> MapResults[E, bool]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> MapResults[E, bool | None]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> MapResults[E, bool | None]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        question: str,
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> MapResults[E, Decision[bool]]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        question: str,
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> MapResults[E, Decision[bool]]: ...


class Classify(Protocol):
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> V: ...
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> V | None: ...
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        choices: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[V]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> dict[K, V]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> dict[K, V | None]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        choices: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> dict[K, Decision[V]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> MapResults[E, V]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> MapResults[E, V]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> MapResults[E, V | None]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> MapResults[E, V | None]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        choices: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> MapResults[E, Decision[V]]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        choices: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> MapResults[E, Decision[V]]: ...


class Label(Protocol):
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> list[V]: ...
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        labels: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[list[V]]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[E, V]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[E, V]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[E, V]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[V]]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        labels: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, Decision[list[V]]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[E, list[V]]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[E, list[V]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        labels: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[E, Decision[list[V]]]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        labels: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[E, Decision[list[V]]]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        flatten: bool,
        **kw,
    ) -> dict[K, list[V]] | MapResults[E, V]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        flatten: bool,
        **kw,
    ) -> MapResults[E, list[V]] | MapResults[E, V]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        flatten: bool,
        **kw,
    ) -> MapResults[E, list[V]] | MapResults[E, V]: ...


class Sentiment(Protocol):
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> str: ...
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[str]: ...
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        *,
        mode: Literal["score"],
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> float: ...
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        *,
        mode: Literal["score"],
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[float]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> dict[K, str]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> dict[K, Decision[str]]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        *,
        mode: Literal["score"],
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> dict[K, float]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        *,
        mode: Literal["score"],
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> dict[K, Decision[float]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> MapResults[E, str]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> MapResults[E, str]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> MapResults[E, Decision[str]]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> MapResults[E, Decision[str]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        *,
        mode: Literal["score"],
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> MapResults[E, float]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        *,
        mode: Literal["score"],
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> MapResults[E, float]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        *,
        mode: Literal["score"],
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> MapResults[E, Decision[float]]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        *,
        mode: Literal["score"],
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> MapResults[E, Decision[float]]: ...


class Score(Protocol):
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        levels: Sequence[str],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> float: ...
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        levels: Sequence[str],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[float]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        levels: Sequence[str],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> dict[K, float]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        levels: Sequence[str],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> dict[K, Decision[float]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        levels: Sequence[str],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> MapResults[E, float]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        levels: Sequence[str],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> MapResults[E, float]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        levels: Sequence[str],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> MapResults[E, Decision[float]]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        levels: Sequence[str],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> MapResults[E, Decision[float]]: ...


Candidate = TypeVar("Candidate")


class Locate(Protocol):
    @overload
    def __call__(self, data: Value[Image], description: str, **kw) -> Box: ...
    @overload
    def __call__(
        self, data: Value[Document | Iterable[Source]], description: str, **kw
    ) -> list[Citation]: ...
    @overload
    def map(
        self, data: Mapping[K, Value[Doc]], description: str, *, flatten: Literal[True], **kw
    ) -> MapResults[Doc, Citation]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Doc]],
        description: str,
        *,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[Doc, Citation]: ...
    @overload
    def map(
        self, data: Iterable[Doc], description: str, *, flatten: Literal[True], **kw
    ) -> MapResults[Doc, Citation]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[Image]],
        description: str,
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, Box]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[Doc]],
        description: str,
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[Citation]]: ...
    @overload
    def map(
        self,
        data: Iterable[Value[Image]],
        description: str,
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[Image, Box]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Doc]],
        description: str,
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[Doc, list[Citation]]: ...
    @overload
    def map(
        self, data: Iterable[Doc], description: str, *, flatten: Literal[False] = ..., **kw
    ) -> MapResults[Doc, list[Citation]]: ...
    @overload
    def map(
        self, data: Mapping[K, Value[Doc]], description: str, *, flatten: bool, **kw
    ) -> dict[K, list[Citation]] | MapResults[Doc, Citation]: ...
    @overload
    def map(
        self, data: Iterable[MappedResult[Any, Doc]], description: str, *, flatten: bool, **kw
    ) -> MapResults[Doc, list[Citation]] | MapResults[Doc, Citation]: ...
    @overload
    def map(
        self, data: Iterable[Doc], description: str, *, flatten: bool, **kw
    ) -> MapResults[Doc, list[Citation]] | MapResults[Doc, Citation]: ...


class Match(Protocol):
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        candidates: Value[Iterable[Candidate]],
        *,
        key: Callable[[Candidate], str] | None = ...,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> Candidate | None: ...
    @overload
    def __call__(
        self,
        data: Value[Evidence],
        candidates: Value[Iterable[Candidate]],
        *,
        key: Callable[[Candidate], str] | None = ...,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Matched[Candidate]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        candidates: Value[Iterable[Candidate]],
        *,
        key: Callable[[Candidate], str] | None = ...,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> dict[K, Candidate | None]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[E]],
        candidates: Value[Iterable[Candidate]],
        *,
        key: Callable[[Candidate], str] | None = ...,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> dict[K, Matched[Candidate]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        candidates: Value[Iterable[Candidate]],
        *,
        key: Callable[[Candidate], str] | None = ...,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> MapResults[E, Candidate | None]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, E]],
        candidates: Value[Iterable[Candidate]],
        *,
        key: Callable[[Candidate], str] | None = ...,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> MapResults[E, Matched[Candidate]]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        candidates: Value[Iterable[Candidate]],
        *,
        key: Callable[[Candidate], str] | None = ...,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> MapResults[E, Candidate | None]: ...
    @overload
    def map(
        self,
        data: Iterable[E],
        candidates: Value[Iterable[Candidate]],
        *,
        key: Callable[[Candidate], str] | None = ...,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> MapResults[E, Matched[Candidate]]: ...


class Rank(Protocol):
    @overload
    def __call__(
        self,
        data: Value[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[False] = ...,
        **kw,
    ) -> list[Candidate]: ...
    @overload
    def __call__(
        self,
        data: Value[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[True],
        **kw,
    ) -> list[Ranked[Candidate]]: ...
    @overload
    def map(
        self,
        data: Batch[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[False] = ...,
        flatten: Literal[True],
        **kw,
    ) -> MapResults[Iterable[Candidate], Candidate]: ...
    @overload
    def map(
        self,
        data: Batch[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[True],
        flatten: Literal[True],
        **kw,
    ) -> MapResults[Iterable[Candidate], Ranked[Candidate]]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[Iterable[Candidate]]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[False] = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[Candidate]]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[Iterable[Candidate]]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[True],
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[Ranked[Candidate]]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Iterable[Candidate]]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[False] = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[Iterable[Candidate], list[Candidate]]: ...
    @overload
    def map(
        self,
        data: Iterable[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[False] = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[Iterable[Candidate], list[Candidate]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Iterable[Candidate]]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[True],
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[Iterable[Candidate], list[Ranked[Candidate]]]: ...
    @overload
    def map(
        self,
        data: Iterable[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[True],
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[Iterable[Candidate], list[Ranked[Candidate]]]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[Iterable[Candidate]]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[False] = ...,
        flatten: bool,
        **kw,
    ) -> dict[K, list[Candidate]] | MapResults[Iterable[Candidate], Candidate]: ...
    @overload
    def map(
        self,
        data: Mapping[K, Value[Iterable[Candidate]]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[True],
        flatten: bool,
        **kw,
    ) -> dict[K, list[Ranked[Candidate]]] | MapResults[Iterable[Candidate], Ranked[Candidate]]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Iterable[Candidate]]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[False] = ...,
        flatten: bool,
        **kw,
    ) -> (
        MapResults[Iterable[Candidate], list[Candidate]]
        | MapResults[Iterable[Candidate], Candidate]
    ): ...
    @overload
    def map(
        self,
        data: Iterable[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[False] = ...,
        flatten: bool,
        **kw,
    ) -> (
        MapResults[Iterable[Candidate], list[Candidate]]
        | MapResults[Iterable[Candidate], Candidate]
    ): ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Iterable[Candidate]]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[True],
        flatten: bool,
        **kw,
    ) -> (
        MapResults[Iterable[Candidate], list[Ranked[Candidate]]]
        | MapResults[Iterable[Candidate], Ranked[Candidate]]
    ): ...
    @overload
    def map(
        self,
        data: Iterable[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[True],
        flatten: bool,
        **kw,
    ) -> (
        MapResults[Iterable[Candidate], list[Ranked[Candidate]]]
        | MapResults[Iterable[Candidate], Ranked[Candidate]]
    ): ...


class EstimateQuantity(Protocol):
    def __call__(
        self, data: Value[Document], question: str, *, bounds: tuple[float, float], **kw
    ) -> Estimate: ...
    @overload
    def map(
        self, data: Mapping[K, Value[Doc]], question: str, *, bounds: tuple[float, float], **kw
    ) -> dict[K, Estimate]: ...
    @overload
    def map(
        self,
        data: Iterable[MappedResult[Any, Doc]],
        question: str,
        *,
        bounds: tuple[float, float],
        **kw,
    ) -> MapResults[Doc, Estimate]: ...
    @overload
    def map(
        self, data: Iterable[Doc], question: str, *, bounds: tuple[float, float], **kw
    ) -> MapResults[Doc, Estimate]: ...


class Segment(Protocol):
    def __call__(self, image: Value[Image], description: str, **kw) -> list[Mask]: ...
    @overload
    def map(
        self, image: Batch[Image], description: str, *, flatten: Literal[True], **kw
    ) -> MapResults[Image, Mask]: ...
    @overload
    def map(
        self,
        image: Mapping[K, Value[Image]],
        description: str,
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[Mask]]: ...
    @overload
    def map(
        self,
        image: Iterable[Value[Image]],
        description: str,
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[Image, list[Mask]]: ...
    @overload
    def map(
        self, image: Mapping[K, Value[Image]], description: str, *, flatten: bool, **kw
    ) -> dict[K, list[Mask]] | MapResults[Image, Mask]: ...
    @overload
    def map(
        self, image: Iterable[Value[Image]], description: str, *, flatten: bool, **kw
    ) -> MapResults[Image, list[Mask]] | MapResults[Image, Mask]: ...


class TrackObjects(Protocol):
    def __call__(self, frames: Value[Iterable[Image]], description: str, **kw) -> list[Track]: ...
    @overload
    def map(
        self, frames: Batch[Iterable[Image]], description: str, *, flatten: Literal[True], **kw
    ) -> MapResults[Iterable[Image], Track]: ...
    @overload
    def map(
        self,
        frames: Mapping[K, Value[Iterable[Image]]],
        description: str,
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[Track]]: ...
    @overload
    def map(
        self,
        frames: Iterable[Value[Iterable[Image]]],
        description: str,
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> MapResults[Iterable[Image], list[Track]]: ...
    @overload
    def map(
        self, frames: Mapping[K, Value[Iterable[Image]]], description: str, *, flatten: bool, **kw
    ) -> dict[K, list[Track]] | MapResults[Iterable[Image], Track]: ...
    @overload
    def map(
        self, frames: Iterable[Value[Iterable[Image]]], description: str, *, flatten: bool, **kw
    ) -> MapResults[Iterable[Image], list[Track]] | MapResults[Iterable[Image], Track]: ...
