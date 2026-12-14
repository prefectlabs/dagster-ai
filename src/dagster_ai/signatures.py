"""Public call and map types, shared by the module functions and client methods."""

from collections.abc import Iterable, Sequence
from typing import Literal, Protocol, TypeVar, overload

from pydantic import BaseModel
from typing_extensions import TypeForm

from .decisions import DecisionInput, Evidence
from .redaction import Text
from .types import Chunk, Decision, Source, Vector

V = TypeVar("V")
T = TypeVar("T", bound=BaseModel)
Input = str | Source
Document = Input | Sequence[Input]
ErrorMode = Literal["raise", "record"]


class Redact(Protocol):
    def __call__(self, inputs: Text, **kw) -> Text: ...
    def map(self, inputs: Iterable[Text], **kw) -> list[Text]: ...


class Embed(Protocol):
    def __call__(self, inputs: Input | Chunk, **kw) -> Vector: ...
    def map(self, inputs: Iterable[Input | Chunk], **kw) -> list[Vector]: ...


class Enrich(Protocol):
    def __call__(self, records: BaseModel, output: type[T], **kw) -> T: ...
    def map(self, records: Iterable[BaseModel], output: type[T], **kw) -> list[T]: ...


class Summarize(Protocol):
    def __call__(self, inputs: Document, **kw) -> str: ...
    def map(self, inputs: Iterable[Document], **kw) -> list[str]: ...


class Cast(Protocol):
    @overload
    def __call__(self, inputs: Document, target: TypeForm[V], **kw) -> V: ...
    @overload
    def __call__(self, inputs: Document, *, instructions: str, **kw) -> str: ...
    @overload
    def map(self, inputs: Iterable[Document], target: TypeForm[V], **kw) -> list[V]: ...
    @overload
    def map(self, inputs: Iterable[Document], *, instructions: str, **kw) -> list[str]: ...


class Extract(Protocol):
    @overload
    def __call__(self, inputs: Document | Iterable[Source], output: type[V], **kw) -> list[V]: ...
    @overload
    def __call__(
        self, inputs: Document | Iterable[Source], *, instructions: str, **kw
    ) -> list[str]: ...
    @overload
    def map(self, inputs: Iterable[Document], output: type[V], **kw) -> list[list[V]]: ...
    @overload
    def map(self, inputs: Iterable[Document], *, instructions: str, **kw) -> list[list[str]]: ...


class Prompt(Protocol):
    @overload
    def __call__(
        self, prompt: str, result_type: TypeForm[V], *, context: object = ..., **kw
    ) -> V: ...
    @overload
    def __call__(
        self, prompt: str, result_type: type[str] = ..., *, context: object = ..., **kw
    ) -> str: ...
    @overload
    def map(
        self, prompt: str, result_type: TypeForm[V], *, context: Iterable[object], **kw
    ) -> list[V]: ...
    @overload
    def map(
        self, prompt: str, result_type: type[str] = ..., *, context: Iterable[object], **kw
    ) -> list[str]: ...


class Generate(Protocol):
    @overload
    def __call__(self, target: type[V], n: int = ..., instructions: str = ..., **kw) -> list[V]: ...
    @overload
    def __call__(self, *, n: int = ..., instructions: str, **kw) -> list[str]: ...
    @overload
    def map(
        self,
        target: type[V],
        n: int = ...,
        instructions: str = ...,
        *,
        context: Iterable[object],
        **kw,
    ) -> list[list[V]]: ...
    @overload
    def map(
        self, *, n: int = ..., instructions: str, context: Iterable[object], **kw
    ) -> list[list[str]]: ...


class Decide(Protocol):
    @overload
    def __call__(
        self,
        inputs: DecisionInput,
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> bool: ...
    @overload
    def __call__(
        self,
        inputs: DecisionInput,
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        nullable: Literal[True],
        **kw,
    ) -> bool | None: ...
    @overload
    def __call__(
        self, inputs: DecisionInput, *, details: Literal[True], on_error: ErrorMode = ..., **kw
    ) -> Decision[bool]: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> bool: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        nullable: Literal[True],
        **kw,
    ) -> bool | None: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        question: str,
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[bool]: ...
    @overload
    def map(
        self,
        inputs: Iterable[DecisionInput],
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> list[bool]: ...
    @overload
    def map(
        self,
        inputs: Iterable[DecisionInput],
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        nullable: Literal[True],
        **kw,
    ) -> list[bool | None]: ...
    @overload
    def map(
        self,
        inputs: Iterable[DecisionInput],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> list[Decision[bool]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> list[bool]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        nullable: Literal[True],
        **kw,
    ) -> list[bool | None]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        question: str,
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> list[Decision[bool]]: ...


class Classify(Protocol):
    @overload
    def __call__(
        self,
        inputs: Evidence,
        choices: Sequence[V] | type[V],
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> V: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        choices: Sequence[V] | type[V],
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        nullable: Literal[True],
        **kw,
    ) -> V | None: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        choices: Sequence[V] | type[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[V]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        choices: Sequence[V] | type[V],
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> list[V]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        choices: Sequence[V] | type[V],
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        nullable: Literal[True],
        **kw,
    ) -> list[V | None]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        choices: Sequence[V] | type[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> list[Decision[V]]: ...


class Label(Protocol):
    @overload
    def __call__(
        self,
        inputs: Evidence,
        labels: Sequence[V] | type[V],
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        **kw,
    ) -> list[V]: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        labels: Sequence[V] | type[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[list[V]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        labels: Sequence[V] | type[V],
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        **kw,
    ) -> list[list[V]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        labels: Sequence[V] | type[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> list[Decision[list[V]]]: ...


class Score(Protocol):
    @overload
    def __call__(
        self,
        inputs: Evidence,
        levels: Sequence[str],
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        **kw,
    ) -> float: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        levels: Sequence[str],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[float]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        levels: Sequence[str],
        *,
        details: Literal[False] = ...,
        on_error: Literal["raise"] = ...,
        **kw,
    ) -> list[float]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        levels: Sequence[str],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> list[Decision[float]]: ...
