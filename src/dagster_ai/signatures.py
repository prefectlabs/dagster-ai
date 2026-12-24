"""Public overloads for operations whose result depends on arguments or flags.

Fixed input and result types are inferred by @operation(). Both entry points
share these types and the same runtime descriptor.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Literal, Protocol, TypeVar, overload

from typing_extensions import TypeForm

from .decisions import Evidence
from .inputs import DecisionInput
from .operations import Batch
from .ranking import Ranked
from .redaction import Text
from .retrieval import Passage
from .specialists import Box, Estimate, Image, Mask, Track
from .specialists import Document as ParsedDocument
from .tools import Tool
from .types import Citation, Decision, Source

K = TypeVar("K")
V = TypeVar("V")
Input = str | Source
Document = Input | ParsedDocument | Sequence[Input | ParsedDocument]
ErrorMode = Literal["raise", "record"]
Choices = Sequence[V] | type[V]
RaiseOnly = Literal["raise"]
SentimentLabelMode = Literal["label", "binary"]
SentimentMode = Literal[SentimentLabelMode, "score"]


class Redact(Protocol):
    def __call__(self, inputs: Text, **kw) -> Text: ...
    @overload
    def map(self, inputs: Mapping[K, Text], **kw) -> dict[K, Text]: ...
    @overload
    def map(self, inputs: Iterable[Text], **kw) -> list[Text]: ...


class Cast(Protocol):
    @overload
    def __call__(self, inputs: Document, target: TypeForm[V], **kw) -> V: ...
    @overload
    def __call__(self, inputs: Document, *, instructions: str, **kw) -> str: ...
    @overload
    def map(
        self, inputs: Batch[Document], target: TypeForm[list[V]], *, flatten: Literal[True], **kw
    ) -> list[V]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Document],
        target: TypeForm[V],
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, V]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Document],
        *,
        instructions: str,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, str]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Document],
        target: TypeForm[V],
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> list[V]: ...
    @overload
    def map(
        self, inputs: Iterable[Document], *, instructions: str, flatten: Literal[False] = ..., **kw
    ) -> list[str]: ...
    @overload
    def map(
        self, inputs: Mapping[K, Document], target: TypeForm[list[V]], *, flatten: bool, **kw
    ) -> dict[K, list[V]] | list[V]: ...
    @overload
    def map(
        self, inputs: Iterable[Document], target: TypeForm[list[V]], *, flatten: bool, **kw
    ) -> list[list[V]] | list[V]: ...


class Extract(Protocol):
    @overload
    def __call__(self, inputs: Document | Iterable[Source], output: type[V], **kw) -> list[V]: ...
    @overload
    def __call__(
        self, inputs: Document | Iterable[Source], *, instructions: str, **kw
    ) -> list[str]: ...
    @overload
    def map(
        self, inputs: Batch[Document], output: type[V], *, flatten: Literal[True], **kw
    ) -> list[V]: ...
    @overload
    def map(
        self, inputs: Batch[Document], *, instructions: str, flatten: Literal[True], **kw
    ) -> list[str]: ...
    @overload
    def map(
        self, inputs: Mapping[K, Document], output: type[V], *, flatten: Literal[False] = ..., **kw
    ) -> dict[K, list[V]]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Document],
        *,
        instructions: str,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[str]]: ...
    @overload
    def map(
        self, inputs: Iterable[Document], output: type[V], *, flatten: Literal[False] = ..., **kw
    ) -> list[list[V]]: ...
    @overload
    def map(
        self, inputs: Iterable[Document], *, instructions: str, flatten: Literal[False] = ..., **kw
    ) -> list[list[str]]: ...
    @overload
    def map(
        self, inputs: Mapping[K, Document], output: type[V], *, flatten: bool, **kw
    ) -> dict[K, list[V]] | list[V]: ...
    @overload
    def map(
        self, inputs: Mapping[K, Document], *, instructions: str, flatten: bool, **kw
    ) -> dict[K, list[str]] | list[str]: ...
    @overload
    def map(
        self, inputs: Iterable[Document], output: type[V], *, flatten: bool, **kw
    ) -> list[list[V]] | list[V]: ...
    @overload
    def map(
        self, inputs: Iterable[Document], *, instructions: str, flatten: bool, **kw
    ) -> list[list[str]] | list[str]: ...


class Prompt(Protocol):
    @overload
    def __call__(
        self,
        prompt: str,
        result_type: TypeForm[V],
        *,
        context: object = ...,
        tools: list[Tool] | None = ...,
        **kw,
    ) -> V: ...
    @overload
    def __call__(
        self,
        prompt: str,
        result_type: type[str] = ...,
        *,
        context: object = ...,
        tools: list[Tool] | None = ...,
        **kw,
    ) -> str: ...
    @overload
    def map(
        self,
        prompt: str,
        result_type: TypeForm[list[V]],
        *,
        context: Iterable[object],
        tools: list[Tool] | None = ...,
        flatten: Literal[True],
        **kw,
    ) -> list[V]: ...
    @overload
    def map(
        self,
        prompt: str,
        result_type: TypeForm[V],
        *,
        context: Mapping[K, object],
        tools: list[Tool] | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, V]: ...
    @overload
    def map(
        self,
        prompt: str,
        result_type: type[str] = ...,
        *,
        context: Mapping[K, object],
        tools: list[Tool] | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, str]: ...
    @overload
    def map(
        self,
        prompt: str,
        result_type: TypeForm[V],
        *,
        context: Iterable[object],
        tools: list[Tool] | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> list[V]: ...
    @overload
    def map(
        self,
        prompt: str,
        result_type: type[str] = ...,
        *,
        context: Iterable[object],
        tools: list[Tool] | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> list[str]: ...
    @overload
    def map(
        self,
        prompt: str,
        result_type: TypeForm[list[V]],
        *,
        context: Mapping[K, object],
        tools: list[Tool] | None = ...,
        flatten: bool,
        **kw,
    ) -> dict[K, list[V]] | list[V]: ...
    @overload
    def map(
        self,
        prompt: str,
        result_type: TypeForm[list[V]],
        *,
        context: Iterable[object],
        tools: list[Tool] | None = ...,
        flatten: bool,
        **kw,
    ) -> list[list[V]] | list[V]: ...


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
        target: type[V],
        n: int = ...,
        instructions: str = ...,
        *,
        context: Iterable[object],
        vary_by: str | None = ...,
        flatten: Literal[True],
        **kw,
    ) -> list[V]: ...
    @overload
    def map(
        self,
        *,
        n: int = ...,
        instructions: str,
        context: Iterable[object],
        vary_by: str | None = ...,
        flatten: Literal[True],
        **kw,
    ) -> list[str]: ...
    @overload
    def map(
        self,
        target: type[V],
        n: int = ...,
        instructions: str = ...,
        *,
        context: Mapping[K, object],
        vary_by: str | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[V]]: ...
    @overload
    def map(
        self,
        *,
        n: int = ...,
        instructions: str,
        context: Mapping[K, object],
        vary_by: str | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[str]]: ...
    @overload
    def map(
        self,
        target: type[V],
        n: int = ...,
        instructions: str = ...,
        *,
        context: Iterable[object],
        vary_by: str | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> list[list[V]]: ...
    @overload
    def map(
        self,
        *,
        n: int = ...,
        instructions: str,
        context: Iterable[object],
        vary_by: str | None = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> list[list[str]]: ...
    @overload
    def map(
        self,
        target: type[V],
        n: int = ...,
        instructions: str = ...,
        *,
        context: Mapping[K, object],
        vary_by: str | None = ...,
        flatten: bool,
        **kw,
    ) -> dict[K, list[V]] | list[V]: ...
    @overload
    def map(
        self,
        *,
        n: int = ...,
        instructions: str,
        context: Mapping[K, object],
        vary_by: str | None = ...,
        flatten: bool,
        **kw,
    ) -> dict[K, list[str]] | list[str]: ...
    @overload
    def map(
        self,
        target: type[V],
        n: int = ...,
        instructions: str = ...,
        *,
        context: Iterable[object],
        vary_by: str | None = ...,
        flatten: bool,
        **kw,
    ) -> list[list[V]] | list[V]: ...
    @overload
    def map(
        self,
        *,
        n: int = ...,
        instructions: str,
        context: Iterable[object],
        vary_by: str | None = ...,
        flatten: bool,
        **kw,
    ) -> list[list[str]] | list[str]: ...


class Decide(Protocol):
    @overload
    def __call__(
        self,
        inputs: DecisionInput,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> bool: ...
    @overload
    def __call__(
        self,
        inputs: DecisionInput,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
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
        on_error: RaiseOnly = ...,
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
        on_error: RaiseOnly = ...,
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
        inputs: Mapping[K, DecisionInput],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> dict[K, bool]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, DecisionInput],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> dict[K, bool | None]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, DecisionInput],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> dict[K, Decision[bool]]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Evidence],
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
        inputs: Mapping[K, Evidence],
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
        inputs: Mapping[K, Evidence],
        question: str,
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> dict[K, Decision[bool]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[DecisionInput],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> list[bool]: ...
    @overload
    def map(
        self,
        inputs: Iterable[DecisionInput],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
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
        on_error: RaiseOnly = ...,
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
        on_error: RaiseOnly = ...,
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
        inputs: Evidence,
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
        inputs: Evidence,
        choices: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[V]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Evidence],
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
        inputs: Mapping[K, Evidence],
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
        inputs: Mapping[K, Evidence],
        choices: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> dict[K, Decision[V]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> list[V]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> list[V | None]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        choices: Choices[V],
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
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> list[V]: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        labels: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[list[V]]: ...
    @overload
    def map(
        self,
        inputs: Batch[Evidence],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        flatten: Literal[True],
        **kw,
    ) -> list[V]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Evidence],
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
        inputs: Mapping[K, Evidence],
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
        inputs: Iterable[Evidence],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> list[list[V]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        labels: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> list[Decision[list[V]]]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Evidence],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        flatten: bool,
        **kw,
    ) -> dict[K, list[V]] | list[V]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        flatten: bool,
        **kw,
    ) -> list[list[V]] | list[V]: ...


class Sentiment(Protocol):
    @overload
    def __call__(
        self,
        inputs: Evidence,
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> str: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[str]: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        *,
        mode: Literal["score"],
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> float: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        *,
        mode: Literal["score"],
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[float]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Evidence],
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> dict[K, str]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Evidence],
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> dict[K, Decision[str]]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Evidence],
        *,
        mode: Literal["score"],
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> dict[K, float]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Evidence],
        *,
        mode: Literal["score"],
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> dict[K, Decision[float]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> list[str]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        *,
        mode: SentimentLabelMode = ...,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> list[Decision[str]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        *,
        mode: Literal["score"],
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> list[float]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        *,
        mode: Literal["score"],
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> list[Decision[float]]: ...


class Score(Protocol):
    @overload
    def __call__(
        self,
        inputs: Evidence,
        levels: Sequence[str],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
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
        inputs: Mapping[K, Evidence],
        levels: Sequence[str],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> dict[K, float]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Evidence],
        levels: Sequence[str],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> dict[K, Decision[float]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        levels: Sequence[str],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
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


Candidate = TypeVar("Candidate")


class Locate(Protocol):
    @overload
    def __call__(self, inputs: Image, description: str, **kw) -> Box: ...
    @overload
    def __call__(
        self, inputs: Document | Iterable[Source], description: str, **kw
    ) -> list[Citation]: ...
    @overload
    def map(
        self, inputs: Batch[Document], description: str, *, flatten: Literal[True], **kw
    ) -> list[Citation]: ...
    @overload
    def map(
        self, inputs: Mapping[K, Image], description: str, *, flatten: Literal[False] = ..., **kw
    ) -> dict[K, Box]: ...
    @overload
    def map(
        self, inputs: Mapping[K, Document], description: str, *, flatten: Literal[False] = ..., **kw
    ) -> dict[K, list[Citation]]: ...
    @overload
    def map(
        self, inputs: Iterable[Image], description: str, *, flatten: Literal[False] = ..., **kw
    ) -> list[Box]: ...
    @overload
    def map(
        self, inputs: Iterable[Document], description: str, *, flatten: Literal[False] = ..., **kw
    ) -> list[list[Citation]]: ...
    @overload
    def map(
        self, inputs: Mapping[K, Document], description: str, *, flatten: bool, **kw
    ) -> dict[K, list[Citation]] | list[Citation]: ...
    @overload
    def map(
        self, inputs: Iterable[Document], description: str, *, flatten: bool, **kw
    ) -> list[list[Citation]] | list[Citation]: ...


class Rank(Protocol):
    @overload
    def __call__(
        self,
        inputs: Iterable[Candidate],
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
        inputs: Iterable[Candidate],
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
        inputs: Batch[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[False] = ...,
        flatten: Literal[True],
        **kw,
    ) -> list[Candidate]: ...
    @overload
    def map(
        self,
        inputs: Batch[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[True],
        flatten: Literal[True],
        **kw,
    ) -> list[Ranked[Candidate]]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Iterable[Candidate]],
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
        inputs: Mapping[K, Iterable[Candidate]],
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
        inputs: Iterable[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[False] = ...,
        flatten: Literal[False] = ...,
        **kw,
    ) -> list[list[Candidate]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[True],
        flatten: Literal[False] = ...,
        **kw,
    ) -> list[list[Ranked[Candidate]]]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[False] = ...,
        flatten: bool,
        **kw,
    ) -> dict[K, list[Candidate]] | list[Candidate]: ...
    @overload
    def map(
        self,
        inputs: Mapping[K, Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[True],
        flatten: bool,
        **kw,
    ) -> dict[K, list[Ranked[Candidate]]] | list[Ranked[Candidate]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[False] = ...,
        flatten: bool,
        **kw,
    ) -> list[list[Candidate]] | list[Candidate]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Iterable[Candidate]],
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable[[Candidate], str | Source | Passage] | None = ...,
        k: int | None = ...,
        model: str | None = ...,
        details: Literal[True],
        flatten: bool,
        **kw,
    ) -> list[list[Ranked[Candidate]]] | list[Ranked[Candidate]]: ...


class EstimateQuantity(Protocol):
    def __call__(
        self, inputs: Document, question: str, *, bounds: tuple[float, float], **kw
    ) -> Estimate: ...
    @overload
    def map(
        self, inputs: Mapping[K, Document], question: str, *, bounds: tuple[float, float], **kw
    ) -> dict[K, Estimate]: ...
    @overload
    def map(
        self, inputs: Iterable[Document], question: str, *, bounds: tuple[float, float], **kw
    ) -> list[Estimate]: ...


class Segment(Protocol):
    def __call__(self, image: Image, description: str, **kw) -> list[Mask]: ...
    @overload
    def map(
        self, image: Batch[Image], description: str, *, flatten: Literal[True], **kw
    ) -> list[Mask]: ...
    @overload
    def map(
        self, image: Mapping[K, Image], description: str, *, flatten: Literal[False] = ..., **kw
    ) -> dict[K, list[Mask]]: ...
    @overload
    def map(
        self, image: Iterable[Image], description: str, *, flatten: Literal[False] = ..., **kw
    ) -> list[list[Mask]]: ...
    @overload
    def map(
        self, image: Mapping[K, Image], description: str, *, flatten: bool, **kw
    ) -> dict[K, list[Mask]] | list[Mask]: ...
    @overload
    def map(
        self, image: Iterable[Image], description: str, *, flatten: bool, **kw
    ) -> list[list[Mask]] | list[Mask]: ...


class TrackObjects(Protocol):
    def __call__(self, frames: Iterable[Image], description: str, **kw) -> list[Track]: ...
    @overload
    def map(
        self, frames: Batch[Iterable[Image]], description: str, *, flatten: Literal[True], **kw
    ) -> list[Track]: ...
    @overload
    def map(
        self,
        frames: Mapping[K, Iterable[Image]],
        description: str,
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> dict[K, list[Track]]: ...
    @overload
    def map(
        self,
        frames: Iterable[Iterable[Image]],
        description: str,
        *,
        flatten: Literal[False] = ...,
        **kw,
    ) -> list[list[Track]]: ...
    @overload
    def map(
        self, frames: Mapping[K, Iterable[Image]], description: str, *, flatten: bool, **kw
    ) -> dict[K, list[Track]] | list[Track]: ...
    @overload
    def map(
        self, frames: Iterable[Iterable[Image]], description: str, *, flatten: bool, **kw
    ) -> list[list[Track]] | list[Track]: ...
